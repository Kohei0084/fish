#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Paper-quality figure: Sign test vs median 0.5 using per-dataset
p = In/(In+Anti)

What changed (vs your original):
- Statistical test is now ONLY the sign test (exact binomial), testing median(p)=0.5
  - H0: median(p) = 0.5
  - H1: median(p) != 0.5 (two-sided)
  - ties (p==0.5) are excluded from the sign test
- Figure annotations show the sign-test p-value.
- Output tables include sign-test results only (plus descriptives).
- Group-wise Holm adjustment is applied across group sign-tests (optional reporting).

Outputs:
  - fig_p_in_given_sync_all.pdf/.png
  - fig_p_in_given_sync_by_group.pdf/.png (if 'group' column exists)
  - table_in_vs_anti_sign_tests.csv
  - table_in_vs_anti_descriptives.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest


# =========================
# User settings
# =========================
INPUT_CSV  = r"C:\Users\tontk\Documents\analysis_sync\output\lp8_0.25\state_counts_per_dataset_filtered.csv"
OUTPUT_DIR = r"in_vs_anti_test_sign"

COL_IN_COUNT   = "In_count"
COL_ANTI_COUNT = "Anti_count"
COL_GROUP      = "group"     # optional
COL_DATASET    = "dataset"   # optional

# export
DPI_PNG = 600
FIG_W_ALL = 3.6
FIG_H_ALL = 3.1
FIG_W_GROUP = 6.8
FIG_H_GROUP = 3.2

# typography
FS_AX = 10.5
FS_TICK = 9.5
FS_ANN = 9.0

# jitter & points
JITTER = 0.12
POINT_SIZE = 18
POINT_ALPHA = 0.85
POINT_EDGE_LW = 0.6

# box widths
BOX_WIDTH = 0.55

# line widths
LW_AX = 0.9
LW_REF = 1.0

# dot colors by group
DOT_COLORS = {"B": "blue", "R": "red", "W": "gray"}


# =========================
# Helpers
# =========================
def ensure_columns(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}\nAvailable: {list(df.columns)}")

def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    p_adj = np.empty(m, float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min((m - rank) * pvals[idx], 1.0)
        running_max = max(running_max, adj)
        p_adj[idx] = running_max
    return p_adj

def p_to_stars(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."

def format_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.3g}"

def sign_test_vs_median(p: np.ndarray, median0: float = 0.5, alternative: str = "two-sided"):
    """
    Exact sign test via binomial test on the number of samples above/below median0.
    Ties (p == median0) are excluded.

    Parameters
    ----------
    p : array-like
        Per-dataset p values.
    median0 : float
        Hypothesized median under H0.
    alternative : {"two-sided","greater","less"}
        Direction for binomtest on count(p > median0) among non-ties.
        - "two-sided": median != median0
        - "greater":   median >  median0
        - "less":      median <  median0

    Returns
    -------
    dict with counts and p-value.
    """
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    gt = int(np.sum(p > median0))
    lt = int(np.sum(p < median0))
    n_non_ties = int(gt + lt)
    pval = np.nan
    if n_non_ties > 0:
        # Under H0 median=median0, P(p>median0) = 0.5 among non-ties
        pval = binomtest(k=gt, n=n_non_ties, p=0.5, alternative=alternative).pvalue
    return {
        "N": int(len(p)),
        "median0": float(median0),
        "n_non_ties": n_non_ties,
        "n_gt_median0": gt,
        "n_lt_median0": lt,
        "p_sign": float(pval) if np.isfinite(pval) else np.nan,
    }

def run_tests_on_p(p: np.ndarray, label: str, median0: float = 0.5):
    """
    Sign test for median(p) == median0 (two-sided).
    """
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    st = sign_test_vs_median(p, median0=median0, alternative="two-sided")
    return {
        "label": label,
        "N_datasets": int(st["N"]),
        "mean_p": float(np.mean(p)) if len(p) else np.nan,
        "median_p": float(np.median(p)) if len(p) else np.nan,
        "median0": float(median0),
        "n_non_ties_sign": int(st["n_non_ties"]),
        "n_p_gt_median0": int(st["n_gt_median0"]),
        "n_p_lt_median0": int(st["n_lt_median0"]),
        "p_sign_test": float(st["p_sign"]) if np.isfinite(st["p_sign"]) else np.nan,
    }

def set_paper_rcparams():
    plt.rcParams.update({
        "font.size": FS_AX,
        "axes.linewidth": LW_AX,
        "xtick.major.width": LW_AX,
        "ytick.major.width": LW_AX,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "figure.dpi": 120,
        "savefig.dpi": DPI_PNG,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def draw_box_with_points(ax, x, y, rng, point_color="black"):
    """
    Draw boxplot + jittered points.
    """
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y)

    # boxplot behind points
    if n >= 2:
        bp = ax.boxplot(
            [y],
            positions=[x],
            widths=BOX_WIDTH,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor="white", edgecolor="black", linewidth=LW_AX),
            medianprops=dict(color="black", linewidth=LW_AX),
            whiskerprops=dict(color="black", linewidth=LW_AX),
            capprops=dict(color="black", linewidth=LW_AX),
        )
        for element in ["boxes", "medians", "whiskers", "caps"]:
            for artist in bp[element]:
                artist.set_zorder(1)

    elif n == 1:
        ax.plot([x], [y[0]], marker="o", markersize=5.0, color=point_color, zorder=3)

    else:
        ax.text(x, 0.5, "no data", ha="center", va="center", fontsize=FS_TICK)
        return

    # points
    jitter = rng.uniform(-JITTER, JITTER, size=n)
    xs = np.full(n, x, dtype=float) + jitter
    ax.scatter(
        xs,
        y,
        s=POINT_SIZE,
        alpha=POINT_ALPHA,
        zorder=3,
        c=point_color,
        edgecolors="white",
        linewidths=POINT_EDGE_LW,
    )

def annotate_above_axis(ax, x_center, p_value, y_axes=1.02):
    stars = p_to_stars(p_value)
    ptxt = format_p(p_value)
    ax.text(
        x_center, y_axes,
        f"{stars}  (p={ptxt})",
        transform=ax.get_xaxis_transform(),  # x=data, y=axes fraction
        ha="center", va="bottom",
        fontsize=FS_ANN,
        zorder=10,
        clip_on=False
    )

def export_fig(fig, out_base: Path):
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=DPI_PNG)
    plt.close(fig)

def make_fig_all(p_all, p_value, out_base: Path):
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(FIG_W_ALL, FIG_H_ALL))
    ax = fig.add_subplot(1, 1, 1)

    fig.subplots_adjust(top=0.78)

    ax.axhline(0.5, linestyle="--", linewidth=LW_REF, color="black", zorder=0)
    draw_box_with_points(ax, x=1, y=p_all, rng=rng, point_color="black")

    ax.set_xlim(0.4, 1.6)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([1])
    ax.set_xticklabels([f"All\n(N={len(p_all)})"], fontsize=FS_TICK)

    ax.set_ylabel(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$", fontsize=FS_AX)
    ax.tick_params(axis="y", labelsize=FS_TICK)

    ax.set_title("Sign test vs median 0.5 (conditioned on synchronized windows)", fontsize=FS_AX, pad=14)
    annotate_above_axis(ax, x_center=1, p_value=p_value, y_axes=1.02)

    export_fig(fig, out_base)

def make_fig_by_group(df_use, group_col: str, pvals_map: dict, out_base: Path):
    rng = np.random.default_rng(1)
    groups = sorted([g for g in df_use[group_col].dropna().unique()])
    k = len(groups)
    if k == 0:
        return

    fig = plt.figure(figsize=(FIG_W_GROUP, FIG_H_GROUP))
    ax = fig.add_subplot(1, 1, 1)

    fig.subplots_adjust(top=0.78)

    ax.axhline(0.5, linestyle="--", linewidth=LW_REF, color="black", zorder=0)

    xs = np.arange(1, k + 1)
    for x, g in zip(xs, groups):
        p = df_use.loc[df_use[group_col] == g, "p_in_given_sync"].to_numpy(float)
        p = p[np.isfinite(p)]

        col = DOT_COLORS.get(str(g), "black")
        draw_box_with_points(ax, x=x, y=p, rng=rng, point_color=col)

        pv = pvals_map.get(g, np.nan)
        if np.isfinite(pv):
            annotate_above_axis(ax, x_center=x, p_value=pv, y_axes=1.02)

    ax.set_xlim(0.4, k + 0.6)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{g}" for g in groups], fontsize=FS_TICK)

    ax.set_ylabel(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$", fontsize=FS_AX)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_title("Sign test vs median 0.5 (two-sided)", fontsize=FS_AX, pad=14)

    export_fig(fig, out_base)


# =========================
# Main
# =========================
def main():
    set_paper_rcparams()
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    if COL_DATASET not in df.columns:
        df[COL_DATASET] = df.index.astype(str)

    ensure_columns(df, [COL_IN_COUNT, COL_ANTI_COUNT, COL_DATASET])

    in_ct = pd.to_numeric(df[COL_IN_COUNT], errors="coerce")
    an_ct = pd.to_numeric(df[COL_ANTI_COUNT], errors="coerce")
    n_sync = in_ct + an_ct

    df_p = df.copy()
    df_p["n_sync"] = n_sync
    df_p["p_in_given_sync"] = np.where(n_sync > 0, in_ct / n_sync, np.nan)

    df_use = df_p[np.isfinite(df_p["p_in_given_sync"])].copy()
    if len(df_use) == 0:
        raise RuntimeError("No datasets with (In_count + Anti_count) > 0.")

    # overall: sign test vs median 0.5 (two-sided)
    p_all = df_use["p_in_given_sync"].to_numpy(float)
    res_all = run_tests_on_p(p_all, label="ALL", median0=0.5)
    p_display_all = res_all["p_sign_test"]

    make_fig_all(
        p_all=p_all,
        p_value=p_display_all,
        out_base=outdir / "fig_p_in_given_sync_all"
    )

    # group-wise
    table_rows = [res_all]
    pvals_raw = []
    group_labels = []
    pvals_map_for_plot = {}

    if COL_GROUP in df_use.columns:
        for g in sorted(df_use[COL_GROUP].dropna().unique()):
            p_g = df_use.loc[df_use[COL_GROUP] == g, "p_in_given_sync"].to_numpy(float)
            p_g = p_g[np.isfinite(p_g)]
            if len(p_g) == 0:
                continue

            res_g = run_tests_on_p(p_g, label=f"group={g}", median0=0.5)
            table_rows.append(res_g)

            pv = res_g["p_sign_test"]
            if np.isfinite(pv):
                pvals_raw.append(pv)
                group_labels.append(g)
                pvals_map_for_plot[g] = pv

        # Holm adjust across group tests (optional reporting)
        if pvals_raw:
            p_adj = holm_adjust(np.array(pvals_raw, float))
            adj_map = {g: float(pa) for g, pa in zip(group_labels, p_adj)}
            for r in table_rows:
                if r["label"].startswith("group="):
                    gg = r["label"].split("=", 1)[1]
                    r["p_group_holm"] = adj_map.get(gg, np.nan)
                else:
                    r["p_group_holm"] = np.nan
        else:
            for r in table_rows:
                r["p_group_holm"] = np.nan

        make_fig_by_group(
            df_use=df_use,
            group_col=COL_GROUP,
            pvals_map=pvals_map_for_plot,  # raw p shown on plot
            out_base=outdir / "fig_p_in_given_sync_by_group"
        )
    else:
        # ensure column exists in the output table even if no group
        for r in table_rows:
            r["p_group_holm"] = np.nan

    # save tables
    tests_df = pd.DataFrame(table_rows)
    tests_df.to_csv(outdir / "table_in_vs_anti_sign_tests.csv", index=False)

    # descriptives
    desc_rows = [{
        "label": "ALL",
        "N": int(len(p_all)),
        "mean_p": float(np.mean(p_all)),
        "sd_p": float(np.std(p_all, ddof=1)) if len(p_all) > 1 else np.nan,
        "median_p": float(np.median(p_all)),
    }]
    if COL_GROUP in df_use.columns:
        for g in sorted(df_use[COL_GROUP].dropna().unique()):
            p_g = df_use.loc[df_use[COL_GROUP] == g, "p_in_given_sync"].to_numpy(float)
            p_g = p_g[np.isfinite(p_g)]
            desc_rows.append({
                "label": f"group={g}",
                "N": int(len(p_g)),
                "mean_p": float(np.mean(p_g)) if len(p_g) else np.nan,
                "sd_p": float(np.std(p_g, ddof=1)) if len(p_g) > 1 else np.nan,
                "median_p": float(np.median(p_g)) if len(p_g) else np.nan,
            })
    pd.DataFrame(desc_rows).to_csv(outdir / "table_in_vs_anti_descriptives.csv", index=False)

    print(f"[OK] Saved outputs to: {outdir.resolve()}")

if __name__ == "__main__":
    main()
