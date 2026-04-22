#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Boxplot + Tables + Friedman/Wilcoxon(Holm) for state probabilities
+ significance brackets on boxplot (only significant pairs)

- Analyze BOTH (auto-detect):
  1) base columns: In_* / Anti_* / Non*
  2) Out_ columns: Out_In_* / Out_Anti_* / Out_Non*

Outputs (per analysis-set tag):
  - boxplot_states_all__{tag}__sig.png   (with significance)
  - table_descriptives__{tag}.csv / .png
  - table_tests__{tag}.csv / .png
  - (optional) boxplot_states_group_{group}__{tag}__sig.png  (with significance)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import friedmanchisquare, wilcoxon


# =========================
# User settings
# =========================
INPUT_CSV  = r"C:\Users\tontk\Documents\analysis_sync\output\lp8_0.25\state_counts_per_dataset_filtered.csv"
OUTPUT_DIR = "state_boxplot_tables_out_star"

# optional group column
COL_GROUP = "group"

SAVE_DPI = 300
RANDOM_SEED = 0

# ---- bigger fonts ----
FS_TITLE = 20
FS_LABEL = 18
FS_TICK  = 16
FS_STAR  = 18

# bracket styling
BRACKET_LW = 2.2
BOX_LW     = 2.4
MED_LW     = 3.0
WHISK_LW   = 2.2
CAP_LW     = 2.2

# how many y-space to reserve for brackets (as % of y-range)
BRACKET_PAD_FRAC = 0.04
BRACKET_STEP_FRAC = 0.05


# =========================
# Column auto-detection
# =========================
ANALYSIS_SETS = [
    {
        "tag": "base",
        "in_candidates":   ["In_pct", "In_pc", "In_percent", "In"],
        "anti_candidates": ["Anti_pct", "Anti_pc", "Anti_percent", "Anti"],
        "non_candidates":  [
            "Noncorr_pct", "Noncorr_pc", "Noncorr_percent", "Noncorr",
            "Non_pct", "Non_pc", "Non", "Non-corr"
        ],
    },
    {
        "tag": "out",
        "in_candidates":   ["Out_In_pct", "Out_In_pc", "Out_In_percent", "Out_In"],
        "anti_candidates": ["Out_Anti_pct", "Out_Anti_pc", "Out_Anti_percent", "Out_Anti"],
        "non_candidates":  [
            "Out_Noncorr_pct", "Out_Noncorr_pc", "Out_Noncorr_percent", "Out_Noncorr",
            "Out_Non_pct", "Out_Non_pc", "Out_Non_percent", "Out_Non",
            "Out_Nonc_pct", "Out_Nonc_pc", "Out_Nonc"
        ],
    },
]


# =========================
# Helpers
# =========================
def find_first_existing_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment (returns adjusted p-values in original order)."""
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    p_adj = np.empty(m, float)

    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min((m - rank) * pvals[idx], 1.0)
        running_max = max(running_max, adj)  # monotone
        p_adj[idx] = running_max
    return p_adj


def p_to_stars(p: float) -> str:
    """Common star mapping."""
    if not np.isfinite(p):
        return "n/a"
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def descriptives_table(p_in, p_anti, p_non) -> pd.DataFrame:
    arrs = {"In-phase": p_in, "Anti-phase": p_anti, "Non-corr": p_non}
    rows = []
    for name, x in arrs.items():
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        q1 = np.percentile(x, 25) if len(x) else np.nan
        q3 = np.percentile(x, 75) if len(x) else np.nan
        rows.append({
            "state": name,
            "N": int(len(x)),
            "mean_%": float(np.mean(x)) if len(x) else np.nan,
            "sd_%": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
            "median_%": float(np.median(x)) if len(x) else np.nan,
            "q1_%": float(q1),
            "q3_%": float(q3),
            "IQR_%": float(q3 - q1) if np.isfinite(q1) and np.isfinite(q3) else np.nan,
        })
    return pd.DataFrame(rows)


def tests_table(p_in, p_anti, p_non) -> pd.DataFrame:
    """Paired Friedman + posthoc paired Wilcoxon with Holm correction."""
    p_in = np.asarray(p_in, float)
    p_anti = np.asarray(p_anti, float)
    p_non = np.asarray(p_non, float)

    # complete-case only
    m = np.isfinite(p_in) & np.isfinite(p_anti) & np.isfinite(p_non)
    x = p_in[m]; y = p_anti[m]; z = p_non[m]
    n = len(x)

    if n < 2:
        return pd.DataFrame([{
            "test": "N/A",
            "comparison": "Not enough valid paired samples",
            "statistic": np.nan,
            "df": np.nan,
            "p_value": np.nan,
            "effect_size": np.nan,
            "effect_size_name": "",
        }])

    fried = friedmanchisquare(x, y, z)
    k = 3
    kendall_W = fried.statistic / (n * (k - 1)) if n > 0 else np.nan

    rows = [{
        "test": "Friedman (paired, 3 states)",
        "comparison": "In-phase vs Anti-phase vs Non-corr",
        "statistic": float(fried.statistic),
        "df": 2,
        "p_value": float(fried.pvalue),
        "effect_size": float(kendall_W),
        "effect_size_name": "Kendall's W",
    }]

    pairs = [
        ("In-phase", "Anti-phase", x, y, (1, 2)),
        ("In-phase", "Non-corr",   x, z, (1, 3)),
        ("Anti-phase", "Non-corr", y, z, (2, 3)),
    ]

    post = []
    for a, b, a1, b1, _ in pairs:
        w = wilcoxon(a1, b1, alternative="two-sided", zero_method="wilcox")
        diff_pp = (a1 - b1)
        post.append({
            "test": "Wilcoxon signed-rank (paired)",
            "comparison": f"{a} vs {b}",
            "statistic": float(w.statistic),
            "df": np.nan,
            "p_value_raw": float(w.pvalue),
            "median_diff_pp": float(np.median(diff_pp)),
            "mean_diff_pp": float(np.mean(diff_pp)),
        })

    post_df = pd.DataFrame(post)
    post_df["p_value_holm"] = holm_adjust(post_df["p_value_raw"].to_numpy(float))
    post_df["stars_holm"] = post_df["p_value_holm"].map(p_to_stars)

    return pd.concat([pd.DataFrame(rows), post_df], ignore_index=True)


def compute_posthoc_pairs_for_plot(p_in, p_anti, p_non):
    """
    Returns list of dicts for pairs:
      [{'x1':1,'x2':2,'p_holm':..., 'stars':...}, ...]
    Only complete-case used.
    """
    p_in = np.asarray(p_in, float)
    p_anti = np.asarray(p_anti, float)
    p_non = np.asarray(p_non, float)

    m = np.isfinite(p_in) & np.isfinite(p_anti) & np.isfinite(p_non)
    x = p_in[m]; y = p_anti[m]; z = p_non[m]
    if len(x) < 2:
        return []

    pairs = [
        ("In-phase", "Anti-phase", x, y, 1, 2),
        ("In-phase", "Non-corr",   x, z, 1, 3),
        ("Anti-phase", "Non-corr", y, z, 2, 3),
    ]
    raw_p = []
    tmp = []
    for a, b, a1, b1, x1, x2 in pairs:
        w = wilcoxon(a1, b1, alternative="two-sided", zero_method="wilcox")
        raw_p.append(float(w.pvalue))
        tmp.append((a, b, x1, x2, float(w.pvalue)))

    adj = holm_adjust(np.array(raw_p, float))
    out = []
    for (a, b, x1, x2, p_raw), p_holm in zip(tmp, adj):
        out.append({
            "a": a, "b": b,
            "x1": x1, "x2": x2,
            "p_raw": p_raw,
            "p_holm": float(p_holm),
            "stars": p_to_stars(float(p_holm)),
        })
    return out


def save_table_png(df: pd.DataFrame, out_png: Path, title: str, font_size: int = 11):
    """Render a pandas DataFrame as an image (matplotlib table)."""
    fig = plt.figure(figsize=(12, 0.6 + 0.38 * max(1, len(df))))
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.set_title(title, pad=12, fontsize=FS_TITLE)

    disp = df.copy()
    for c in disp.columns:
        if pd.api.types.is_numeric_dtype(disp[c]):
            disp[c] = disp[c].map(lambda v: "" if pd.isna(v) else f"{v:.4g}")

    table = ax.table(
        cellText=disp.values,
        colLabels=list(disp.columns),
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.2)

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def add_sig_brackets(ax, pairs, data_max, y_min=0.0, y_max=100.0):
    """
    Draw significance brackets for pairs where stars != 'ns'
    Pairs should have keys: x1, x2, stars, p_holm
    """
    if not pairs:
        return

    yr = (y_max - y_min)
    pad = BRACKET_PAD_FRAC * yr
    step = BRACKET_STEP_FRAC * yr

    # Use only significant pairs, and stack them
    sig_pairs = [p for p in pairs if p["stars"] != "ns" and p["stars"] != "n/a"]
    if not sig_pairs:
        return

    # sort by span (shorter first) so stacking looks nicer
    sig_pairs.sort(key=lambda d: (d["x2"] - d["x1"], d["p_holm"]))

    current_y = min(y_max - pad, data_max + pad)
    used_levels = []

    def overlaps(a1, a2, b1, b2):
        return not (a2 < b1 or b2 < a1)

    for p in sig_pairs:
        x1, x2 = p["x1"], p["x2"]

        # find a y-level not overlapping
        y = current_y
        for lvl in used_levels:
            # if overlap with any already drawn bracket at same y, push up
            if overlaps(x1, x2, lvl["x1"], lvl["x2"]) and abs(y - lvl["y"]) < 1e-9:
                y += step

        # draw
        h = 0.25 * step
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                linewidth=BRACKET_LW, color="black", zorder=5)

        ax.text((x1 + x2) / 2.0, y + h + 0.15 * step,
                p["stars"], ha="center", va="bottom",
                fontsize=FS_STAR, color="black", zorder=6)

        used_levels.append({"x1": x1, "x2": x2, "y": y})
        current_y = max(current_y, y)  # keep baseline

    # expand y-limit if needed
    top_needed = max([lvl["y"] for lvl in used_levels]) + step * 1.2
    if top_needed > y_max:
        ax.set_ylim(y_min, top_needed)


def save_boxplot_with_sig(p_in, p_anti, p_non, out_png: Path, title: str):
    """
    Boxplot that remains visible + significance brackets (Holm-corrected).
    - scatter first (zorder low)
    - boxplot later (zorder high)
    - thicker lines + patch_artist=True (transparent facecolor)
    - annotate significant pairs only
    """
    rng = np.random.default_rng(RANDOM_SEED)

    data_raw = [np.asarray(p_in, float), np.asarray(p_anti, float), np.asarray(p_non, float)]
    labels = ["In-phase", "Anti-phase", "Non-corr"]

    # NaN除去
    data = []
    for x in data_raw:
        x = x[np.isfinite(x)]
        data.append(x)

    # posthoc for plot (Holm)
    pairs = compute_posthoc_pairs_for_plot(p_in, p_anti, p_non)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(1, 1, 1)

    # scatter first
    for i, x in enumerate(data, start=1):
        if len(x) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(x))
        ax.scatter(
            np.full_like(x, i, dtype=float) + jitter, x,
            s=35, alpha=0.35, linewidths=0,
            zorder=2
        )

    # boxplot later
    bp = ax.boxplot(
        data,
        labels=labels,
        showfliers=False,
        widths=0.5,
        patch_artist=True,
        boxprops=dict(linewidth=BOX_LW),
        medianprops=dict(linewidth=MED_LW),
        whiskerprops=dict(linewidth=WHISK_LW),
        capprops=dict(linewidth=CAP_LW),
    )

    # transparent boxes
    for b in bp["boxes"]:
        b.set_facecolor("none")
        b.set_zorder(3)
    for key in ["medians", "whiskers", "caps"]:
        for obj in bp[key]:
            obj.set_zorder(3)

    # axes styles (bigger fonts)
    ax.set_ylabel("Probability [%]", fontsize=FS_LABEL)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.tick_params(axis="both", labelsize=FS_TICK)

    # add significance brackets
    # data_max should consider points & whiskers
    data_max = np.nanmax([np.nanmax(x) if len(x) else np.nan for x in data])
    if np.isfinite(data_max):
        add_sig_brackets(ax, pairs, data_max=data_max, y_min=0.0, y_max=ax.get_ylim()[1])

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def run_one_set(df: pd.DataFrame, outdir: Path, set_cfg: dict):
    tag = set_cfg["tag"]

    col_in = find_first_existing_col(df, set_cfg["in_candidates"])
    col_anti = find_first_existing_col(df, set_cfg["anti_candidates"])
    col_non = find_first_existing_col(df, set_cfg["non_candidates"])

    if col_in is None or col_anti is None or col_non is None:
        print(f"[WARN] Skip set '{tag}': columns not found."
              f" in={col_in}, anti={col_anti}, non={col_non}")
        return

    # percent arrays
    p_in = pd.to_numeric(df[col_in], errors="coerce").to_numpy(float)
    p_anti = pd.to_numeric(df[col_anti], errors="coerce").to_numpy(float)
    p_non = pd.to_numeric(df[col_non], errors="coerce").to_numpy(float)

    # ---- Boxplot (ALL) with sig ----
    save_boxplot_with_sig(
        p_in, p_anti, p_non,
        outdir / f"boxplot_states_all__{tag}__sig.png",
        title=f"State probabilities (ALL datasets) [{tag}]"
    )

    # ---- Descriptives ----
    desc = descriptives_table(p_in, p_anti, p_non)
    desc.to_csv(outdir / f"table_descriptives__{tag}.csv", index=False)
    save_table_png(
        desc,
        outdir / f"table_descriptives__{tag}.png",
        title=f"Descriptive statistics (probability %) [{tag}]"
    )

    # ---- Tests ----
    tests = tests_table(p_in, p_anti, p_non)
    tests.to_csv(outdir / f"table_tests__{tag}.csv", index=False)
    save_table_png(
        tests,
        outdir / f"table_tests__{tag}.png",
        title=f"Statistical tests (paired) [{tag}]"
    )

    # ---- Optional: by group (boxplot with sig) ----
    if COL_GROUP in df.columns:
        for g in sorted(df[COL_GROUP].dropna().unique()):
            dfg = df[df[COL_GROUP] == g].copy()
            if len(dfg) < 2:
                continue

            gi = pd.to_numeric(dfg[col_in], errors="coerce").to_numpy(float)
            ga = pd.to_numeric(dfg[col_anti], errors="coerce").to_numpy(float)
            gn = pd.to_numeric(dfg[col_non], errors="coerce").to_numpy(float)

            save_boxplot_with_sig(
                gi, ga, gn,
                outdir / f"boxplot_states_group_{g}__{tag}__sig.png",
                title=f"State probabilities (group={g}) [{tag}]"
            )

    print(f"[OK] done set '{tag}': using columns: {col_in}, {col_anti}, {col_non}")


def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    for cfg in ANALYSIS_SETS:
        run_one_set(df, outdir, cfg)

    print(f"[OK] Saved outputs to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
