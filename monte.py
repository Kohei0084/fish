#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Monte Carlo (permutation) test for compositional probabilities:
In-phase / Anti-phase / Non-corr (sum to 1 within each dataset)

Why this is appropriate:
- 3 probabilities per dataset are NOT independent (repeated-measures)
- sum-to-1 constraint (compositional data)
- small N (9 per group) -> permutation test is robust and easy to explain

This script:
1) builds per-dataset probabilities from counts
2) Global test (3 states differ?) via MC permutation of state labels within each dataset
   - uses Friedman Q statistic
3) Pairwise tests via paired permutation (sign-flip) test (two-sided)
   - Holm correction for 3 pairwise comparisons
4) Creates box + jitter plots (points colored by group) for:
   - ALL datasets
   - by group (optional)
5) Exports figures + tables

Input CSV must contain:
- In_count, Anti_count, Noncorr_count
- group (optional)
- dataset (optional)
"""

from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# User settings
# =========================
INPUT_CSV  = r"C:\Users\tontk\Documents\analysis_sync\output\lp8_0.25\state_counts_per_dataset_filtered.csv"
OUTPUT_DIR = r"state_probs_mc_out"

COL_DATASET = "dataset"
COL_GROUP   = "group"  # optional

# Choose which columns to use:
#   MODE="base": use In_count/Anti_count/Noncorr_count
#   MODE="out" : use Out_In_count/Out_Anti_count/Out_Noncorr_count
MODE = "base"

# Monte Carlo iterations
B_GLOBAL  = 50000    # global 3-state test
B_PAIR    = 200000   # pairwise sign-flip tests
SEED      = 1

# Plot settings
DPI_PNG = 600
FIG_W_ALL, FIG_H_ALL = 7.2, 4.2
FIG_W_GRP, FIG_H_GRP = 7.2, 4.2

FS_TITLE = 16
FS_AX    = 12
FS_TICK  = 12
FS_ANN   = 11

JITTER = 0.10
POINT_SIZE = 40
POINT_ALPHA = 0.75
POINT_EDGE_LW = 0.6

LW_AX  = 1.2
LW_REF = 1.2
BOX_WIDTH = 0.55

# group dot colors
DOT_COLORS = {"B": "tab:blue", "R": "tab:red", "W": "gray"}

# =========================
# Helpers: stats
# =========================
def ensure_columns(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}\nAvailable: {list(df.columns)}")

def holm_adjust(pvals):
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
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "n.s."

def format_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.3g}"

def friedman_Q_fast(X):
    """
    Friedman Q statistic computed fast for X shape (n, 3).
    Handles ties via average ranks.
    """
    X = np.asarray(X, float)
    n, k = X.shape
    less = (X[:, :, None] > X[:, None, :]).sum(axis=2)
    eq   = (X[:, :, None] == X[:, None, :]).sum(axis=2)
    R = less + (eq + 1.0) / 2.0   # average ranks
    Rj = R.sum(axis=0)
    Q = (12.0 / (n * k * (k + 1.0))) * np.sum(Rj**2) - 3.0 * n * (k + 1.0)
    return float(Q)

def mc_perm_friedman(X, B=50000, seed=0):
    """
    Global test: are the 3 states different?
    Null: within each dataset, state labels are exchangeable.
    MC permutation: shuffle columns within each row.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    n, k = X.shape
    perms = np.array(list(itertools.permutations(range(k))), dtype=int)  # (6,3)

    Q_obs = friedman_Q_fast(X)
    cnt = 0
    for _ in range(B):
        idx = rng.integers(0, len(perms), size=n)
        Xp = X[np.arange(n)[:, None], perms[idx]]
        if friedman_Q_fast(Xp) >= Q_obs - 1e-12:
            cnt += 1
    p = (cnt + 1) / (B + 1)
    return Q_obs, float(p)

def mc_paired_signflip(x, y, B=200000, seed=0):
    """
    Pairwise test (two-sided): dataset-paired permutation using sign-flips.
    Null: difference is symmetric around 0.
    Statistic: mean difference.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = x - y
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan, np.nan, 0

    T_obs = float(d.mean())

    # vectorized sign flips
    signs = rng.choice([-1.0, 1.0], size=(B, d.size))
    T_perm = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(T_perm) >= abs(T_obs)) + 1) / (B + 1)
    return T_obs, float(p), int(d.size)

# =========================
# Helpers: plotting
# =========================
def set_rc():
    plt.rcParams.update({
        "axes.linewidth": LW_AX,
        "xtick.major.width": LW_AX,
        "ytick.major.width": LW_AX,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def draw_box_jitter(ax, x_pos, y, groups=None, rng=None):
    y = np.asarray(y, float)
    mask = np.isfinite(y)
    y = y[mask]
    if rng is None:
        rng = np.random.default_rng(0)

    if y.size >= 2:
        bp = ax.boxplot(
            [y],
            positions=[x_pos],
            widths=BOX_WIDTH,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor="white", edgecolor="black", linewidth=LW_AX),
            medianprops=dict(color="black", linewidth=LW_AX),
            whiskerprops=dict(color="black", linewidth=LW_AX),
            capprops=dict(color="black", linewidth=LW_AX),
        )
        for key in ["boxes", "medians", "whiskers", "caps"]:
            for art in bp[key]:
                art.set_zorder(1)

    # jitter points
    if groups is None:
        col = "black"
        xs = x_pos + rng.uniform(-JITTER, JITTER, size=y.size)
        ax.scatter(xs, y, s=POINT_SIZE, alpha=POINT_ALPHA,
                   c=col, edgecolors="white", linewidths=POINT_EDGE_LW, zorder=3)
    else:
        groups = np.asarray(groups)[mask]
        xs = x_pos + rng.uniform(-JITTER, JITTER, size=y.size)
        cols = [DOT_COLORS.get(str(g), "black") for g in groups]
        ax.scatter(xs, y, s=POINT_SIZE, alpha=POINT_ALPHA,
                   c=cols, edgecolors="white", linewidths=POINT_EDGE_LW, zorder=3)

def add_sig_bar(ax, x1, x2, y, p, dh=1.5, barh=0.6, fs=FS_ANN):
    """
    draw significance bracket between x1 and x2 at height y (data coords)
    """
    ax.plot([x1, x1, x2, x2], [y, y+barh, y+barh, y], lw=LW_AX, c="black", clip_on=False)
    ax.text((x1+x2)/2, y+barh+dh, f"{p_to_stars(p)} (p={format_p(p)})",
            ha="center", va="bottom", fontsize=fs)

def export_fig(fig, out_base: Path):
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=DPI_PNG)
    plt.close(fig)

def make_plot(df_use, out_base, title_suffix="ALL"):
    # probabilities in %
    y_in   = df_use["p_in"]   * 100.0
    y_anti = df_use["p_anti"] * 100.0
    y_non  = df_use["p_non"]  * 100.0
    groups = df_use[COL_GROUP].values if COL_GROUP in df_use.columns else None

    X = df_use[["p_in", "p_anti", "p_non"]].to_numpy(float)

    # global MC Friedman
    Q_obs, p_global = mc_perm_friedman(X, B=B_GLOBAL, seed=SEED)

    # pairwise MC sign-flip (two-sided)
    pairs = [("In-phase", "Anti-phase", "p_in", "p_anti", 1, 2),
             ("In-phase", "Non-corr",   "p_in", "p_non",  1, 3),
             ("Anti-phase","Non-corr",  "p_anti","p_non", 2, 3)]
    raw = []
    stats = []
    for name1, name2, c1, c2, x1, x2 in pairs:
        T, p, n = mc_paired_signflip(df_use[c1].to_numpy(float),
                                     df_use[c2].to_numpy(float),
                                     B=B_PAIR, seed=SEED+10+x1*3+x2)
        raw.append(p)
        stats.append((name1, name2, T, p, n, x1, x2))
    adj = holm_adjust(np.array(raw, float))
    for i in range(len(stats)):
        stats[i] = (*stats[i], float(adj[i]))

    # ---- plotting ----
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(FIG_W_ALL, FIG_H_ALL))
    ax = fig.add_subplot(1, 1, 1)

    # reference line (optional)
    ax.axhline(0, lw=0)  # placeholder (keep style consistent)

    draw_box_jitter(ax, 1, y_in,   groups=groups, rng=rng)
    draw_box_jitter(ax, 2, y_anti, groups=groups, rng=rng)
    draw_box_jitter(ax, 3, y_non,  groups=groups, rng=rng)

    ax.set_xlim(0.4, 3.6)
    ax.set_ylim(0, 100)
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(["In-phase", "Anti-phase", "Non-corr"], fontsize=FS_TICK)
    ax.set_ylabel("Probability [%]", fontsize=FS_AX)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(axis="y", alpha=0.25)

    ax.set_title(f"State probabilities ({title_suffix}) [{MODE}]",
                 fontsize=FS_TITLE, pad=10)

    # annotate global p above axis
    ax.text(0.5, 1.02,
            f"Global (MC Friedman): Q={Q_obs:.2f}, p={format_p(p_global)}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=FS_ANN)

    # significance bars (use Holm-adjusted p)
    y_max = float(np.nanmax(np.r_[y_in, y_anti, y_non]))
    base_y = min(92, y_max + 6)  # keep inside 0-100
    step = 6.0
    # order: 1-2, 2-3, 1-3
    s12 = stats[0]; s13 = stats[1]; s23 = stats[2]
    add_sig_bar(ax, s12[5], s12[6], base_y,       s12[-1])
    add_sig_bar(ax, s23[5], s23[6], base_y-step,  s23[-1])
    add_sig_bar(ax, s13[5], s13[6], base_y+step,  s13[-1])

    # legend for groups
    if groups is not None:
        handles = []
        labels = []
        for g in ["B","R","W"]:
            if (df_use[COL_GROUP] == g).any():
                h = plt.Line2D([0],[0], marker="o", linestyle="",
                               markerfacecolor=DOT_COLORS[g], markeredgecolor="white",
                               markersize=8, alpha=0.9)
                handles.append(h); labels.append(g)
        if handles:
            ax.legend(handles, labels, title="group", frameon=False, loc="upper right")

    export_fig(fig, out_base)

    # table rows
    out_rows = [{
        "scope": title_suffix,
        "mode": MODE,
        "global_Q": Q_obs,
        "global_p": p_global,
        "B_global": B_GLOBAL,
        "B_pair": B_PAIR,
        "N_datasets": int(len(df_use)),
    }]
    pair_rows = []
    for (name1, name2, T, p, n, x1, x2, p_holm) in stats:
        pair_rows.append({
            "scope": title_suffix,
            "state1": name1,
            "state2": name2,
            "mean_diff(state1-state2)": T,
            "p_raw": p,
            "p_holm": p_holm,
            "N": n,
        })
    return pd.DataFrame(out_rows), pd.DataFrame(pair_rows)

# =========================
# Main
# =========================
def main():
    set_rc()
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    if COL_DATASET not in df.columns:
        df[COL_DATASET] = df.index.astype(str)

    if MODE == "base":
        c_in, c_anti, c_non = "In_count", "Anti_count", "Noncorr_count"
    elif MODE == "out":
        c_in, c_anti, c_non = "Out_In_count", "Out_Anti_count", "Out_Noncorr_count"
    else:
        raise ValueError("MODE must be 'base' or 'out'")

    ensure_columns(df, [c_in, c_anti, c_non, COL_DATASET])
    if COL_GROUP in df.columns:
        pass  # ok

    counts = df[[c_in, c_anti, c_non]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    n = counts.sum(axis=1, keepdims=True)
    p = np.where(n > 0, counts / n, np.nan)

    df_use = df.copy()
    df_use["p_in"]   = p[:,0]
    df_use["p_anti"] = p[:,1]
    df_use["p_non"]  = p[:,2]
    df_use = df_use[np.isfinite(df_use["p_in"]) & np.isfinite(df_use["p_anti"]) & np.isfinite(df_use["p_non"])].copy()

    # ALL
    all_summary, all_pairs = make_plot(df_use, outdir / "fig_state_probs_all", title_suffix="ALL datasets")

    # By group
    grp_summaries = [all_summary]
    grp_pairs = [all_pairs]
    if COL_GROUP in df_use.columns:
        for g in sorted(df_use[COL_GROUP].dropna().unique()):
            dfg = df_use[df_use[COL_GROUP] == g].copy()
            if len(dfg) == 0:
                continue
            s, ptab = make_plot(dfg, outdir / f"fig_state_probs_group_{g}", title_suffix=f"group {g}")
            grp_summaries.append(s)
            grp_pairs.append(ptab)

    pd.concat(grp_summaries, ignore_index=True).to_csv(outdir / "table_mc_global.csv", index=False)
    pd.concat(grp_pairs, ignore_index=True).to_csv(outdir / "table_mc_pairwise.csv", index=False)

    print(f"[OK] Saved to: {outdir.resolve()}")

if __name__ == "__main__":
    main()
