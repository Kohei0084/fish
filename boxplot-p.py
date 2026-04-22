#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Boxplot + Tables + Friedman/Wilcoxon(Holm) for state probabilities

- Analyze BOTH (auto-detect):
  1) base columns: In_* / Anti_* / Non*
  2) Out_ columns: Out_In_* / Out_Anti_* / Out_Non*

Outputs (per analysis-set tag):
  - boxplot_states_all__{tag}.png
  - table_descriptives__{tag}.csv / .png
  - table_tests__{tag}.csv / .png
  - (optional) boxplot_states_group_{group}__{tag}.png

Note:
- "box not visible" issue is handled by:
  * draw scatter first (lower zorder)
  * draw boxplot later (higher zorder)
  * thicker lines + patch_artist=True + transparent facecolor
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
OUTPUT_DIR = "state_boxplot_tables_out"

# group column (optional)
COL_GROUP = "group"

SAVE_DPI = 250
RANDOM_SEED = 0


# =========================
# Column auto-detection settings
# =========================
# candidates は「CSVにありそうな列名候補」を上から順に試し、最初に見つかったものを使います。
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
        running_max = max(running_max, adj)  # enforce monotonicity
        p_adj[idx] = running_max
    return p_adj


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

    # Global: Friedman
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

    # Posthoc: Wilcoxon signed-rank + Holm
    pairs = [
        ("In-phase", "Anti-phase", x, y),
        ("In-phase", "Non-corr",   x, z),
        ("Anti-phase", "Non-corr", y, z),
    ]

    post = []
    for a, b, a1, b1 in pairs:
        w = wilcoxon(a1, b1, alternative="two-sided", zero_method="wilcox")
        diff_pp = (a1 - b1)  # percentage points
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

    return pd.concat([pd.DataFrame(rows), post_df], ignore_index=True)


def save_table_png(df: pd.DataFrame, out_png: Path, title: str, font_size: int = 10):
    """Render a pandas DataFrame as an image (matplotlib table)."""
    fig = plt.figure(figsize=(12, 0.6 + 0.35 * max(1, len(df))))
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.set_title(title, pad=12)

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


def save_boxplot(p_in, p_anti, p_non, out_png: Path, title: str):
    """
    Boxplot that remains visible:
    - scatter first (zorder low)
    - boxplot later (zorder high)
    - thicker lines + patch_artist=True with transparent facecolor
    """
    rng = np.random.default_rng(RANDOM_SEED)

    data_raw = [np.asarray(p_in, float), np.asarray(p_anti, float), np.asarray(p_non, float)]
    labels = ["In-phase", "Anti-phase", "Non-corr"]

    # NaN除去
    data = []
    for x in data_raw:
        x = x[np.isfinite(x)]
        data.append(x)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    # (1) scatter first (under)
    for i, x in enumerate(data, start=1):
        if len(x) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(x))
        ax.scatter(
            np.full_like(x, i, dtype=float) + jitter, x,
            s=18, alpha=0.35, linewidths=0,
            zorder=2
        )

    # (2) boxplot later (over) with thicker lines
    bp = ax.boxplot(
        data,
        labels=labels,
        showfliers=False,
        widths=0.5,
        patch_artist=True,
        boxprops=dict(linewidth=2.0),
        medianprops=dict(linewidth=2.2),
        whiskerprops=dict(linewidth=2.0),
        capprops=dict(linewidth=2.0),
    )

    # Make boxes transparent (no color specification)
    for b in bp["boxes"]:
        b.set_facecolor("none")
        b.set_zorder(3)
    for key in ["medians", "whiskers", "caps"]:
        for obj in bp[key]:
            obj.set_zorder(3)

    ax.set_ylabel("Probability [%]")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(title)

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

    # numeric arrays (percent)
    p_in = pd.to_numeric(df[col_in], errors="coerce").to_numpy(float)
    p_anti = pd.to_numeric(df[col_anti], errors="coerce").to_numpy(float)
    p_non = pd.to_numeric(df[col_non], errors="coerce").to_numpy(float)

    # ---- Boxplot (ALL) ----
    save_boxplot(
        p_in, p_anti, p_non,
        outdir / f"boxplot_states_all__{tag}.png",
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

    # ---- Optional: by group (boxplot only) ----
    if COL_GROUP in df.columns:
        groups = sorted(df[COL_GROUP].dropna().unique())
        for g in groups:
            dfg = df[df[COL_GROUP] == g].copy()
            if len(dfg) < 2:
                continue

            gi = pd.to_numeric(dfg[col_in], errors="coerce").to_numpy(float)
            ga = pd.to_numeric(dfg[col_anti], errors="coerce").to_numpy(float)
            gn = pd.to_numeric(dfg[col_non], errors="coerce").to_numpy(float)

            save_boxplot(
                gi, ga, gn,
                outdir / f"boxplot_states_group_{g}__{tag}.png",
                title=f"State probabilities (group={g}) [{tag}]"
            )

    print(f"[OK] done set '{tag}': using columns: {col_in}, {col_anti}, {col_non}")


# =========================
# Main
# =========================
def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    for cfg in ANALYSIS_SETS:
        run_one_set(df, outdir, cfg)

    print(f"[OK] Saved outputs to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
