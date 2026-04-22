#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
state_counts_per_dataset_filtered.csv を用いて，
3 グループ間で同期状態 (In / Anti / Noncorr) の発生確率に差があるかを検定するスクリプト。

解析（chi2 / ANOVA/Kruskal / GLM / 集計）は変更しない。
図のみ：2段組向けに横幅を狭め、箱間隔を詰め、点を透過、点の黒縁を削除。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


# ========= ユーザー設定 =========
INPUT_CSV = r"C:\Users\tontk\Documents\analysis_sync\output\lp8_0.25\state_counts_per_dataset_filtered.csv"
OUTPUT_DIR = r"parcentile_analysis\lp8_0.25_narrow"

# ---- Figure layout controls (two-column friendly) ----
FIG_W = 6.8
FIG_H = 2.6
DPI_FIG = 600

# サブプロット間の隙間（横）
SUBPLOT_WSPACE = 0.10

# 図の外側余白
MARGIN_LEFT   = 0.08
MARGIN_RIGHT  = 0.995
MARGIN_BOTTOM = 0.18
MARGIN_TOP    = 0.86

# ---- Box spacing controls ----
GROUP_SPACING = 0.72   # B-R, R-W を詰める
BOX_WIDTH = 0.48

# ---- Scatter controls ----
JITTER_SD = 0.035
POINT_SIZE = 26
POINT_ALPHA = 0.65     # 点を透過
# ★黒縁は使わないので edge の設定は無し

# ---- Typography ----
FS_TITLE = 10.5
FS_LABEL = 10.0
FS_TICK  = 9.5
LW_AX    = 0.9
LW_GRID  = 0.6

# Colors
group_colors = {"B": "tab:blue", "R": "tab:red", "W": "gray"}
# ===============================


def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- データ読み込み ----------
    df = pd.read_csv(INPUT_CSV)

    required_cols = [
        "dataset", "group", "n_windows",
        "In_count", "Anti_count", "Noncorr_count",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"必要な列が CSV にありません: {missing}")

    df = df[df["n_windows"] > 0].copy()

    df["In_prop"] = df["In_count"] / df["n_windows"]
    df["Anti_prop"] = df["Anti_count"] / df["n_windows"]
    df["Noncorr_prop"] = df["Noncorr_count"] / df["n_windows"]

    groups = sorted(df["group"].unique())
    for g in groups:
        if g not in group_colors:
            group_colors[g] = "tab:gray"

    # ---------- 1) グループ × 状態 カイ二乗検定 ----------
    agg = df.groupby("group")[["In_count", "Anti_count", "Noncorr_count"]].sum()
    agg["total_windows"] = agg[["In_count", "Anti_count", "Noncorr_count"]].sum(axis=1)
    agg["In_prop"] = agg["In_count"] / agg["total_windows"]
    agg["Anti_prop"] = agg["Anti_count"] / agg["total_windows"]
    agg["Noncorr_prop"] = agg["Noncorr_count"] / agg["total_windows"]

    chi2, p_chi2, dof, expected = stats.chi2_contingency(
        agg[["In_count", "Anti_count", "Noncorr_count"]].values
    )

    agg.to_csv(out_dir / "agg_counts_per_group.csv")
    with open(out_dir / "chi2_global_test.txt", "w", encoding="utf-8") as f:
        f.write("Chi-square test of independence (group × state)\n")
        f.write(f"chi2 = {chi2:.3f}, df = {dof}, p = {p_chi2:.4g}\n\n")
        f.write("Expected counts under H0 (same distribution across groups):\n")
        exp_df = pd.DataFrame(
            expected,
            index=agg.index,
            columns=["In_exp", "Anti_exp", "Noncorr_exp"],
        )
        f.write(exp_df.to_string(float_format=lambda x: f"{x:.2f}"))

    # ---------- 2) dataset レベルの比率に対する ANOVA / Kruskal ----------
    anova_rows = []
    for state_col in ["In_prop", "Anti_prop", "Noncorr_prop"]:
        grouped_vals = [grp[state_col].values for _, grp in df.groupby("group")]
        F, p_anova = stats.f_oneway(*grouped_vals)
        H, p_kw = stats.kruskal(*grouped_vals)

        anova_rows.append(
            {
                "state": state_col.replace("_prop", ""),
                "anova_F": F,
                "anova_p": p_anova,
                "kruskal_H": H,
                "kruskal_p": p_kw,
            }
        )

    pd.DataFrame(anova_rows).to_csv(out_dir / "per_state_group_tests.csv", index=False)

    # ---------- 3) Binomial GLM (ロジスティック回帰) ----------
    glm_table_rows = []
    for state_name, count_col in [
        ("In", "In_count"),
        ("Anti", "Anti_count"),
        ("Noncorr", "Noncorr_count"),
    ]:
        prop_col = f"{state_name}_prop"
        df[prop_col] = df[count_col] / df["n_windows"]

        model = smf.glm(
            formula=f"{prop_col} ~ C(group)",
            data=df,
            family=sm.families.Binomial(),
            freq_weights=df["n_windows"],
        )
        res = model.fit()

        coef_table = res.summary2().tables[1]
        for param, row in coef_table.iterrows():
            glm_table_rows.append(
                {
                    "state": state_name,
                    "param": param,
                    "coef": row["Coef."],
                    "SE": row["Std.Err."],
                    "z": row["z"],
                    "p": row["P>|z|"],
                }
            )

    pd.DataFrame(glm_table_rows).to_csv(out_dir / "glm_binomial_results.csv", index=False)

    # ---------- 4) dataset レベルの要約統計 ----------
    (
        df.groupby("group")[["In_prop", "Anti_prop", "Noncorr_prop"]]
        .agg(["mean", "std", "count"])
        .rename_axis("group")
        .to_csv(out_dir / "state_proportions_summary_by_group.csv")
    )

    # ---------- 5) 図: 比率の箱ひげ＋ドット図 ----------
    plt.rcParams.update({
        "font.size": FS_LABEL,
        "axes.linewidth": LW_AX,
        "xtick.major.width": LW_AX,
        "ytick.major.width": LW_AX,
    })

    state_cols = ["In_prop", "Anti_prop", "Noncorr_prop"]
    state_labels = ["In-phase", "Anti-phase", "Non-corr"]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, FIG_H), sharey=True)
    fig.subplots_adjust(
        left=MARGIN_LEFT, right=MARGIN_RIGHT,
        bottom=MARGIN_BOTTOM, top=MARGIN_TOP,
        wspace=SUBPLOT_WSPACE
    )

    positions = np.arange(len(groups), dtype=float) * float(GROUP_SPACING)
    rng = np.random.default_rng(0)

    for ax, state_col, state_label in zip(axes, state_cols, state_labels):
        data_for_box = [df[df["group"] == g][state_col].values for g in groups]

        bp = ax.boxplot(
            data_for_box,
            positions=positions,
            widths=float(BOX_WIDTH),
            patch_artist=True,
            showfliers=False,
        )

        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(group_colors[g])
            patch.set_alpha(0.35)
            patch.set_linewidth(LW_AX)

        # dataset ごとの点（★黒縁なし）
        for i, g in enumerate(groups):
            vals = df[df["group"] == g][state_col].values
            x = rng.normal(loc=positions[i], scale=float(JITTER_SD), size=len(vals))
            ax.scatter(
                x, vals,
                s=POINT_SIZE,
                color=group_colors[g],
                alpha=POINT_ALPHA,
                zorder=3,
                edgecolors="none",   # ★縁取りなし
                linewidths=0.0
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(groups, fontsize=FS_TICK)
        ax.set_title(state_label, fontsize=FS_TITLE, pad=6)

        ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.25, linewidth=LW_GRID)

        pad = max(0.18, BOX_WIDTH * 0.55)
        ax.set_xlim(positions[0] - pad, positions[-1] + pad)

        ax.tick_params(axis="y", labelsize=FS_TICK)

        if ax is axes[0]:
            ax.set_ylabel("Proportion", fontsize=FS_LABEL)

    fig.savefig(out_dir / "state_proportions_boxplot.png", dpi=DPI_FIG, bbox_inches="tight")
    fig.savefig(out_dir / "state_proportions_boxplot.pdf", bbox_inches="tight")

    print(f"解析完了: 結果は {out_dir} に保存しました。")


if __name__ == "__main__":
    main()
