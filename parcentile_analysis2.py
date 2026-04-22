#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
state_counts_per_dataset_filtered.csv を用いて，
3 グループ間で同期状態 (In / Anti / Noncorr) の発生確率に差があるかを検定するスクリプト。

変更点（ご要望）:
  - 出力図の「縦横サイズ」をユーザー設定で変更可能にした
  - boxplot の「ボックス間の隙間」をユーザー設定で変更可能にした
    * positions の間隔 (GROUP_SPACING) で調整
    * widths (BOX_WIDTH) でボックスの太さも調整可能
  - subplot 間の隙間もユーザー設定で変更可能にした (WSPACE/HSPACE)

出力は元コードと同じ（統計表・GLM・カイ二乗結果・図）です。
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


# ========= ユーザー設定 =========
INPUT_CSV = r"C:\Users\tontk\Documents\analysis_sync\output\lp8_0.25\state_counts_per_dataset_filtered.csv"
OUTPUT_DIR = r"parcentile_analysis\lp8_0.25"

# ---- Figure layout controls (NEW) ----
FIG_W = 12.0          # 図の横幅（inch）
FIG_H = 4.2           # 図の縦幅（inch）
DPI_FIG = 600

# サブプロット間の隙間
SUBPLOT_WSPACE = 0.25
SUBPLOT_HSPACE = 0.20

# ---- Box spacing controls (NEW) ----
GROUP_SPACING = 1.20  # グループ間隔（大きいほどボックス間が空く）
BOX_WIDTH = 0.55      # ボックスの太さ（小さいほど細い）

# ---- Scatter jitter controls (optional) ----
JITTER_SD = 0.05      # 点の横方向ゆらぎ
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

    anova_df = pd.DataFrame(anova_rows)
    anova_df.to_csv(out_dir / "per_state_group_tests.csv", index=False)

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

    glm_df = pd.DataFrame(glm_table_rows)
    glm_df.to_csv(out_dir / "glm_binomial_results.csv", index=False)

    # ---------- 4) dataset レベルの要約統計 ----------
    summary_by_group = (
        df.groupby("group")[["In_prop", "Anti_prop", "Noncorr_prop"]]
        .agg(["mean", "std", "count"])
        .rename_axis("group")
    )
    summary_by_group.to_csv(out_dir / "state_proportions_summary_by_group.csv")

    # ---------- 5) 図: 比率の箱ひげ＋ドット図（レイアウト調整可能） ----------
    plt.rcParams["figure.dpi"] = 150

    state_cols = ["In_prop", "Anti_prop", "Noncorr_prop"]
    state_labels = ["In-phase", "Anti-phase", "Non-corr"]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, FIG_H), sharey=True)
    fig.subplots_adjust(wspace=SUBPLOT_WSPACE, hspace=SUBPLOT_HSPACE)

    group_colors = {"B": "tab:blue", "R": "tab:red", "W": "gray"}
    for g in groups:
        if g not in group_colors:
            group_colors[g] = "tab:gray"

    # positions を等間隔ではなく GROUP_SPACING で指定
    positions = np.arange(len(groups), dtype=float) * float(GROUP_SPACING)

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
            patch.set_alpha(0.4)

        # dataset ごとの点を重ねる
        for i, g in enumerate(groups):
            vals = df[df["group"] == g][state_col].values
            x = np.random.normal(loc=positions[i], scale=float(JITTER_SD), size=len(vals))
            ax.scatter(
                x,
                vals,
                s=30,
                color=group_colors[g],
                edgecolor="black",
                linewidth=0.5,
                alpha=0.9,
                zorder=3,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(groups)
        ax.set_title(state_label)
        ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)

        # xlim を positions + BOX_WIDTH から自動調整（端切れ防止）
        pad = max(0.3, BOX_WIDTH)
        ax.set_xlim(positions[0] - pad, positions[-1] + pad)

        if ax is axes[0]:
            ax.set_ylabel("Proportion")

    fig.tight_layout()
    fig.savefig(out_dir / "state_proportions_boxplot.png", dpi=DPI_FIG)
    fig.savefig(out_dir / "state_proportions_boxplot.pdf")

    print(f"解析完了: 結果は {out_dir} に保存しました。")


if __name__ == "__main__":
    main()
