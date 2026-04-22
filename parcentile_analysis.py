#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
state_counts_per_dataset_filtered.csv を用いて，
3 グループ間で同期状態 (In / Anti / Noncorr) の
発生確率に差があるかを検定するスクリプト。

主な解析:
  1) グループ × 状態の集計表に対するカイ二乗検定
  2) 各状態ごとの一元配置 ANOVA / Kruskal-Wallis 検定
     （単位は dataset ごとの割合）
  3) 各状態ごとの Binomial GLM（ロジスティック回帰）
       logit(p_state) ~ C(group), n_windows を重みとして考慮

出力:
  OUTPUT_DIR/
    - agg_counts_per_group.csv
        -> グループごとの合計カウントと比率
    - state_proportions_summary_by_group.csv
        -> dataset レベルの比率の mean, sd, n
    - per_state_group_tests.csv
        -> 各状態ごとの ANOVA / Kruskal p 値
    - glm_binomial_results.csv
        -> Binomial GLM の係数・p 値
    - chi2_global_test.txt
        -> カイ二乗検定の結果
    - state_proportions_boxplot.png / .pdf
        -> 各状態の比率の箱ひげ＋ドット図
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
OUTPUT_DIR = r"parcentile_analysis\lp8_0.25"   # 好きな出力フォルダに変更可
# ===============================


def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- データ読み込み ----------
    df = pd.read_csv(INPUT_CSV)

    # 前提とする列名:
    #   dataset, group, n_windows,
    #   In_count, Anti_count, Noncorr_count
    required_cols = [
        "dataset", "group", "n_windows",
        "In_count", "Anti_count", "Noncorr_count",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"必要な列が CSV にありません: {missing}")

    # 有効ウィンドウ数 0 の行は除外
    df = df[df["n_windows"] > 0].copy()

    # 各状態の比率（dataset 単位）
    df["In_prop"] = df["In_count"] / df["n_windows"]
    df["Anti_prop"] = df["Anti_count"] / df["n_windows"]
    df["Noncorr_prop"] = df["Noncorr_count"] / df["n_windows"]

    # グループ順（B/R/W など）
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

    # 保存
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
    results_anova = {}
    results_kw = {}

    for state_col in ["In_prop", "Anti_prop", "Noncorr_prop"]:
        grouped_vals = [grp[state_col].values for _, grp in df.groupby("group")]
        # 一元配置 ANOVA
        F, p_anova = stats.f_oneway(*grouped_vals)
        # Kruskal-Wallis 検定（ノンパラ）
        H, p_kw = stats.kruskal(*grouped_vals)

        results_anova[state_col] = (F, p_anova)
        results_kw[state_col] = (H, p_kw)

    anova_rows = []
    for state_col in ["In_prop", "Anti_prop", "Noncorr_prop"]:
        state_name = state_col.replace("_prop", "")
        F, p_anova = results_anova[state_col]
        H, p_kw = results_kw[state_col]
        anova_rows.append(
            {
                "state": state_name,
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

        # logit(p_state) ~ C(group)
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
                    "param": param,          # Intercept, C(group)[T.R] など
                    "coef": row["Coef."],
                    "SE": row["Std.Err."],
                    "z": row["z"],
                    "p": row["P>|z|"],
                }
            )

    glm_df = pd.DataFrame(glm_table_rows)
    glm_df.to_csv(out_dir / "glm_binomial_results.csv", index=False)

    # ---------- 4) dataset レベルの要約統計 ----------
    # group ごとの mean +/- sd, n (dataset 数)
    summary_by_group = (
        df.groupby("group")[["In_prop", "Anti_prop", "Noncorr_prop"]]
        .agg(["mean", "std", "count"])
        .rename_axis("group")
    )
    summary_by_group.to_csv(out_dir / "state_proportions_summary_by_group.csv")

    # ---------- 5) 図: 比率の箱ひげ＋ドット図 ----------
    plt.rcParams["figure.dpi"] = 150

    state_cols = ["In_prop", "Anti_prop", "Noncorr_prop"]
    state_labels = ["In-phase", "Anti-phase", "Non-corr"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    # グループごとの色 (B/R/W を想定、必要なら書き換え)
    group_colors = {"B": "tab:blue", "R": "tab:red", "W": "gray"}
    # group_colors にないラベルがあれば適当に追加
    for g in groups:
        if g not in group_colors:
            group_colors[g] = "tab:gray"

    for ax, state_col, state_label in zip(axes, state_cols, state_labels):
        data_for_box = [df[df["group"] == g][state_col].values for g in groups]
        bp = ax.boxplot(
            data_for_box,
            positions=np.arange(len(groups)),
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )

        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(group_colors[g])
            patch.set_alpha(0.4)

        # dataset ごとの点を重ねる
        for i, g in enumerate(groups):
            vals = df[df["group"] == g][state_col].values
            x = np.random.normal(loc=i, scale=0.04, size=len(vals))
            ax.scatter(
                x,
                vals,
                s=30,
                color=group_colors[g],
                edgecolor="black",
                linewidth=0.5,
                alpha=0.9,
            )

        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels(groups)
        ax.set_title(state_label)
        ax.set_ylim(0, 1.0)
        if ax is axes[0]:
            ax.set_ylabel("Proportion")

    fig.tight_layout()
    fig.savefig(out_dir / "state_proportions_boxplot.png", dpi=600)
    fig.savefig(out_dir / "state_proportions_boxplot.pdf")

    print(f"解析完了: 結果は {out_dir} に保存しました。")


if __name__ == "__main__":
    main()
