#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
window_stats_all.csv から

  - r > POS_THR のウィンドウ（正の相関セット）
  - r < NEG_THR のウィンドウ（負の相関セット）

をそれぞれ取り出し、相関係数 corr_r をフィッシャー変換した z を用いて
group（B/R/W）間の 1要因分散分析 + Tukey HSD の post-hoc を行う。

出力：
  anova_results/
    - summary_pos.csv / summary_neg.csv   : 各groupの n, mean(r), mean(z)
    - anova_pos.csv / anova_neg.csv       : ANOVA 表
    - tukey_pos.csv / tukey_neg.csv       : Tukey HSD の結果
"""

import numpy as np
import pandas as pd
from pathlib import Path

import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ========= ユーザ設定 =========

INPUT_CSV = r"C:\Users\tontk\Documents\analysis_sync\output_dist_angle_filter\window_stats_all.csv"  # 解析したいCSV
OUTPUT_DIR = r"anova_results"        # 出力フォルダ

POS_THR = 0.25   # r > POS_THR を「正の相関セット」とみなす
NEG_THR = -0.25  # r < NEG_THR を「負の相関セット」とみなす

# selected 列がある場合に 1 の行だけを使うかどうか
USE_SELECTED_ONLY = True


# ========= 関数定義 =========

def fisher_z(r):
    """
    相関係数 r をフィッシャー z 変換する。
    r は -1 < r < 1 である必要があるので、端でわずかにクリップする。
    """
    r = np.asarray(r, dtype=float)
    eps = 1e-12
    r = np.clip(r, -1 + eps, 1 - eps)
    return 0.5 * np.log((1.0 + r) / (1.0 - r))


def run_anova_and_posthoc(df, label, out_dir):
    """
    df: 'group' と 'z' 列を含む DataFrame
    label: 'pos' / 'neg' など、ファイル名用ラベル
    out_dir: Path
    """
    # group が2つ未満だと ANOVA できない
    if df["group"].nunique() < 2:
        print(f"[WARN] {label}: group 数が 2 未満のため ANOVA をスキップします。")
        return

    # ---------- サマリ統計 ----------
    summary = (
        df.groupby("group")
          .agg(
              n=("z", "size"),
              mean_r=("corr_r", "mean"),
              mean_z=("z", "mean"),
              sd_z=("z", "std"),
          )
          .reset_index()
    )
    summary_path = out_dir / f"summary_{label}.csv"
    summary.to_csv(summary_path, index=False, float_format="%.6f")
    print(f"[INFO] saved: {summary_path}")

    # ---------- 1要因分散分析 ----------
    model = ols("z ~ C(group)", data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    anova_path = out_dir / f"anova_{label}.csv"
    anova_table.to_csv(anova_path)
    print(f"[INFO] saved: {anova_path}")

    # ---------- Tukey HSD ----------
    tukey = pairwise_tukeyhsd(endog=df["z"], groups=df["group"], alpha=0.05)
    # tukey.summary() は表形式テキストなので DataFrame に変換
    tukey_data = tukey.summary().data
    tukey_df = pd.DataFrame(tukey_data[1:], columns=tukey_data[0])
    tukey_path = out_dir / f"tukey_{label}.csv"
    tukey_df.to_csv(tukey_path, index=False)
    print(f"[INFO] saved: {tukey_path}")


def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    # 必須列チェック
    required_cols = {"group", "corr_r"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"必要な列がありません: {missing}")

    # selected==1 のみ使うオプション
    if USE_SELECTED_ONLY and "selected" in df.columns:
        df = df[df["selected"] == 1].copy()
        print(f"[INFO] selected==1 の行のみ使用: n = {len(df)}")
    else:
        print(f"[INFO] 全行を使用: n = {len(df)}")

    # NaN や r の絶対値がほぼ1のものを除外
    df = df[np.isfinite(df["corr_r"])]
    df = df[np.abs(df["corr_r"]) < 0.999]

    # フィッシャー変換 z を列として追加
    df["z"] = fisher_z(df["corr_r"])

    # ---------- 正の相関セット: r > POS_THR ----------
    df_pos = df[df["corr_r"] > POS_THR].copy()
    print(f"[INFO] r > {POS_THR} のウィンドウ数: {len(df_pos)}")
    if len(df_pos) > 0:
        run_anova_and_posthoc(df_pos, label="pos", out_dir=out_dir)
    else:
        print("[WARN] 正の相関セットが空です。")

    # ---------- 負の相関セット: r < NEG_THR ----------
    df_neg = df[df["corr_r"] < NEG_THR].copy()
    print(f"[INFO] r < {NEG_THR} のウィンドウ数: {len(df_neg)}")
    if len(df_neg) > 0:
        run_anova_and_posthoc(df_neg, label="neg", out_dir=out_dir)
    else:
        print("[WARN] 負の相関セットが空です。")


if __name__ == "__main__":
    main()
