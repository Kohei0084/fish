#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
yolo_pose_track_*_all.csv が入ったフォルダを一括処理して，

各 CSV ごとに:

  1. frame を数値に直して時系列順にソート
  2. 前後フレーム間で「全キーポイントの移動距離」が最小になるように
     Hungarian 法で対応づけし、track_id をデータ全体で 0,1 の 2 個体に固定
  3. 元の列はそのままに、track_id 列だけを追加した CSV を出力

入力:
  IN_DIR  : yolo_pose_track_*_all.csv が入っているフォルダ
出力:
  OUT_DIR : 各 CSV と同名＋「_fixedid.csv」をここに保存
            （カラム構成は入力 CSV + track_id 列）
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import re
import math

# ========= 設定 =========

# 入力 CSV フォルダ
IN_DIR = Path(r"data")  # ここを自分のフォルダに変更

# 出力用フォルダ
OUT_DIR = Path(r"data_fixed_id")  # 好きな名前でOK

# ========================


def parse_frame_val(s) -> Optional[int]:
    """'frame_005354' や '123' などから数値フレームを取り出す."""
    if isinstance(s, (int, np.integer)):
        return int(s)
    if isinstance(s, float) and not math.isnan(s):
        return int(s)
    if isinstance(s, str):
        nums = re.findall(r"\d+", s)
        if nums:
            return int(nums[-1])
    return None


def assign_tracks_two_fish(df: pd.DataFrame, frame_col: str = "frame_num") -> pd.DataFrame:
    """
    データ全体を通して track_id を 0,1 の 2 個体に固定する。

    手順:
      - frame_num で時系列ソート
      - 最初のフレーム: kp0_x で左→右に並べて id=0,1 を割り当て
      - 以降のフレーム:
           前フレームの検出群 vs 現フレームの検出群について、
           全キーポイント(kp0〜kp5 の x,y)の二乗誤差和をコストとして Hungarian 法
           で対応づけし、対応したものは前フレームの track_id を引き継ぐ
           対応が付かなかった検出には「まだ使われていない track_id」
           （0 か 1）を割り当てる

    もともとの id 列は触らず、新しい列 track_id に 0/1 を入れる。
    """
    df = df.sort_values(frame_col).reset_index(drop=True)

    # キーポイント座標の列名（kp0_x, kp0_y, ..., kp5_x, kp5_y）
    cols_xy: List[str] = []
    for k in range(6):
        cols_xy.extend([f"kp{k}_x", f"kp{k}_y"])

    for col in cols_xy:
        if col not in df.columns:
            raise ValueError(f"必要な列 {col} がありません。")

    frames = df[frame_col].unique()
    n_rows = len(df)
    track_ids = np.full(n_rows, -1, dtype=int)

    prev_rows = None          # 前フレームでの行 index 配列
    prev_track_for_row = None # 上と同じ順番での track_id

    for fr in frames:
        curr_rows = df.index[df[frame_col] == fr].to_numpy()

        if prev_rows is None:
            # 最初のフレーム：kp0_x で並べて 0,1 を付ける
            sub = df.loc[curr_rows].sort_values("kp0_x")
            ids_sorted = sub.index.to_numpy()

            if len(ids_sorted) >= 1:
                track_ids[ids_sorted[0]] = 0
            if len(ids_sorted) >= 2:
                track_ids[ids_sorted[1]] = 1
            # 3 個体以上いたら、とりあえず 0/1 を交互に割り振る fallback
            if len(ids_sorted) > 2:
                for i in range(2, len(ids_sorted)):
                    track_ids[ids_sorted[i]] = i % 2

            prev_rows = ids_sorted
            prev_track_for_row = track_ids[prev_rows].copy()
            continue

        # 前フレーム vs 現フレームの距離行列（全 kp の二乗距離和）
        P = df.loc[prev_rows, cols_xy].to_numpy()
        C = df.loc[curr_rows, cols_xy].to_numpy()
        m, n_curr = P.shape[0], C.shape[0]

        if m == 0 or n_curr == 0:
            prev_rows = curr_rows
            prev_track_for_row = np.array([], dtype=int)
            continue

        cost = np.zeros((m, n_curr), dtype=float)
        for i in range(m):
            for j in range(n_curr):
                diff = P[i] - C[j]
                # NaN があればコストを大きくして「避ける」
                if np.any(~np.isfinite(diff)):
                    cost[i, j] = 1e12
                else:
                    cost[i, j] = np.sum(diff * diff)

        # Hungarian 法で最小コスト対応
        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_curr = set()

        # 既存トラックとの対応分
        for pi, cj in zip(row_ind, col_ind):
            tid = prev_track_for_row[pi]
            if tid == -1:
                continue
            track_ids[curr_rows[cj]] = tid
            assigned_curr.add(cj)

        # 対応が付かなかった検出に，まだ使われていない track_id を割り当て
        used_tids = set()
        if assigned_curr:
            used_tids = set(track_ids[curr_rows[list(assigned_curr)]])

        all_tids = {0, 1}
        missing_tids = list(all_tids - used_tids)  # まだ誰も使ってない track_id

        remaining_js = [j for j in range(n_curr) if j not in assigned_curr]

        if remaining_js:
            # 安定性のため kp0_x 順に並べて割り当て
            remaining_rows = curr_rows[remaining_js]
            order = np.argsort(df.loc[remaining_rows, "kp0_x"].to_numpy())
            remaining_js = [remaining_js[idx] for idx in order]

        for j in remaining_js:
            row_idx = curr_rows[j]
            if missing_tids:
                tid = missing_tids.pop(0)
            else:
                # 理論上ここに来るのは「検出が 3 個以上」のとき
                # とりあえず 0/1 を交互に割り振る fallback
                tid = int(row_idx % 2)
            track_ids[row_idx] = tid

        prev_rows = curr_rows
        prev_track_for_row = track_ids[prev_rows].copy()

    df = df.copy()
    df["track_id"] = track_ids
    return df


def process_one_csv(input_csv: Path, out_dir: Path):
    """
    1つの yolo_pose_track_*_all.csv を処理して，
    元の列に track_id 列を追加した CSV を出力するだけ。
    """
    print(f"\n===== processing: {input_csv} =====")
    df = pd.read_csv(input_csv)
    print(f"[INFO] read (N={len(df)})")

    if "frame" not in df.columns:
        raise ValueError(f"'frame' 列がありません: {input_csv}")

    # --- frame を数値にパースして時系列順に --- 
    df["frame_num"] = df["frame"].apply(parse_frame_val)
    if df["frame_num"].isna().any():
        raise ValueError("Some frame values could not be parsed to integers.")
    print(
        f"[INFO] frames (parsed): {df['frame_num'].min()}..{df['frame_num'].max()} "
        f"(unique={df['frame_num'].nunique()})"
    )

    # --- ID を動きで 2 個体 (0,1) に固定 --- 
    df_tr = assign_tracks_two_fish(df, frame_col="frame_num")
    print("[INFO] track_id assigned (two-fish, 0/1)")

    # 出力用に frame_num は消す（元の形式 + track_id）
    df_tr = df_tr.drop(columns=["frame_num"])

    # 出力 CSV（元ファイル名 + "_fixedid.csv"）
    stem = input_csv.stem
    out_csv = out_dir / f"{stem}_fixedid.csv"
    df_tr.to_csv(out_csv, index=False)
    print(f"[INFO] saved CSV: {out_csv}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 対象 CSV を列挙（yolo_pose_track_*_all.csv のみ）
    csv_files = sorted(IN_DIR.glob("yolo_pose_track_*_all.csv"))

    if not csv_files:
        print(f"[WARN] no CSV files found in {IN_DIR}")
        return

    print(f"[INFO] found {len(csv_files)} files in {IN_DIR}")

    for csv_path in csv_files:
        process_one_csv(csv_path, OUT_DIR)

    print("\n✔ all done.")


if __name__ == "__main__":
    main()
