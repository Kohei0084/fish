#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
フォルダ内のすべての 2匹 tailbeat CSV（pose clean_all_fixedid 形式）について、

- track_id 0 & 1 の tailbeat を 50 frame 窓で相関 (lag=0)
- 相関係数 > +0.2: In-phase, < -0.2: Anti-phase, それ以外: Non-corr
- 各 CSV について状態ごとのカウント＆割合
- B / R / W グループごとの合計カウント＆割合
- 各窓の「平均距離 (kp3 間距離の窓平均)」の分布（距離 0〜max を 100 bin）
  - グループごと（B / R / W / 全体）のヒストグラム
  - B / R / W の 3 グループを重ねた図

前提:
- CSV は YOLO pose *_all_fixedid 形式:
    frame, id, track_id,
    kp0_x, kp0_y, kp0_c, ..., kp5_x, kp5_y, kp5_c
- tailbeat はこのスクリプト内で
    「体軸 kp3→kp0 に対する kp5 の符号付き横偏位」
  として計算する。
- track_id は 0,1 に統一済み（fix_ids スクリプトの出力）
- ファイル名には B-, R-, W- のいずれかが含まれており、それがグループ(B/R/W)を表す。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ========== ユーザ設定 ==========
INPUT_DIR  = r"data_fixed_id"          # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"sync_corr_out"          # 出力先

# カラム名
THEME     = "tailbeat"  # 相関を取る変数（このスクリプト内で新たに作る）
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# パラメータ
WIN       = 50          # ウィンドウサイズ [frame]
STEP      = 50          # ステップサイズ [frame]（非オーバーラップ）
FPS       = 30.0        # frame/sec
CUTOFF_HZ = 6.0         # tailbeat のローパスカットオフ
POS_THR   = 0.2         # In-phase 閾値
NEG_THR   = -0.2        # Anti-phase 閾値（= -POS_THR）

# ========== 基本関数 ==========

def lowpass(x, cutoff, fs, order=3):
    """単純なローパスフィルタ"""
    b, a = butter(order, cutoff / (fs / 2.0), btype="low")
    return filtfilt(b, a, x)


def crosscorr_no_lag(x, y, win=50, step=50):
    """
    x, y: 1次元時系列
    win: ウィンドウサイズ
    step: ステップサイズ
    -> corr: 各ウィンドウの相関係数配列
       starts: 各ウィンドウの開始インデックス（0 始まり）
    """
    N = len(x)
    if N < win:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step)
    corr = np.zeros(len(starts), dtype=float)

    for i, s in enumerate(starts):
        xs = x[s : s + win]
        ys = y[s : s + win]

        # 分散ゼロなどで np.corrcoef が NaN になるのを防ぐ
        if np.std(xs) == 0 or np.std(ys) == 0:
            c = 0.0
        else:
            c = np.corrcoef(xs, ys)[0, 1]
            if np.isnan(c):
                c = 0.0
        corr[i] = c

    return corr, starts


def classify_sync_state(corr, pos=0.2, neg=-0.2):
    """
    相関配列を In / Anti / Non-corr に分類
    """
    states = []
    for c in corr:
        if c > pos:
            states.append("In")
        elif c < neg:
            states.append("Anti")
        else:
            states.append("Non-corr")
    return np.array(states)


def detect_group_from_name(name):
    """
    ファイル名 or データ名から B / R / W グループを判定
    """
    if "B-" in name:
        return "B"
    if "R-" in name:
        return "R"
    if "W-" in name:
        return "W"
    return None


def extract_dataset_name(stem):
    """
    代表的なパターン:
      yolo_pose_track_2-B-1_all_tailbeat_raw_dheading_timeseries
      yolo_pose_track_2-B-0_clean_all
      yolo_pose_track_2-B-0_all_fixedid
    を想定して dataset 名 (2-B-0 など) を抜き出す。

    パターンに当てはまらない場合は stem をそのまま返す。
    """
    # 旧 tailbeat timeseries 用
    m = re.search(r"yolo_pose_track_(.+?)_(all|clean)_tailbeat_raw_dheading_timeseries", stem)
    if m:
        return m.group(1)

    # clean_all 用
    m = re.search(r"yolo_pose_track_(.+?)_clean_all", stem)
    if m:
        return m.group(1)

    # all / all_fixedid 用（non-greedy なので _all_fixedid にも対応）
    m = re.search(r"yolo_pose_track_(.+?)_all", stem)
    if m:
        return m.group(1)

    return stem


def compute_tailbeat_from_df(df):
    """
    単一個体の DataFrame から tailbeat 時系列を計算する。
    tailbeat = 体軸 kp3→kp0 に対する kp5 の符号付き横偏位（垂線距離）
    """
    x0 = df[KP0_X_COL].to_numpy(dtype=float)
    y0 = df[KP0_Y_COL].to_numpy(dtype=float)
    x3 = df[KP3_X_COL].to_numpy(dtype=float)
    y3 = df[KP3_Y_COL].to_numpy(dtype=float)
    x5 = df[KP5_X_COL].to_numpy(dtype=float)
    y5 = df[KP5_Y_COL].to_numpy(dtype=float)

    # 体軸ベクトル: kp3 -> kp0
    bx = x0 - x3
    by = y0 - y3
    # 尾ベクトル: kp3 -> kp5
    tx = x5 - x3
    ty = y5 - y3

    # 2D クロス積の z 成分 (符号付き)
    cross = bx * ty - by * tx
    norm_b = np.sqrt(bx**2 + by**2)

    tailbeat = np.zeros_like(cross)
    mask = norm_b > 1e-6
    tailbeat[mask] = cross[mask] / norm_b[mask]
    # norm_b が 0 のときは 0 としておく
    return tailbeat


def compute_window_mean_distances(x0, y0, x1, y1, win=50, step=50):
    """
    kp3 座標 (track 0,1) から各ウィンドウの「平均距離」を計算
    """
    N = len(x0)
    if N < win:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step)
    mean_dists = np.zeros(len(starts), dtype=float)

    for i, s in enumerate(starts):
        dx = x0[s : s + win] - x1[s : s + win]
        dy = y0[s : s + win] - y1[s : s + win]
        d = np.sqrt(dx**2 + dy**2)
        mean_dists[i] = d.mean()

    return mean_dists, starts


# ========== メイン処理 ==========

def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # fixed_id 版のみ対象にするならこちら
    csv_files = sorted(input_dir.glob("yolo_pose_track_*_all_fixedid.csv"))
    # もし data_fixed_id に他の CSV が無いなら、単に "*.csv" でも OK
    if not csv_files:
        csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        print(f"[WARN] CSV が見つかりません: {input_dir}")
        return

    # 収集用
    corr_dict = {}  # dataset_name -> corr array
    dataset_info = {}  # dataset_name -> dict(group, n_win, counts)
    group_dists = {"B": [], "R": [], "W": [], "ALL": []}

    for csv_path in csv_files:
        print(f"[INFO] processing: {csv_path.name}")

        df = pd.read_csv(csv_path)

        # frame >= 1 のみ使用（frame が数値の前提。文字列ならこの行は消してOK）
        if "frame" in df.columns:
            try:
                df = df[df["frame"] >= 1].copy()
            except TypeError:
                # frame が文字列 (例: "frame_0001") の場合はフィルタ無しで使う
                df = df.copy()

        # ここからは必ず track_id を使用する
        if "track_id" not in df.columns:
            print(f"  [SKIP] track_id カラムがありません: {csv_path.name}")
            continue
        track_col = "track_id"

        # track 0 / 1 で分ける
        df0 = df[df[track_col] == 0].sort_values("frame").reset_index(drop=True)
        df1 = df[df[track_col] == 1].sort_values("frame").reset_index(drop=True)

        if len(df0) == 0 or len(df1) == 0:
            print(f"  [SKIP] track_id 0 or 1 がありません: {csv_path.name}")
            continue

        # 長さを揃える
        N = min(len(df0), len(df1))
        df0 = df0.iloc[:N].reset_index(drop=True)
        df1 = df1.iloc[:N].reset_index(drop=True)

        # 必要カラムチェック
        required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        for col in required_cols:
            if col not in df0.columns or col not in df1.columns:
                print(f"  [SKIP] 必要カラム {col} が不足: {csv_path.name}")
                break
        else:
            # tailbeat を計算して列として追加
            df0[THEME] = compute_tailbeat_from_df(df0)
            df1[THEME] = compute_tailbeat_from_df(df1)

            # tailbeat の取得 & ローパス
            x = df0[THEME].to_numpy(dtype=float)
            y = df1[THEME].to_numpy(dtype=float)

            x = lowpass(x, cutoff=CUTOFF_HZ, fs=FPS)
            y = lowpass(y, cutoff=CUTOFF_HZ, fs=FPS)

            # 相関（50frame 窓）
            corr, starts = crosscorr_no_lag(x, y, win=WIN, step=STEP)
            if len(corr) == 0:
                print(f"  [SKIP] 有効なウィンドウがありません: {csv_path.name}")
                continue

            # 状態分類
            states = classify_sync_state(corr, pos=POS_THR, neg=NEG_THR)
            assert len(states) == len(corr)

            n_in   = int(np.sum(states == "In"))
            n_anti = int(np.sum(states == "Anti"))
            n_non  = int(np.sum(states == "Non-corr"))
            n_win  = len(states)

            # 距離の平均（kp3）
            x0 = df0[KP3_X_COL].to_numpy(dtype=float)
            y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
            x1 = df1[KP3_X_COL].to_numpy(dtype=float)
            y1 = df1[KP3_Y_COL].to_numpy(dtype=float)

            mean_dists, starts_dist = compute_window_mean_distances(
                x0, y0, x1, y1, win=WIN, step=STEP
            )
            if len(mean_dists) != n_win:
                # 念のためそろえる（理論上同じ長さになるはず）
                L = min(len(mean_dists), n_win)
                corr       = corr[:L]
                states     = states[:L]
                mean_dists = mean_dists[:L]
                n_in   = int(np.sum(states == "In"))
                n_anti = int(np.sum(states == "Anti"))
                n_non  = int(np.sum(states == "Non-corr"))
                n_win  = L

            # データ名 & グループ判定
            stem = csv_path.stem
            dataset_name = extract_dataset_name(stem)
            group = detect_group_from_name(stem)
            if group is None:
                print(f"  [WARN] グループ (B/R/W) 判定不可: {csv_path.name}")
                group = "Unknown"

            # 相関を保存（wide CSV 用）
            corr_dict[dataset_name] = corr

            # データごとの状態集計
            dataset_info[dataset_name] = {
                "group": group,
                "n_win": n_win,
                "n_in": n_in,
                "n_anti": n_anti,
                "n_non": n_non,
            }

            # グループごとの距離リストに追加
            if group in group_dists:
                group_dists[group].extend(mean_dists.tolist())
            # Unknown は ALL のみ加える
            group_dists["ALL"].extend(mean_dists.tolist())

    # ここまでで全ファイル処理完了
    if not corr_dict:
        print("[WARN] 相関データが 1 つも得られませんでした。")
        return

    # ========== 1) window × dataset の相関係数 wide CSV ==========

    max_len = max(len(v) for v in corr_dict.values())
    df_corr = pd.DataFrame(index=range(max_len))

    for dataset_name, corr in corr_dict.items():
        # 足りない部分は NaN 埋め
        s = pd.Series(corr, index=range(len(corr)), dtype=float)
        df_corr[dataset_name] = s

    df_corr.index.name = "window_index"
    out_corr_csv = output_dir / "corr_windows_wide.csv"
    df_corr.to_csv(out_corr_csv, float_format="%.6f")
    print(f"[INFO] saved: {out_corr_csv}")

    # ========== 2) 各データごとの状態カウント & 割合 CSV ==========

    rows = []
    for dataset_name, info in dataset_info.items():
        n_win  = info["n_win"]
        n_in   = info["n_in"]
        n_anti = info["n_anti"]
        n_non  = info["n_non"]

        if n_win > 0:
            in_pct   = n_in   / n_win * 100.0
            anti_pct = n_anti / n_win * 100.0
            non_pct  = n_non  / n_win * 100.0
        else:
            in_pct = anti_pct = non_pct = np.nan

        rows.append({
            "dataset": dataset_name,
            "group": info["group"],
            "In_count": n_in,
            "Anti_count": n_anti,
            "Noncorr_count": n_non,
            "In_pct": in_pct,
            "Anti_pct": anti_pct,
            "Noncorr_pct": non_pct,
            "n_windows": n_win,
        })

    df_state_dataset = pd.DataFrame(rows).set_index("dataset")
    out_state_dataset_csv = output_dir / "state_counts_per_dataset.csv"
    df_state_dataset.to_csv(out_state_dataset_csv, float_format="%.3f")
    print(f"[INFO] saved: {out_state_dataset_csv}")

    # ========== 3) グループごとの合計カウント & 割合 CSV ==========

    group_rows = []
    for group in ["B", "R", "W"]:
        # このグループに属する dataset を集める
        mask = df_state_dataset["group"] == group
        if not mask.any():
            continue

        sub = df_state_dataset[mask]
        n_in   = int(sub["In_count"].sum())
        n_anti = int(sub["Anti_count"].sum())
        n_non  = int(sub["Noncorr_count"].sum())
        n_win  = int(sub["n_windows"].sum())

        if n_win > 0:
            in_pct   = n_in   / n_win * 100.0
            anti_pct = n_anti / n_win * 100.0
            non_pct  = n_non  / n_win * 100.0
        else:
            in_pct = anti_pct = non_pct = np.nan

        group_rows.append({
            "group": group,
            "In_count": n_in,
            "Anti_count": n_anti,
            "Noncorr_count": n_non,
            "In_pct": in_pct,
            "Anti_pct": anti_pct,
            "Noncorr_pct": non_pct,
            "n_windows": n_win,
        })

    df_state_group = pd.DataFrame(group_rows).set_index("group")
    out_state_group_csv = output_dir / "state_counts_per_group.csv"
    df_state_group.to_csv(out_state_group_csv, float_format="%.3f")
    print(f"[INFO] saved: {out_state_group_csv}")

    # ========== 4) 平均距離の分布（ヒストグラム） ==========

    # ALL が空だと困るのでチェック
    if not group_dists["ALL"]:
        print("[WARN] 距離データが空です。ヒストグラムは作成しません。")
        return

    # 0〜最大値を 100 bin に分割（全ウィンドウ共通の bin）
    global_max = max(
        np.max(v) for v in group_dists.values() if len(v) > 0
    )
    bins = np.linspace(0, global_max, 101)  # 100 bin
    bin_centers = (bins[:-1] + bins[1:]) / 2.0

    def plot_hist_for_group(group_name, dists, filename):
        dists = np.asarray(dists, dtype=float)
        if len(dists) == 0:
            print(f"[WARN] group {group_name}: 距離データなし。図は作りません。")
            return
        hist, _ = np.histogram(dists, bins=bins)
        if hist.sum() == 0:
            ratios = np.zeros_like(hist, dtype=float)
        else:
            ratios = hist / hist.sum()  # 正規化（割合）

        plt.figure(figsize=(8, 5))
        plt.bar(bin_centers, ratios, width=(bins[1] - bins[0]), align="center")
        plt.xlabel("Mean distance of kp3 (pixels)")
        plt.ylabel("Fraction of windows")
        plt.title(f"Distance distribution (group = {group_name})")
        plt.tight_layout()
        out_path = output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")
        return bin_centers, ratios

    # グループごと（B/R/W/ALL）
    for g in ["B", "R", "W", "ALL"]:
        if len(group_dists[g]) == 0:
            continue
        plot_hist_for_group(g, group_dists[g], f"dist_hist_{g}.png")

    # 3グループ (B/R/W) をオーバーレイ
    plt.figure(figsize=(8, 5))
    colors = {"B": "blue", "R": "red", "W": "gray"}

    for g in ["B", "R", "W"]:
        if len(group_dists[g]) == 0:
            continue
        dists = np.asarray(group_dists[g], dtype=float)
        hist, _ = np.histogram(dists, bins=bins)
        if hist.sum() == 0:
            ratios = np.zeros_like(hist, dtype=float)
        else:
            ratios = hist / hist.sum()
        plt.plot(bin_centers, ratios, label=g, linewidth=2, color=colors.get(g, None))

    plt.xlabel("Mean distance of kp3 (pixels)")
    plt.ylabel("Fraction of windows")
    plt.title("Distance distribution by group (B/R/W)")
    plt.legend()
    plt.tight_layout()
    out_overlay = output_dir / "dist_hist_groups_overlay.png"
    plt.savefig(out_overlay, dpi=300)
    plt.close()
    print(f"[INFO] saved: {out_overlay}")


if __name__ == "__main__":
    main()
