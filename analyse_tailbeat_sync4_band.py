#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
フォルダ内のすべての 2匹 tailbeat CSV（pose clean_all_fixedid 形式）について、

- track_id 0 & 1 の tailbeat を 30/90 frame 窓で相関 (lag=0)
- 相関係数 > +0.2: In-phase, < -0.2: Anti-phase, それ以外: Non-corr
- 距離 outlier (全データ共通の閾値) を距離で判定し，
  有効ウィンドウ / 外れウィンドウに分ける
- 各 CSV について「有効ウィンドウ」と「外れウィンドウ」それぞれの
  state カウント＆割合
- B / R / W グループごとの合計カウント＆割合（有効・外れ別）
- 各窓の「平均距離 (kp3 間距離の窓平均)」の分布（outlier 除外後のみ使用）
  - 距離 0〜max を 100 bin に分けてヒストグラム
  - グループごと（B / R / W / 全体）のヒストグラム
  - B / R / W の 3 グループを重ねた図
- さらに、各ウィンドウの相関係数を
  B_u, B_o, R_u, R_o, W_u, W_o の6グループに分けて
  ヴァイオリン＋ドットプロット & CSV 出力

前提:
- CSV は YOLO pose *_all_fixedid 形式:
    frame, id, track_id,
    kp0_x, kp0_y, kp0_c, ..., kp5_x, kp5_y, kp5_c
- tailbeat はこのスクリプト内で
    「体軸 kp3→kp0 に対する kp5 の符号付き横偏位」 (band-pass フィルタ後)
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

INPUT_DIR  = r"data_fixed_id"              # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"sync_corr_out_1000_win60_band"   # 出力先

# カラム名
THEME     = "tailbeat"  # 相関を取る変数（このスクリプト内で新たに作る）
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# パラメータ（窓など）
WIN       = 60          # ウィンドウサイズ [frame]
STEP      = 60          # ステップサイズ [frame]（非オーバーラップ）
FPS       = 30.0        # frame/sec

# tailbeat 用バンドパスフィルタ（Hz）
BP_LO_HZ  = 1.0         # 下限周波数
BP_HI_HZ  = 6.0         # 上限周波数

POS_THR   = 0.2         # In-phase 閾値
NEG_THR   = -0.2        # Anti-phase 閾値（= -POS_THR）

# 距離 outlier 閾値モード
#   "percentile": 全ウィンドウの距離分布のパーセンタイルで決定
#   "manual"    : ピクセル値を直接指定
OUTLIER_MODE = "manual"        # "percentile" または "manual"

# OUTLIER_MODE = "percentile" のときのみ使用
DIST_OUTLIER_PERCENTILE = 60.0     # 例: 上位 40% を外れ値扱い

# OUTLIER_MODE = "manual" のときのみ使用
MANUAL_DIST_THRESHOLD_PIXELS = 1000.0    # 例: 1000px 以上を外れ値扱い

# ========== 基本関数 ==========

def bandpass(x, lo_hz, hi_hz, fs, order=3):
    """
    単純なバンドパスフィルタ
    lo_hz: 下限周波数
    hi_hz: 上限周波数
    fs   : サンプリング周波数
    """
    nyq = fs / 2.0
    lo = lo_hz / nyq
    hi = hi_hz / nyq
    if hi >= 1.0:
        hi = 0.999
    if lo <= 0.0:
        lo = 1e-6
    b, a = butter(order, [lo, hi], btype="band")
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
    代表的なパターンから dataset 名 (2-B-0 など) を抜き出す。
    """
    # 旧 tailbeat timeseries 用
    m = re.search(r"yolo_pose_track_(.+?)_(all|clean)_tailbeat_raw_dheading_timeseries", stem)
    if m:
        return m.group(1)

    # clean_all 用
    m = re.search(r"yolo_pose_track_(.+?)_clean_all", stem)
    if m:
        return m.group(1)

    # all / all_fixedid 用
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

    csv_files = sorted(input_dir.glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        print(f"[WARN] CSV が見つかりません: {input_dir}")
        return

    # 1パス目: 各 CSV の corr / states / mean_dists を保存し，
    #          全ウィンドウの距離分布から outlier 閾値を決める
    records = []   # 各 dataset の中間結果
    all_dists = [] # 全データの距離（outlier 閾値計算用）

    for csv_path in csv_files:
        print(f"[INFO] (pass1) processing: {csv_path.name}")

        df = pd.read_csv(csv_path)

        # frame >= 1 のみ使用（frame が文字列ならフィルタ無し）
        if "frame" in df.columns:
            try:
                df = df[df["frame"] >= 1].copy()
            except TypeError:
                df = df.copy()

        if "track_id" not in df.columns:
            print(f"  [SKIP] track_id カラムがありません: {csv_path.name}")
            continue

        # track 0 / 1 で分ける
        df0 = df[df["track_id"] == 0].sort_values("frame").reset_index(drop=True)
        df1 = df[df["track_id"] == 1].sort_values("frame").reset_index(drop=True)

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
            # tailbeat を計算
            df0[THEME] = compute_tailbeat_from_df(df0)
            df1[THEME] = compute_tailbeat_from_df(df1)

            # tailbeat のバンドパスフィルタ
            x_raw = df0[THEME].to_numpy(dtype=float)
            y_raw = df1[THEME].to_numpy(dtype=float)
            x = bandpass(x_raw, lo_hz=BP_LO_HZ, hi_hz=BP_HI_HZ, fs=FPS)
            y = bandpass(y_raw, lo_hz=BP_LO_HZ, hi_hz=BP_HI_HZ, fs=FPS)

            corr, _ = crosscorr_no_lag(x, y, win=WIN, step=STEP)
            if len(corr) == 0:
                print(f"  [SKIP] 有効なウィンドウがありません: {csv_path.name}")
                continue

            states = classify_sync_state(corr, pos=POS_THR, neg=NEG_THR)

            # kp3 の距離
            x0 = df0[KP3_X_COL].to_numpy(dtype=float)
            y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
            x1 = df1[KP3_X_COL].to_numpy(dtype=float)
            y1 = df1[KP3_Y_COL].to_numpy(dtype=float)
            mean_dists, _ = compute_window_mean_distances(x0, y0, x1, y1, win=WIN, step=STEP)

            # 理論上 corr と mean_dists の長さは同じ
            L = min(len(corr), len(mean_dists))
            corr = corr[:L]
            states = states[:L]
            mean_dists = mean_dists[:L]

            stem = csv_path.stem
            dataset_name = extract_dataset_name(stem)
            group = detect_group_from_name(stem)
            if group is None:
                group = "Unknown"

            records.append({
                "dataset": dataset_name,
                "group": group,
                "corr": corr,
                "states": states,
                "mean_dists": mean_dists,
            })

            all_dists.extend(mean_dists.tolist())

    if not records:
        print("[WARN] 有効なデータが 1つもありませんでした。")
        return

    # --- 距離 outlier 閾値を決める ---
    all_dists_arr = np.asarray(all_dists, dtype=float)
    q95, q975, q99 = np.percentile(all_dists_arr, [95, 97.5, 99])

    if OUTLIER_MODE == "percentile":
        thr = np.percentile(all_dists_arr, DIST_OUTLIER_PERCENTILE)
        thr_mode_str = f"percentile ({DIST_OUTLIER_PERCENTILE}%)"
    elif OUTLIER_MODE == "manual":
        thr = float(MANUAL_DIST_THRESHOLD_PIXELS)
        thr_mode_str = f"manual ({thr:.3f} px)"
    else:
        raise ValueError(f"Unknown OUTLIER_MODE: {OUTLIER_MODE}")

    print("\n[INFO] distance stats (ALL windows)")
    print(f"  mean = {all_dists_arr.mean():.3f}, median = {np.median(all_dists_arr):.3f}")
    print(f"  95%   = {q95:.3f}")
    print(f"  97.5% = {q975:.3f}")
    print(f"  99%   = {q99:.3f}")
    print(f"[INFO] outlier threshold mode: {thr_mode_str}")
    print(f"[INFO] outlier threshold value: {thr:.3f} pixels\n")

    # テキストにも保存しておく
    threshold_txt = output_dir / "distance_outlier_threshold.txt"
    with open(threshold_txt, "w", encoding="utf-8") as f:
        f.write(f"OUTLIER_MODE = {OUTLIER_MODE}\n")
        if OUTLIER_MODE == "percentile":
            f.write(f"DIST_OUTLIER_PERCENTILE = {DIST_OUTLIER_PERCENTILE}\n")
        else:
            f.write(f"MANUAL_DIST_THRESHOLD_PIXELS = {MANUAL_DIST_THRESHOLD_PIXELS}\n")
        f.write(f"threshold_pixels = {thr:.6f}\n")
        f.write(f"mean = {all_dists_arr.mean():.6f}\n")
        f.write(f"median = {np.median(all_dists_arr):.6f}\n")
        f.write(f"q95 = {q95:.6f}\nq97_5 = {q975:.6f}\nq99 = {q99:.6f}\n")
    print(f"[INFO] saved threshold info: {threshold_txt}")

    # 2パス目: outlier を除いた corr / state で集計
    #          ＋ 外れウィンドウ側の集計も保持
    corr_dict = {}                         # dataset -> corr(有効ウィンドウのみ)
    dataset_info = {}                      # dataset -> counts
    group_dists = {"B": [], "R": [], "W": [], "ALL": []}  # outlier 除外済み距離

    # 相関係数を B_u, B_o, R_u, R_o, W_u, W_o に集約するための辞書
    corr_groups = {k: [] for k in ["B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]}

    for rec in records:
        dataset_name = rec["dataset"]
        group = rec["group"]
        corr = rec["corr"]
        states = rec["states"]
        mean_dists = rec["mean_dists"]

        # outlier / valid を分ける
        valid_mask   = mean_dists <= thr
        outlier_mask = mean_dists >  thr

        states_valid   = states[valid_mask]
        states_outlier = states[outlier_mask]
        corr_valid     = corr[valid_mask]
        corr_outlier   = corr[outlier_mask]
        dists_valid    = mean_dists[valid_mask]
        dists_outlier  = mean_dists[outlier_mask]

        # 有効ウィンドウの集計
        n_win_valid  = len(states_valid)
        n_in_valid   = int(np.sum(states_valid == "In"))
        n_anti_valid = int(np.sum(states_valid == "Anti"))
        n_non_valid  = int(np.sum(states_valid == "Non-corr"))

        if n_win_valid > 0:
            in_pct_valid   = n_in_valid   / n_win_valid * 100.0
            anti_pct_valid = n_anti_valid / n_win_valid * 100.0
            non_pct_valid  = n_non_valid  / n_win_valid * 100.0
        else:
            in_pct_valid = anti_pct_valid = non_pct_valid = np.nan

        # 外れウィンドウの集計
        n_win_out  = len(states_outlier)
        n_in_out   = int(np.sum(states_outlier == "In"))
        n_anti_out = int(np.sum(states_outlier == "Anti"))
        n_non_out  = int(np.sum(states_outlier == "Non-corr"))

        if n_win_out > 0:
            in_pct_out   = n_in_out   / n_win_out * 100.0
            anti_pct_out = n_anti_out / n_win_out * 100.0
            non_pct_out  = n_non_out  / n_win_out * 100.0
        else:
            in_pct_out = anti_pct_out = non_pct_out = np.nan

        # corr / 距離分布は「有効ウィンドウのみ」を使う
        if n_win_valid > 0:
            corr_dict[dataset_name] = corr_valid
            if group in group_dists:
                group_dists[group].extend(dists_valid.tolist())
            group_dists["ALL"].extend(dists_valid.tolist())
        else:
            print(f"[INFO] dataset {dataset_name}: 有効ウィンドウが 0 （全て outlier）")

        dataset_info[dataset_name] = {
            "group": group,
            # 有効ウィンドウ側
            "n_win": n_win_valid,
            "n_in": n_in_valid,
            "n_anti": n_anti_valid,
            "n_non": n_non_valid,
            "In_pct": in_pct_valid,
            "Anti_pct": anti_pct_valid,
            "Noncorr_pct": non_pct_valid,
            # 外れウィンドウ側
            "out_n_win": n_win_out,
            "out_n_in": n_in_out,
            "out_n_anti": n_anti_out,
            "out_n_non": n_non_out,
            "out_In_pct": in_pct_out,
            "out_Anti_pct": anti_pct_out,
            "out_Noncorr_pct": non_pct_out,
        }

        # ---- B_u, B_o, R_u, R_o, W_u, W_o への相関係数追加 ----
        if group in ["B", "R", "W"]:
            under_key = f"{group}_u"
            over_key  = f"{group}_o"
            corr_groups[under_key].extend(corr_valid.tolist())
            corr_groups[over_key].extend(corr_outlier.tolist())

    if not corr_dict:
        print("[WARN] outlier 除外後、相関データが残りませんでした。")
        # ただし dataset_info や corr_groups には情報が残っているので
        # 以下の CSV/図はそのまま出力を試みる

    # ========== 1) window × dataset の相関係数 wide CSV ==========

    if corr_dict:
        max_len = max(len(v) for v in corr_dict.values())
        df_corr = pd.DataFrame(index=range(max_len))

        for dataset_name, corr in corr_dict.items():
            s = pd.Series(corr, index=range(len(corr)), dtype=float)
            df_corr[dataset_name] = s

        df_corr.index.name = "window_index"
        out_corr_csv = output_dir / "corr_windows_wide_filtered.csv"
        df_corr.to_csv(out_corr_csv, float_format="%.6f")
        print(f"[INFO] saved: {out_corr_csv}")

    # ========== 2) 各データごとの状態カウント & 割合 CSV ==========

    rows = []
    for dataset_name, info in dataset_info.items():
        rows.append({
            "dataset": dataset_name,
            "group": info["group"],
            # 有効ウィンドウ
            "In_count": info["n_in"],
            "Anti_count": info["n_anti"],
            "Noncorr_count": info["n_non"],
            "In_pct": info["In_pct"],
            "Anti_pct": info["Anti_pct"],
            "Noncorr_pct": info["Noncorr_pct"],
            "n_windows": info["n_win"],
            # 外れウィンドウ
            "Out_In_count": info["out_n_in"],
            "Out_Anti_count": info["out_n_anti"],
            "Out_Noncorr_count": info["out_n_non"],
            "Out_In_pct": info["out_In_pct"],
            "Out_Anti_pct": info["out_Anti_pct"],
            "Out_Noncorr_pct": info["out_Noncorr_pct"],
            "Out_n_windows": info["out_n_win"],
        })

    df_state_dataset = pd.DataFrame(rows).set_index("dataset")
    out_state_dataset_csv = output_dir / "state_counts_per_dataset_filtered.csv"
    df_state_dataset.to_csv(out_state_dataset_csv, float_format="%.3f")
    print(f"[INFO] saved: {out_state_dataset_csv}")

    # ========== 3) グループごとの合計カウント & 割合 CSV ==========

    group_rows = []
    for group in ["B", "R", "W"]:
        mask = df_state_dataset["group"] == group
        if not mask.any():
            continue

        sub = df_state_dataset[mask]

        # 有効ウィンドウ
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

        # 外れウィンドウ
        out_n_in   = int(sub["Out_In_count"].sum())
        out_n_anti = int(sub["Out_Anti_count"].sum())
        out_n_non  = int(sub["Out_Noncorr_count"].sum())
        out_n_win  = int(sub["Out_n_windows"].sum())

        if out_n_win > 0:
            out_in_pct   = out_n_in   / out_n_win * 100.0
            out_anti_pct = out_n_anti / out_n_win * 100.0
            out_non_pct  = out_n_non  / out_n_win * 100.0
        else:
            out_in_pct = out_anti_pct = out_non_pct = np.nan

        group_rows.append({
            "group": group,
            # 有効
            "In_count": n_in,
            "Anti_count": n_anti,
            "Noncorr_count": n_non,
            "In_pct": in_pct,
            "Anti_pct": anti_pct,
            "Noncorr_pct": non_pct,
            "n_windows": n_win,
            # 外れ
            "Out_In_count": out_n_in,
            "Out_Anti_count": out_n_anti,
            "Out_Noncorr_count": out_n_non,
            "Out_In_pct": out_in_pct,
            "Out_Anti_pct": out_anti_pct,
            "Out_Noncorr_pct": out_non_pct,
            "Out_n_windows": out_n_win,
        })

    df_state_group = pd.DataFrame(group_rows).set_index("group")
    out_state_group_csv = output_dir / "state_counts_per_group_filtered.csv"
    df_state_group.to_csv(out_state_group_csv, float_format="%.3f")
    print(f"[INFO] saved: {out_state_group_csv}")

    # ========== 4) 平均距離の分布（ヒストグラム；outlier 除外済み） ==========

    if not group_dists["ALL"]:
        print("[WARN] 距離データが空です。ヒストグラムは作成しません。")
    else:
        global_max = max(np.max(v) for v in group_dists.values() if len(v) > 0)
        bins = np.linspace(0, global_max, 101)  # 100 bin
        bin_centers = (bins[:-1] + bins[1:]) / 2.0

        def plot_hist_for_group(group_name, dists, filename):
            dists = np.asarray(dists, dtype=float)
            if len(dists) == 0:
                print(f"[WARN] group {group_name}: 距離データなし。図は作りません。")
                return
            hist, _ = np.histogram(dists, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist, dtype=float)

            plt.figure(figsize=(8, 5))
            plt.bar(bin_centers, ratios, width=(bins[1] - bins[0]), align="center")
            plt.xlabel("Mean distance of kp3 (pixels)")
            plt.ylabel("Fraction of windows")
            plt.title(
                f"Distance distribution (group = {group_name})\n"
                f"(outlier removed, thr={thr:.1f}px, mode={OUTLIER_MODE})"
            )
            plt.tight_layout()
            out_path = output_dir / filename
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        # グループごと（B/R/W/ALL）
        for g in ["B", "R", "W", "ALL"]:
            if len(group_dists[g]) == 0:
                continue
            plot_hist_for_group(g, group_dists[g], f"dist_hist_{g}_filtered.png")

        # 3グループ (B/R/W) をオーバーレイ
        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}

        for g in ["B", "R", "W"]:
            if len(group_dists[g]) == 0:
                continue
            dists = np.asarray(group_dists[g], dtype=float)
            hist, _ = np.histogram(dists, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist, dtype=float)
            plt.plot(bin_centers, ratios, label=g, linewidth=2, color=colors.get(g, None))

        plt.xlabel("Mean distance of kp3 (pixels)")
        plt.ylabel("Fraction of windows")
        plt.title(
            "Distance distribution by group (B/R/W)\n"
            f"(outlier removed, thr={thr:.1f}px, mode={OUTLIER_MODE})"
        )
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "dist_hist_groups_overlay_filtered.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")

    # ========== 5) 相関係数のヴァイオリン＋ドット図 & CSV (B_u/B_o/R_u/R_o/W_u/W_o) ==========

    labels_all = ["B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    # 実際にデータがあるグループのみ描画
    plot_labels = [lbl for lbl in labels_all if len(corr_groups[lbl]) > 0]

    if plot_labels:
        data = [np.asarray(corr_groups[lbl], dtype=float) for lbl in plot_labels]
        positions = np.arange(1, len(plot_labels) + 1)

        plt.figure(figsize=(8, 5))
        parts = plt.violinplot(
            data,
            positions=positions,
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )

        # ドット（散布図）を上に重ねる（軽くジッタを入れる）
        rng = np.random.default_rng(0)
        for pos, vals in zip(positions, data):
            if len(vals) == 0:
                continue
            x = np.full_like(vals, pos, dtype=float)
            x = x + (rng.random(len(vals)) - 0.5) * 0.1  # ±0.05 くらいジッタ
            plt.scatter(x, vals, s=6, alpha=0.6)

        plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plt.xticks(positions, plot_labels)
        plt.ylabel("Correlation coefficient")
        plt.title(
            "Tailbeat correlation by distance group\n"
            "(u: under threshold, o: over threshold)"
        )
        plt.tight_layout()
        out_violin = output_dir / "corr_violin_under_over_groups.png"
        plt.savefig(out_violin, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_violin}")

        # wide 形式 CSV: 各グループ1列、行はウィンドウ
        max_len = max(len(corr_groups[lbl]) for lbl in labels_all)
        df_corr_groups = pd.DataFrame(index=range(max_len))
        for lbl in labels_all:
            vals = np.asarray(corr_groups[lbl], dtype=float)
            s = pd.Series(vals, index=range(len(vals)))
            df_corr_groups[lbl] = s

        out_corr_groups_csv = output_dir / "corr_values_by_group_under_over.csv"
        df_corr_groups.to_csv(out_corr_groups_csv, float_format="%.6f", index_label="index")
        print(f"[INFO] saved: {out_corr_groups_csv}")
    else:
        print("[WARN] violin plot 用の相関データがありません。")


if __name__ == "__main__":
    main()
