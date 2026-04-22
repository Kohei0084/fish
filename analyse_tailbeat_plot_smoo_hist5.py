#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
フォルダ内のすべての 2匹 tailbeat CSV（pose clean_all_fixedid 形式）について、

- track_id 0 & 1 の tailbeat を WIN frame 窓で相関 (lag=0)
- 相関係数 > +0.2: In-phase, < -0.2: Anti-phase, それ以外: Non-corr
- 距離 outlier 閾値は「ウィンドウ除外には使用しない」(全ウィンドウを対象)
  ※閾値 thr は B_u/B_o のラベル分けや CSV 集計の under/over にのみ使用
- 各 CSV についての state カウント＆割合（距離閾値以下 = under のみ）
- B / R / W グループごとの合計カウント＆割合（under / over 両方）
- 各窓の「平均距離 (kp3 間距離の窓平均)」の分布
  - 距離 0〜max を 100 bin に分けてヒストグラム
  - グループごと（B / R / W / 全体）のヒストグラム
  - B / R / W の 3 グループを重ねた図
- 各ウィンドウの相関係数を B_u, B_o, R_u, R_o, W_u, W_o の6グループに分けて
  ヴァイオリン＋ドットプロット & CSV 出力
- 各グループごとに「相関係数が高い / 普通 / マイナス」の代表ウィンドウを
  1つずつ選び，そのウィンドウ内の 2個体 tailbeat（バンドパス前＆後）を
  上下2段の図として PNG 出力する。
  （図のタイトルに window の開始・終了フレーム番号を表示）

- さらに，各ウィンドウについて
    「window 平均の heading 差 [deg]」 vs 「tailbeat 相関係数 r」
  を B_u, B_o, R_u, R_o, W_u, W_o ごとに散布図として出力。

- 新規：
  - 10frameのトラベル距離から2個体平均速度を算出し、window平均した指標の
    分布（B/R/W/ALL＋オーバーレイ）を出力。
  - B_u,R_u,W_u のうち r >= 0.2 のウィンドウだけのヴァイオリン＋ドット図。
  - B_u,R_u,W_u のうち r <= -0.2 のウィンドウだけのヴァイオリン＋ドット図。
  - 上2つで用いた r を、列=B_u/R_u/W_u とした wide 形式 CSV として出力
    （正のセット・負のセットそれぞれ1ファイル）。

- 新規(今回追加)：
  - 距離閾値以内 (mean_dists <= thr) のウィンドウに対して，
    各同期状態 ("In", "Anti", "Non-corr") が何ウィンドウ連続で続くかの run 長を集計。
    ただし run 長が 2 以上のもののみを対象とする。
  - In / Anti / Non-corr それぞれについて，
      横軸 = 連続ウィンドウ数 (2〜max)
      縦軸 = その長さのエピソード数（★対数スケール）
    のヒストグラムを，B=青, R=赤, W=グレーでオーバーレイした図を出力（計3枚）。
  - In/Anti/Non-corr のエピソード数を足し合わせた「全同期状態エピソード」の
    run 長ヒストグラムを，同様に B/R/W をオーバーレイする図を1枚出力
    （同じ同期状態がどの程度長く継続しやすいかの色条件間比較図。★縦軸ログ）。

★相関係数 r（符号付き）を内部・出力ともに用いる。

★閾値 thr は
  - カウント / 割合 CSV の under/over 分け
  - B_u/B_o などのラベリング
  にのみ使い，図のヒストグラムや時系列には適用しない。

★run 長の計算に関して，
  RUN_EPISODE_MODE によって
    - "under_only" : 閾値以内だけで run を定義（従来どおり）
    - "all_windows": 距離に関係なく全ウィンドウで run を定義
  の切り替えが可能。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ========== ユーザ設定 ==========

INPUT_DIR  = r"data_fixed_id"                        # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"output\0.3-6_0.1"   # 出力先

# カラム名
THEME     = "tailbeat"  # 相関を取る変数（このスクリプト内で新たに作る）
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# パラメータ（窓など）
WIN       = 30          # ウィンドウサイズ [frame]
STEP      = 30          # ステップサイズ [frame]
FPS       = 30.0        # frame/sec

# tailbeat 用バンドパスフィルタ（Hz）
BP_LO_HZ  = 0.3         # 下限周波数
BP_HI_HZ  = 6.0         # 上限周波数

POS_THR   = 0.1        # In-phase 閾値
NEG_THR   = -0.1       # Anti-phase 閾値（= -POS_THR）

# 距離 outlier 閾値モード（※ウィンドウの除外には使わない）
OUTLIER_MODE = "manual"        # "percentile" または "manual"

# OUTLIER_MODE = "percentile" のときのみ使用
DIST_OUTLIER_PERCENTILE = 60.0

# OUTLIER_MODE = "manual" のときのみ使用
MANUAL_DIST_THRESHOLD_PIXELS = 400.0

# --- run 長エピソードの定義モード ---
# "under_only" : 従来どおり「mean_dists <= thr」のウィンドウだけを対象に run を数える
# "all_windows": 距離閾値に関係なく、全ウィンドウを対象に run を数える
RUN_EPISODE_MODE = "under_only"   # または "all_windows"

# 時系列プロット用スムージング窓長（ウィンドウ数）
SMOOTH_WIN = 1  # ここを変更すればスムージングの幅を調整可能

STATE_LABELS = ["In", "Anti", "Non-corr"]  # 同期状態ラベル


# ==================== 基本関数 ====================

def bandpass(x, lo_hz, hi_hz, fs, order=3):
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
    N = len(x)
    if N < win:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step)
    corr = np.zeros(len(starts), dtype=float)

    for i, s in enumerate(starts):
        xs = x[s:s+win]
        ys = y[s:s+win]
        if np.std(xs) == 0 or np.std(ys) == 0:
            c = 0.0
        else:
            c = np.corrcoef(xs, ys)[0, 1]
            if np.isnan(c):
                c = 0.0
        corr[i] = c
    return corr, starts


def classify_sync_state(corr, pos=0.2, neg=-0.2):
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
    if "B-" in name:
        return "B"
    if "R-" in name:
        return "R"
    if "W-" in name:
        return "W"
    return None


def extract_dataset_name(stem):
    m = re.search(r"yolo_pose_track_(.+?)_(all|clean)_tailbeat_raw_dheading_timeseries", stem)
    if m:
        return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_clean_all", stem)
    if m:
        return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_all", stem)
    if m:
        return m.group(1)
    return stem


def compute_tailbeat_from_df(df):
    x0 = df[KP0_X_COL].to_numpy(dtype=float)
    y0 = df[KP0_Y_COL].to_numpy(dtype=float)
    x3 = df[KP3_X_COL].to_numpy(dtype=float)
    y3 = df[KP3_Y_COL].to_numpy(dtype=float)
    x5 = df[KP5_X_COL].to_numpy(dtype=float)
    y5 = df[KP5_Y_COL].to_numpy(dtype=float)

    bx = x0 - x3
    by = y0 - y3
    tx = x5 - x3
    ty = y5 - y3

    cross = bx * ty - by * tx
    norm_b = np.sqrt(bx**2 + by**2)

    tailbeat = np.zeros_like(cross)
    mask = norm_b > 1e-6
    tailbeat[mask] = cross[mask] / norm_b[mask]
    return tailbeat


def compute_heading_series(df):
    x0 = df[KP0_X_COL].to_numpy(dtype=float)
    y0 = df[KP0_Y_COL].to_numpy(dtype=float)
    x3 = df[KP3_X_COL].to_numpy(dtype=float)
    y3 = df[KP3_Y_COL].to_numpy(dtype=float)

    dx = x0 - x3
    dy = y0 - y3
    heading = np.arctan2(dy, dx)
    return heading


def compute_heading_angle_series(heading0, heading1):
    heading0 = np.asarray(heading0)
    heading1 = np.asarray(heading1)
    dtheta = heading0 - heading1
    dtheta = (dtheta + np.pi) % (2*np.pi) - np.pi
    angle_deg = np.degrees(np.abs(dtheta))
    return angle_deg


def compute_window_mean_distances(x0, y0, x1, y1, win=50, step=50):
    N = len(x0)
    if N < win:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step)
    mean_dists = np.zeros(len(starts), dtype=float)
    for i, s in enumerate(starts):
        dx = x0[s:s+win] - x1[s:s+win]
        dy = y0[s:s+win] - y1[s:s+win]
        d = np.sqrt(dx**2 + dy**2)
        mean_dists[i] = d.mean()
    return mean_dists, starts


def compute_window_mean_speed_kp3(x0, y0, x1, y1, win=50, step=50, interval=10):
    x0 = np.asarray(x0, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    y1 = np.asarray(y1, dtype=float)

    N = len(x0)
    if N < win or N <= interval:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step)
    mean_speeds = np.full(len(starts), np.nan, dtype=float)

    for i, s in enumerate(starts):
        e = s + win
        if e - interval <= s:
            continue
        t0 = np.arange(s, e - interval)
        dx0 = x0[t0+interval] - x0[t0]
        dy0 = y0[t0+interval] - y0[t0]
        dx1 = x1[t0+interval] - x1[t0]
        dy1 = y1[t0+interval] - y1[t0]

        speed0 = np.sqrt(dx0**2 + dy0**2)
        speed1 = np.sqrt(dx1**2 + dy1**2)

        speeds_pair = np.vstack([speed0, speed1])
        if speeds_pair.size == 0:
            continue
        mean_speed = np.nanmean(speeds_pair, axis=0)
        disp = np.nanmean((speeds_pair - mean_speed)**2, axis=0)
        if disp.size == 0:
            continue
        mean_speeds[i] = np.nanmean(disp)
    return mean_speeds, starts


def compute_window_mean_pair_speed_kp3(x0, y0, x1, y1, win=50, step=50, interval=10):
    """
    10frameごとのトラベル距離から2個体平均速度を算出し、そのwindow平均を返す。
    """
    x0 = np.asarray(x0, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    y1 = np.asarray(y1, dtype=float)

    N = len(x0)
    if N < win or N <= interval:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step)
    mean_pair_speeds = np.full(len(starts), np.nan, dtype=float)

    for i, s in enumerate(starts):
        e = s + win
        if e - interval <= s:
            continue
        t0 = np.arange(s, e - interval)
        dx0 = x0[t0+interval] - x0[t0]
        dy0 = y0[t0+interval] - y0[t0]
        dx1 = x1[t0+interval] - x1[t0]
        dy1 = y1[t0+interval] - y1[t0]

        speed0 = np.sqrt(dx0**2 + dy0**2)
        speed1 = np.sqrt(dx1**2 + dy1**2)
        mean_speed = (speed0 + speed1) / 2.0
        if mean_speed.size == 0:
            continue
        mean_pair_speeds[i] = np.nanmean(mean_speed)
    return mean_pair_speeds, starts


def normalize_frame_column(df):
    if "frame" not in df.columns:
        return np.arange(len(df), dtype=int)

    s = df["frame"]
    if np.issubdtype(s.dtype, np.number):
        arr = s.to_numpy(dtype=float)
    else:
        s_num = pd.to_numeric(s, errors="coerce")
        if s_num.notna().all():
            arr = s_num.to_numpy(dtype=float)
        else:
            s_str = s.astype(str)
            s_digits = s_str.str.extract(r"(\d+)")[0]
            s_num2 = pd.to_numeric(s_digits, errors="coerce")
            if s_num2.notna().all():
                arr = s_num2.to_numpy(dtype=float)
            else:
                arr = np.arange(len(df), dtype=float)
    return arr.astype(int)


def smooth3(x, win=SMOOTH_WIN):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    win = int(win)
    if win <= 1:
        return x.copy()
    if win > x.size:
        win = x.size
    kernel = np.ones(win, dtype=float) / float(win)
    y = np.convolve(x, kernel, mode="same")
    return y


def compute_run_lengths_for_state(states, under_mask, target_state, mode="under_only"):
    """
    states: np.ndarray of str ("In", "Anti", "Non-corr")
    under_mask: np.ndarray の bool (mean_dists <= thr)
    target_state: str (one of STATE_LABELS)
    mode:
      - "under_only" : under_mask が True かつ target_state が連続する run をカウント
      - "all_windows": 距離閾値は無視し、target_state が連続する run をカウント

    いずれにしても、run 長が 2 以上のもののみを返す。
    """
    states = np.asarray(states)
    under_mask = np.asarray(under_mask, dtype=bool)
    run_lengths = []

    in_run = False
    cur_len = 0

    for s, u in zip(states, under_mask):
        if mode == "under_only":
            cond = u and (s == target_state)
        elif mode == "all_windows":
            cond = (s == target_state)
        else:
            raise ValueError(f"Unknown run-length mode: {mode}")

        if cond:
            if in_run:
                cur_len += 1
            else:
                in_run = True
                cur_len = 1
        else:
            if in_run:
                if cur_len >= 2:
                    run_lengths.append(cur_len)
                in_run = False
                cur_len = 0

    if in_run and cur_len >= 2:
        run_lengths.append(cur_len)

    return run_lengths


# ==================== メイン処理 ====================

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

    records = []
    all_dists       = []
    all_angles      = []
    all_speeds_disp = []
    all_speeds_mean = []

    # ---------- 1パス目 ----------
    for csv_path in csv_files:
        print(f"[INFO] (pass1) processing: {csv_path.name}")
        df = pd.read_csv(csv_path)
        if "track_id" not in df.columns:
            print(f"  [SKIP] track_id カラムがありません: {csv_path.name}")
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        df0_all = df[df["track_id"] == 0]
        df1_all = df[df["track_id"] == 1]
        if len(df0_all) == 0 or len(df1_all) == 0:
            print(f"  [SKIP] track_id 0 or 1 がありません: {csv_path.name}")
            continue

        df0_all = df0_all.sort_values("frame_num").set_index("frame_num")
        df1_all = df1_all.sort_values("frame_num").set_index("frame_num")

        common_frames = np.intersect1d(df0_all.index.values, df1_all.index.values)
        if len(common_frames) < WIN:
            print(f"  [SKIP] 共通フレーム数が少なすぎます: {csv_path.name}")
            continue

        df0 = df0_all.loc[common_frames].reset_index()
        df1 = df1_all.loc[common_frames].reset_index()
        frames = common_frames.astype(int)

        required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        for col in required_cols:
            if col not in df0.columns or col not in df1.columns:
                print(f"  [SKIP] 必要カラム {col} が不足: {csv_path.name}")
                break
        else:
            df0[THEME] = compute_tailbeat_from_df(df0)
            df1[THEME] = compute_tailbeat_from_df(df1)
            x_raw = df0[THEME].to_numpy(dtype=float)
            y_raw = df1[THEME].to_numpy(dtype=float)

            h0 = compute_heading_series(df0)
            h1 = compute_heading_series(df1)
            angle_frame = compute_heading_angle_series(h0, h1)

            x_bp = bandpass(x_raw, BP_LO_HZ, BP_HI_HZ, FPS)
            y_bp = bandpass(y_raw, BP_LO_HZ, BP_HI_HZ, FPS)

            corr_raw, starts_idx = crosscorr_no_lag(x_bp, y_bp, WIN, STEP)
            if len(corr_raw) == 0:
                print(f"  [SKIP] 有効なウィンドウがありません: {csv_path.name}")
                continue

            starts_idx = np.asarray(starts_idx, dtype=int)
            win_angle = np.zeros(len(starts_idx), dtype=float)
            for i, s_idx in enumerate(starts_idx):
                seg = angle_frame[s_idx:s_idx+WIN]
                win_angle[i] = np.nanmean(seg)

            states = classify_sync_state(corr_raw, POS_THR, NEG_THR)

            x0 = df0[KP3_X_COL].to_numpy(dtype=float)
            y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
            x1 = df1[KP3_X_COL].to_numpy(dtype=float)
            y1 = df1[KP3_Y_COL].to_numpy(dtype=float)
            mean_dists, _ = compute_window_mean_distances(x0, y0, x1, y1, WIN, STEP)

            win_speed10_disp, _ = compute_window_mean_speed_kp3(
                x0, y0, x1, y1, WIN, STEP, interval=10
            )
            win_speed10_mean, _ = compute_window_mean_pair_speed_kp3(
                x0, y0, x1, y1, WIN, STEP, interval=10
            )

            L = min(len(corr_raw), len(mean_dists), len(win_angle),
                    len(win_speed10_disp), len(win_speed10_mean))
            corr_raw        = corr_raw[:L]
            states          = states[:L]
            mean_dists      = mean_dists[:L]
            win_angle       = win_angle[:L]
            win_speed10_disp  = win_speed10_disp[:L]
            win_speed10_mean  = win_speed10_mean[:L]

            stem = csv_path.stem
            dataset_name = extract_dataset_name(stem)
            group = detect_group_from_name(stem) or "Unknown"

            records.append({
                "dataset": dataset_name,
                "group": group,
                "corr_raw": corr_raw,
                "states": states,
                "mean_dists": mean_dists,
                "angle_deg": win_angle,
                "speed10_disp": win_speed10_disp,
                "speed10_mean": win_speed10_mean,
                "tb0_raw": x_raw,
                "tb1_raw": y_raw,
                "tb0_bp": x_bp,
                "tb1_bp": y_bp,
                "frames": frames,
            })

            all_dists.extend(mean_dists.tolist())
            all_angles.extend(win_angle.tolist())
            all_speeds_disp.extend(win_speed10_disp.tolist())
            all_speeds_mean.extend(win_speed10_mean.tolist())

    if not records:
        print("[WARN] 有効なデータが 1つもありませんでした。")
        return

    # ---------- 全windowの分布 ----------
    def plot_global_hist(values, xlabel, filename):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            print(f"[WARN] {xlabel}: 有効な値がありません。")
            return
        vmin, vmax = float(v.min()), float(v.max())
        if vmin == vmax:
            print(f"[WARN] {xlabel}: min==max なのでスキップ。")
            return
        bins = np.linspace(vmin, vmax, 101)
        hist, edges = np.histogram(v, bins=bins)
        total = hist.sum()
        if total == 0:
            print(f"[WARN] {xlabel}: 全bin 0。")
            return
        frac = hist / total
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.figure(figsize=(8, 5))
        plt.bar(centers, frac, width=(edges[1]-edges[0]), align="center")
        plt.xlabel(xlabel)
        plt.ylabel("Fraction of windows")
        plt.title(f"Distribution of {xlabel} (all windows, all datasets)")
        plt.tight_layout()
        out_path = output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    plot_global_hist(all_dists,
                     "Mean distance of kp3 (pixels)",
                     "global_hist_distance_allwindows.png")
    plot_global_hist(all_angles,
                     "Mean heading difference (deg)",
                     "global_hist_angle_allwindows.png")
    plot_global_hist(all_speeds_disp,
                     "Mean dispersion of 10-frame kp3 speed (pixels^2)",
                     "global_hist_speed10disp_allwindows.png")
    plot_global_hist(all_speeds_mean,
                     "Mean 10-frame pair speed of kp3 (pixels per 10 frames)",
                     "global_hist_speed10mean_allwindows.png")

    # ---------- 距離閾値 thr 決定（ラベル分け専用） ----------
    all_dists_arr = np.asarray(all_dists, dtype=float)
    all_dists_arr = all_dists_arr[np.isfinite(all_dists_arr)]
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
    print(f"[INFO] outlier threshold mode (for labels only): {thr_mode_str}")
    print(f"[INFO] threshold value: {thr:.3f} pixels\n")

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
        f.write("※ この閾値はウィンドウ除外には使用していません（ラベル分け・CSV集計のみ）\n")
    print(f"[INFO] saved: {threshold_txt}")

    dataset_to_record = {rec["dataset"]: rec for rec in records}

    corr_dict = {}
    dataset_info = {}
    group_dists      = {"B": [], "R": [], "W": [], "ALL": []}
    group_angles2    = {"B": [], "R": [], "W": [], "ALL": []}
    group_speed_mean = {"B": [], "R": [], "W": [], "ALL": []}

    labels_all = ["B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    corr_groups  = {k: [] for k in labels_all}
    angle_groups = {k: [] for k in labels_all}
    group_windows = {k: [] for k in labels_all}

    # --- 新規: run length 集計用 dict (group B/R/W × state) ---
    runlengths_by_group_state = {
        "B": {state: [] for state in STATE_LABELS},
        "R": {state: [] for state in STATE_LABELS},
        "W": {state: [] for state in STATE_LABELS},
    }

    # ---------- 2パス目 ----------
    for rec in records:
        dataset_name = rec["dataset"]
        group        = rec["group"]
        corr_raw     = np.asarray(rec["corr_raw"], dtype=float)
        states       = np.asarray(rec["states"])
        mean_dists   = np.asarray(rec["mean_dists"], dtype=float)
        angles       = np.asarray(rec["angle_deg"], dtype=float)
        speed_mean   = np.asarray(rec["speed10_mean"], dtype=float)

        allfinite_mask   = np.isfinite(mean_dists)
        dists_allfinite  = mean_dists[allfinite_mask]
        angles_allfinite = angles[allfinite_mask]
        speeds_allfinite = speed_mean[np.isfinite(speed_mean)]

        if group in group_dists:
            group_dists[group].extend(dists_allfinite.tolist())
            group_angles2[group].extend(angles_allfinite.tolist())
            group_speed_mean[group].extend(speeds_allfinite.tolist())
        group_dists["ALL"].extend(dists_allfinite.tolist())
        group_angles2["ALL"].extend(angles_allfinite.tolist())
        group_speed_mean["ALL"].extend(speeds_allfinite.tolist())

        under_mask = allfinite_mask & (mean_dists <= thr)
        over_mask  = allfinite_mask & (mean_dists > thr)

        states_under = states[under_mask]
        states_over  = states[over_mask]
        corr_under   = corr_raw[under_mask]

        n_win_under  = len(states_under)
        n_in_under   = int(np.sum(states_under == "In"))
        n_anti_under = int(np.sum(states_under == "Anti"))
        n_non_under  = int(np.sum(states_under == "Non-corr"))

        if n_win_under > 0:
            in_pct_under   = n_in_under   / n_win_under * 100.0
            anti_pct_under = n_anti_under / n_win_under * 100.0
            non_pct_under  = n_non_under  / n_win_under * 100.0
        else:
            in_pct_under = anti_pct_under = non_pct_under = np.nan

        n_win_over  = len(states_over)
        n_in_over   = int(np.sum(states_over == "In"))
        n_anti_over = int(np.sum(states_over == "Anti"))
        n_non_over  = int(np.sum(states_over == "Non-corr"))

        if n_win_over > 0:
            in_pct_over   = n_in_over   / n_win_over * 100.0
            anti_pct_over = n_anti_over / n_win_over * 100.0
            non_pct_over  = n_non_over  / n_win_over * 100.0
        else:
            in_pct_over = anti_pct_over = non_pct_over = np.nan

        if n_win_under > 0:
            corr_dict[dataset_name] = corr_under
        else:
            print(f"[INFO] dataset {dataset_name}: 閾値以下の under ウィンドウが 0 です。")

        dataset_info[dataset_name] = {
            "group": group,
            "n_win": n_win_under,
            "n_in": n_in_under,
            "n_anti": n_anti_under,
            "n_non": n_non_under,
            "In_pct": in_pct_under,
            "Anti_pct": anti_pct_under,
            "Noncorr_pct": non_pct_under,
            "out_n_win": n_win_over,
            "out_n_in": n_in_over,
            "out_n_anti": n_anti_over,
            "out_n_non": n_non_over,
            "out_In_pct": in_pct_over,
            "out_Anti_pct": anti_pct_over,
            "out_Noncorr_pct": non_pct_over,
        }

        if group in ["B", "R", "W"]:
            # B/R/W の distance-group 別 corr/angle 集計
            for idx, d in enumerate(mean_dists):
                if not np.isfinite(d):
                    continue
                suffix      = "u" if d <= thr else "o"
                group_label = f"{group}_{suffix}"
                if group_label not in corr_groups:
                    continue
                corr_raw_val = float(corr_raw[idx])
                corr_abs_val = abs(corr_raw_val)
                angle_val    = float(angles[idx])
                corr_groups[group_label].append(corr_raw_val)
                angle_groups[group_label].append(angle_val)
                group_windows[group_label].append({
                    "corr_raw": corr_raw_val,
                    "corr_abs": corr_abs_val,
                    "dataset": dataset_name,
                    "win_idx": idx,
                })

            # --- run length 集計 ---
            for state_label in STATE_LABELS:
                rl = compute_run_lengths_for_state(
                    states,
                    under_mask,
                    state_label,
                    mode=RUN_EPISODE_MODE,
                )
                runlengths_by_group_state[group][state_label].extend(rl)

    # ---------- run length の可視化 ----------
    # global 最大 run 長を求める
    global_max_run = 0
    for g in ["B", "R", "W"]:
        for st in STATE_LABELS:
            vals = runlengths_by_group_state[g][st]
            if len(vals) > 0:
                max_v = max(vals)
                if max_v > global_max_run:
                    global_max_run = max_v

    if global_max_run < 2:
        print("[WARN] 有効な run length (>=2) がありません。run 可視化をスキップします。")
    else:
        x_vals = np.arange(2, global_max_run + 1)  # 2〜max
        colors_group = {"B": "blue", "R": "red", "W": "gray"}

        if RUN_EPISODE_MODE == "under_only":
            cond_str = f"(only windows with mean distance <= {thr:.1f} px)"
        elif RUN_EPISODE_MODE == "all_windows":
            cond_str = "(all windows; no distance threshold for run detection)"
        else:
            cond_str = f"(mode={RUN_EPISODE_MODE})"

        # 状態ごと (In, Anti, Non-corr) に B/R/W オーバーレイ
        for state_label in STATE_LABELS:
            plt.figure(figsize=(8, 5))
            any_data = False
            for g in ["B", "R", "W"]:
                rl = np.asarray(runlengths_by_group_state[g][state_label], dtype=int)
                rl = rl[rl >= 2]
                if rl.size == 0:
                    continue
                any_data = True
                counts = np.array([(rl == L).sum() for L in x_vals], dtype=int)
                plt.plot(x_vals, counts, marker="o", label=g,
                         color=colors_group.get(g, None))
            if not any_data:
                plt.close()
                print(f"[WARN] state={state_label}: run length データなし。")
                continue
            plt.xlabel("Run length (number of consecutive windows)")
            plt.ylabel("Count of episodes (log scale)")
            plt.yscale("log")   # ★ 縦軸を対数スケールに
            plt.title(
                f"Run-length distribution of {state_label} episodes\n"
                f"{cond_str}"
            )
            plt.xticks(x_vals)
            plt.grid(True, which="both", alpha=0.3)
            plt.legend(title="Group")
            plt.tight_layout()

            # state_label をファイル名用に変換
            if state_label == "Non-corr":
                state_tag = "Noncorr"
            else:
                state_tag = state_label
            out_run_fig = output_dir / f"runlength_hist_{state_tag}_by_group.png"
            plt.savefig(out_run_fig, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_run_fig}")

        # 全同期状態 (In + Anti + Non-corr) を足し合わせた run length 分布
        plt.figure(figsize=(8, 5))
        any_data_total = False
        for g in ["B", "R", "W"]:
            rl_all = []
            for st in STATE_LABELS:
                rl_all.extend(runlengths_by_group_state[g][st])
            rl_all = np.asarray(rl_all, dtype=int)
            rl_all = rl_all[rl_all >= 2]
            if rl_all.size == 0:
                continue
            any_data_total = True
            counts = np.array([(rl_all == L).sum() for L in x_vals], dtype=int)
            plt.plot(x_vals, counts, marker="o", label=g,
                     color=colors_group.get(g, None))
        if any_data_total:
            plt.xlabel("Run length (number of consecutive windows)")
            plt.ylabel("Count of episodes (all states combined, log scale)")
            plt.yscale("log")   # ★ 縦軸ログ
            plt.title(
                "Run-length distribution of all sync episodes\n"
                f"(In/Anti/Non-corr combined) {cond_str}"
            )
            plt.xticks(x_vals)
            plt.grid(True, which="both", alpha=0.3)
            plt.legend(title="Group")
            plt.tight_layout()
            out_run_total = output_dir / "runlength_hist_all_states_by_group.png"
            plt.savefig(out_run_total, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_run_total}")
        else:
            plt.close()
            print("[WARN] 全状態の run length データがありません。")

    # ---------- corr_windows_wide (underのみ) ----------
    if corr_dict:
        max_len = max(len(v) for v in corr_dict.values())
        df_corr = pd.DataFrame(index=range(max_len))
        for dataset_name, corr_vals in corr_dict.items():
            s = pd.Series(corr_vals, index=range(len(corr_vals)), dtype=float)
            df_corr[dataset_name] = s
        df_corr.index.name = "window_index"
        out_corr_csv = output_dir / "corr_windows_wide_filtered_signed.csv"
        df_corr.to_csv(out_corr_csv, float_format="%.6f")
        print(f"[INFO] saved: {out_corr_csv}")

    # ---------- datasetごとのカウント ----------
    rows = []
    for dataset_name, info in dataset_info.items():
        rows.append({
            "dataset": dataset_name,
            "group": info["group"],
            "In_count": info["n_in"],
            "Anti_count": info["n_anti"],
            "Noncorr_count": info["n_non"],
            "In_pct": info["In_pct"],
            "Anti_pct": info["Anti_pct"],
            "Noncorr_pct": info["Noncorr_pct"],
            "n_windows": info["n_win"],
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

    # ---------- groupごとのカウント ----------
    group_rows = []
    for group in ["B", "R", "W"]:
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
            "In_count": n_in,
            "Anti_count": n_anti,
            "Noncorr_count": n_non,
            "In_pct": in_pct,
            "Anti_pct": anti_pct,
            "Noncorr_pct": non_pct,
            "n_windows": n_win,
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

    # ---------- 距離ヒストグラム ----------
    if not group_dists["ALL"]:
        print("[WARN] 距離データが空です。")
    else:
        global_max = max(np.max(v) for v in group_dists.values() if len(v) > 0)
        bins = np.linspace(0, global_max, 101)
        bin_centers = (bins[:-1] + bins[1:]) / 2.0

        def plot_hist_for_group(group_name, dists, filename):
            dists = np.asarray(dists, dtype=float)
            if len(dists) == 0:
                print(f"[WARN] group {group_name}: 距離データなし。")
                return
            hist, _ = np.histogram(dists, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.figure(figsize=(8, 5))
            plt.bar(bin_centers, ratios, width=(bins[1]-bins[0]), align="center")
            plt.xlabel("Mean distance of kp3 (pixels)")
            plt.ylabel("Fraction of windows")
            plt.title(
                f"Distance distribution (group = {group_name})\n"
                f"(all windows; no distance outlier removal)"
            )
            plt.tight_layout()
            out_path = output_dir / filename
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if group_dists[g]:
                plot_hist_for_group(g, group_dists[g], f"dist_hist_{g}.png")

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if not group_dists[g]:
                continue
            dists = np.asarray(group_dists[g], dtype=float)
            hist, _ = np.histogram(dists, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.plot(bin_centers, ratios, label=g, linewidth=2, color=colors.get(g, None))
        plt.xlabel("Mean distance of kp3 (pixels)")
        plt.ylabel("Fraction of windows")
        plt.title(
            "Distance distribution by group (B/R/W)\n"
            "(all windows; no distance outlier removal)"
        )
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "dist_hist_groups_overlay.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")

    # ---------- heading diff ヒストグラム ----------
    if not group_angles2["ALL"]:
        print("[WARN] 角度データが空です。")
    else:
        global_max_angle = max(np.max(v) for v in group_angles2.values() if len(v) > 0)
        upper = max(180.0, float(global_max_angle))
        angle_bins = np.linspace(0.0, upper, 101)
        angle_centers = (angle_bins[:-1] + angle_bins[1:]) / 2.0

        def plot_angle_hist_for_group(group_name, angles, filename):
            angles = np.asarray(angles, dtype=float)
            if len(angles) == 0:
                print(f"[WARN] group {group_name}: 角度データなし。")
                return
            hist, _ = np.histogram(angles, bins=angle_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.figure(figsize=(8, 5))
            plt.bar(angle_centers, ratios, width=(angle_bins[1]-angle_bins[0]), align="center")
            plt.xlabel("Mean heading difference (deg)")
            plt.ylabel("Fraction of windows")
            plt.title(
                f"Heading diff distribution (group = {group_name})\n"
                f"(all windows; no distance outlier removal)"
            )
            plt.tight_layout()
            out_path = output_dir / filename
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if group_angles2[g]:
                plot_angle_hist_for_group(g, group_angles2[g], f"angle_hist_{g}.png")

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if not group_angles2[g]:
                continue
            vals = np.asarray(group_angles2[g], dtype=float)
            hist, _ = np.histogram(vals, bins=angle_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.plot(angle_centers, ratios, label=g, linewidth=2, color=colors.get(g, None))
        plt.xlabel("Mean heading difference (deg)")
        plt.ylabel("Fraction of windows")
        plt.title(
            "Heading diff distribution by group (B/R/W)\n"
            "(all windows; no distance outlier removal)"
        )
        plt.legend()
        plt.tight_layout()
        out_angle_overlay = output_dir / "angle_hist_groups_overlay.png"
        plt.savefig(out_angle_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_angle_overlay}")

    # ---------- mean 速度ヒストグラム（新規） ----------
    if not group_speed_mean["ALL"]:
        print("[WARN] 平均速度データが空です。")
    else:
        global_max_speed = max(np.max(v) for v in group_speed_mean.values() if len(v) > 0)
        speed_bins = np.linspace(0.0, global_max_speed, 101)
        speed_centers = (speed_bins[:-1] + speed_bins[1:]) / 2.0

        def plot_speed_hist_for_group(group_name, speeds, filename):
            speeds = np.asarray(speeds, dtype=float)
            if len(speeds) == 0:
                print(f"[WARN] group {group_name}: 平均速度データなし。")
                return
            hist, _ = np.histogram(speeds, bins=speed_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.figure(figsize=(8, 5))
            plt.bar(speed_centers, ratios, width=(speed_bins[1]-speed_bins[0]), align="center")
            plt.xlabel("Mean 10-frame pair speed of kp3 (pixels per 10 frames)")
            plt.ylabel("Fraction of windows")
            plt.title(
                f"Mean speed distribution (group = {group_name})\n"
                f"(all windows; no distance outlier removal)"
            )
            plt.tight_layout()
            out_path = output_dir / filename
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if group_speed_mean[g]:
                plot_speed_hist_for_group(g, group_speed_mean[g], f"speed_mean_hist_{g}.png")

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if not group_speed_mean[g]:
                continue
            vals = np.asarray(group_speed_mean[g], dtype=float)
            hist, _ = np.histogram(vals, bins=speed_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.plot(speed_centers, ratios, label=g, linewidth=2, color=colors.get(g, None))
        plt.xlabel("Mean 10-frame pair speed of kp3 (pixels per 10 frames)")
        plt.ylabel("Fraction of windows")
        plt.title(
            "Mean 10-frame pair speed distribution by group (B/R/W)\n"
            "(all windows; no distance outlier removal)"
        )
        plt.legend()
        plt.tight_layout()
        out_speed_overlay = output_dir / "speed_mean_hist_groups_overlay.png"
        plt.savefig(out_speed_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_speed_overlay}")

    # ---------- tailbeat相関 r ヒストグラム & ヴァイオリン ----------
    corr_bins = np.linspace(-1.0, 1.0, 101)
    corr_centers = (corr_bins[:-1] + corr_bins[1:]) / 2.0

    def compute_corr_hist(vals):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        hist, _ = np.histogram(vals, bins=corr_bins)
        total = hist.sum()
        if total == 0:
            return None
        frac = hist / total
        return frac

    for lbl in labels_all:
        frac = compute_corr_hist(corr_groups[lbl])
        if frac is None:
            print(f"[WARN] corr hist: group {lbl} has no valid data.")
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(corr_centers, frac, linewidth=2)
        plt.xlabel("Tailbeat correlation r")
        plt.ylabel("Fraction of windows")
        plt.title(f"Distribution of tailbeat correlation (group = {lbl})")
        plt.tight_layout()
        out_path = output_dir / f"corr_hist_{lbl}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    colors = {"B": "blue", "R": "red", "W": "gray"}
    pair_specs = [("B", "B_u", "B_o"), ("R", "R_u", "R_o"), ("W", "W_u", "W_o")]

    for base, u_lbl, o_lbl in pair_specs:
        frac_u = compute_corr_hist(corr_groups[u_lbl])
        frac_o = compute_corr_hist(corr_groups[o_lbl])
        if frac_u is None and frac_o is None:
            print(f"[WARN] corr pair hist: {u_lbl}, {o_lbl} have no valid data.")
            continue
        plt.figure(figsize=(8, 5))
        col = colors.get(base, "black")
        if frac_u is not None:
            plt.plot(corr_centers, frac_u, "-", linewidth=2, color=col, label=f"{u_lbl} (under)")
        if frac_o is not None:
            plt.plot(corr_centers, frac_o, "--", linewidth=2, color=col, label=f"{o_lbl} (over)")
        plt.xlabel("Tailbeat correlation r")
        plt.ylabel("Fraction of windows")
        plt.title(f"Tailbeat correlation distribution (pair: {base}_u vs {base}_o)")
        plt.legend()
        plt.tight_layout()
        out_path = output_dir / f"corr_hist_pair_{base}_u_o.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    # under overlay
    plt.figure(figsize=(8, 5))
    any_under = False
    for base, lbl in [("B", "B_u"), ("R", "R_u"), ("W", "W_u")]:
        frac = compute_corr_hist(corr_groups[lbl])
        if frac is None:
            continue
        any_under = True
        col = colors.get(base, "black")
        plt.plot(corr_centers, frac, linewidth=2, label=lbl, color=col)
    if any_under:
        plt.xlabel("Tailbeat correlation r")
        plt.ylabel("Fraction of windows")
        plt.title("Tailbeat correlation distribution (under groups: B_u, R_u, W_u)")
        plt.legend()
        plt.tight_layout()
        out_path = output_dir / "corr_hist_under_overlay.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")
    else:
        plt.close()

    # over overlay
    plt.figure(figsize=(8, 5))
    any_over = False
    for base, lbl in [("B", "B_o"), ("R", "R_o"), ("W", "W_o")]:
        frac = compute_corr_hist(corr_groups[lbl])
        if frac is None:
            continue
        any_over = True
        col = colors.get(base, "black")
        plt.plot(corr_centers, frac, linewidth=2, label=lbl, color=col)
    if any_over:
        plt.xlabel("Tailbeat correlation r")
        plt.ylabel("Fraction of windows")
        plt.title("Tailbeat correlation distribution (over groups: B_o, R_o, W_o)")
        plt.legend()
        plt.tight_layout()
        out_path = output_dir / "corr_hist_over_overlay.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")
    else:
        plt.close()

    # ----- 5) ヴァイオリン（全window; 既存） -----
    plot_labels = [lbl for lbl in labels_all if len(corr_groups[lbl]) > 0]
    if plot_labels:
        data = [np.asarray(corr_groups[lbl], dtype=float) for lbl in plot_labels]
        positions = np.arange(1, len(plot_labels)+1)
        plt.figure(figsize=(8, 5))
        plt.violinplot(
            data,
            positions=positions,
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )
        rng = np.random.default_rng(0)
        for pos, vals in zip(positions, data):
            if len(vals) == 0:
                continue
            x = np.full_like(vals, pos, dtype=float)
            x = x + (rng.random(len(vals)) - 0.5) * 0.1
            plt.scatter(x, vals, s=6, alpha=0.6)
        plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plt.xticks(positions, plot_labels)
        plt.ylabel("Correlation coefficient r")
        plt.ylim(-1.0, 1.0)
        plt.title(
            "Tailbeat correlation r by distance group\n"
            "(u: under threshold, o: over threshold; all windows used)"
        )
        plt.tight_layout()
        out_violin = output_dir / "corr_violin_under_over_groups_signed.png"
        plt.savefig(out_violin, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_violin}")

        max_len = max(len(corr_groups[lbl]) for lbl in labels_all)
        df_corr_groups = pd.DataFrame(index=range(max_len))
        for lbl in labels_all:
            vals = np.asarray(corr_groups[lbl], dtype=float)
            s = pd.Series(vals, index=range(len(vals)))
            df_corr_groups[lbl] = s
        out_corr_groups_csv = output_dir / "corr_values_by_group_under_over_signed.csv"
        df_corr_groups.to_csv(out_corr_groups_csv, float_format="%.6f", index_label="index")
        print(f"[INFO] saved: {out_corr_groups_csv}")
    else:
        print("[WARN] violin plot 用の相関データがありません。")

    # ----- 5') 新規: r>=0.2 と r<=-0.2 に絞った B_u,R_u,W_u のヴァイオリン＋CSV -----

    under_labels = ["B_u", "R_u", "W_u"]

    # r >= POS_THR のみ
    pos_data_dict = {}
    for lbl in under_labels:
        vals = np.asarray(corr_groups[lbl], dtype=float)
        vals = vals[np.isfinite(vals)]
        vals = vals[vals >= POS_THR]
        pos_data_dict[lbl] = vals

    pos_plot_labels = [lbl for lbl in under_labels if len(pos_data_dict[lbl]) > 0]
    if pos_plot_labels:
        data = [pos_data_dict[lbl] for lbl in pos_plot_labels]
        positions = np.arange(1, len(pos_plot_labels)+1)
        plt.figure(figsize=(8, 5))
        plt.violinplot(
            data,
            positions=positions,
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )
        rng = np.random.default_rng(1)
        for pos, vals in zip(positions, data):
            x = np.full_like(vals, pos, dtype=float)
            x = x + (rng.random(len(vals)) - 0.5) * 0.1
            plt.scatter(x, vals, s=6, alpha=0.6)
        plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plt.xticks(positions, pos_plot_labels)
        plt.ylabel("Correlation coefficient r (r ≥ 0.2)")
        plt.ylim(-1.0, 1.0)
        plt.title("Tailbeat correlation r ≥ 0.2 (B_u, R_u, W_u)")
        plt.tight_layout()
        out_pos_violin = output_dir / "corr_violin_under_r_ge0p2_BuRuWu.png"
        plt.savefig(out_pos_violin, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_pos_violin}")

        max_len_pos = max(len(pos_data_dict[lbl]) for lbl in under_labels)
        df_pos = pd.DataFrame(index=range(max_len_pos))
        for lbl in under_labels:
            vals = pos_data_dict[lbl]
            s = pd.Series(vals, index=range(len(vals)))
            df_pos[lbl] = s
        out_pos_csv = output_dir / "corr_r_ge0p2_by_group_under_only.csv"
        df_pos.to_csv(out_pos_csv, float_format="%.6f", index_label="index")
        print(f"[INFO] saved: {out_pos_csv}")
    else:
        print("[WARN] r>=0.2 のデータがありません。")

    # r <= NEG_THR のみ
    neg_data_dict = {}
    for lbl in under_labels:
        vals = np.asarray(corr_groups[lbl], dtype=float)
        vals = vals[np.isfinite(vals)]
        vals = vals[vals <= NEG_THR]
        neg_data_dict[lbl] = vals

    neg_plot_labels = [lbl for lbl in under_labels if len(neg_data_dict[lbl]) > 0]
    if neg_plot_labels:
        data = [neg_data_dict[lbl] for lbl in neg_plot_labels]
        positions = np.arange(1, len(neg_plot_labels)+1)
        plt.figure(figsize=(8, 5))
        plt.violinplot(
            data,
            positions=positions,
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )
        rng = np.random.default_rng(2)
        for pos, vals in zip(positions, data):
            x = np.full_like(vals, pos, dtype=float)
            x = x + (rng.random(len(vals)) - 0.5) * 0.1
            plt.scatter(x, vals, s=6, alpha=0.6)
        plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plt.xticks(positions, neg_plot_labels)
        plt.ylabel("Correlation coefficient r (r ≤ -0.2)")
        plt.ylim(-1.0, 1.0)
        plt.title("Tailbeat correlation r ≤ -0.2 (B_u, R_u, W_u)")
        plt.tight_layout()
        out_neg_violin = output_dir / "corr_violin_under_r_le-0p2_BuRuWu.png"
        plt.savefig(out_neg_violin, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_neg_violin}")

        max_len_neg = max(len(neg_data_dict[lbl]) for lbl in under_labels)
        df_neg = pd.DataFrame(index=range(max_len_neg))
        for lbl in under_labels:
            vals = neg_data_dict[lbl]
            s = pd.Series(vals, index=range(len(vals)))
            df_neg[lbl] = s
        out_neg_csv = output_dir / "corr_r_le-0p2_by_group_under_only.csv"
        df_neg.to_csv(out_neg_csv, float_format="%.6f", index_label="index")
        print(f"[INFO] saved: {out_neg_csv}")
    else:
        print("[WARN] r<=-0.2 のデータがありません。")

    # ----- 6) 角度差 vs r 散布図（既存） -----
    summary_rows = []
    for group_label in labels_all:
        angles = np.asarray(angle_groups[group_label], dtype=float)
        corrs  = np.asarray(corr_groups[group_label], dtype=float)
        mask = np.isfinite(angles) & np.isfinite(corrs)
        angles = angles[mask]
        corrs  = corrs[mask]
        if len(angles) < 2:
            print(f"[INFO] {group_label}: 有効な (angle, corr) ペアが少ないため散布図をスキップします。")
            continue
        slope, intercept = np.polyfit(angles, corrs, 1)
        r_lin = np.corrcoef(angles, corrs)[0, 1]
        x_line = np.linspace(0, 180, 200)
        y_line = slope * x_line + intercept
        plt.figure(figsize=(6, 5))
        plt.scatter(angles, corrs, s=12, alpha=0.5)
        plt.plot(x_line, y_line, linewidth=2)
        plt.xlabel("Mean heading difference in window [deg]")
        plt.ylabel("Tailbeat correlation r (lag 0, band-pass)")
        plt.xlim(0, 180)
        plt.ylim(-1.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.title(
            f"Heading diff vs tailbeat corr (r) ({group_label})\n"
            f"r = {slope:.3f} x + {intercept:.3f}, "
            f"Pearson r = {r_lin:.3f}, n = {len(angles)}"
        )
        plt.tight_layout()
        out_scatter = output_dir / f"theta_diff_vs_corr_{group_label}.png"
        plt.savefig(out_scatter, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_scatter}")
        summary_rows.append({
            "group_label": group_label,
            "n_windows": len(angles),
            "slope": slope,
            "intercept": intercept,
            "pearson_r_angle_vs_corr": r_lin,
        })
    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        out_summary_csv = output_dir / "theta_diff_vs_corr_linear_fit_summary_signed.csv"
        df_summary.to_csv(out_summary_csv, index=False, float_format="%.6f")
        print(f"[INFO] saved: {out_summary_csv}")
    else:
        print("[WARN] 角度差 vs 相関係数 の有効データがありません。")

    # ----- 7) overview 時系列（既存） -----
    for rec in records:
        dataset_name = rec["dataset"]
        frames = rec["frames"]
        corr_raw = rec["corr_raw"]
        mean_dists = rec["mean_dists"]
        angles = rec["angle_deg"]
        speed10_disp = rec["speed10_disp"]

        N_frames = len(frames)
        starts = np.arange(0, N_frames - WIN + 1, STEP)
        if len(starts) == 0 or len(corr_raw) == 0:
            print(f"[INFO] {dataset_name}: 時系列オーバーレイ対象ウィンドウなし。")
            continue

        L = min(len(starts), len(corr_raw), len(mean_dists), len(angles), len(speed10_disp))
        starts = starts[:L]
        corr_raw = corr_raw[:L]
        mean_dists = mean_dists[:L]
        angles = angles[:L]
        speed10_disp = speed10_disp[:L]

        corr_smoothed  = smooth3(corr_raw, win=SMOOTH_WIN)
        dist_smoothed  = smooth3(mean_dists, win=SMOOTH_WIN)
        angle_smoothed = smooth3(angles, win=SMOOTH_WIN)
        speed_smoothed = smooth3(speed10_disp, win=SMOOTH_WIN)

        centers = []
        for s in starts:
            c_idx = s + WIN//2
            centers.append(frames[-1] if c_idx >= len(frames) else frames[c_idx])
        centers = np.asarray(centers, dtype=int)

        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))

        ax1 = axes[0]
        ax1.plot(centers, corr_smoothed, label="tailbeat corr (r, smoothed)", linewidth=1.0)
        ax1.set_ylabel("r (tailbeat)")
        ax1.set_ylim(-1.0, 1.0)
        ax1.grid(True, alpha=0.3)
        ax1r = ax1.twinx()
        ax1r.plot(centers, dist_smoothed, label="distance (smoothed)", linewidth=1.0, alpha=0.7)
        ax1r.set_ylabel("distance (pixels)")
        ax1.set_title(f"Window-wise indicators (dataset={dataset_name})")

        ax2 = axes[1]
        ax2.plot(centers, corr_smoothed, label="tailbeat corr (r, smoothed)", linewidth=1.0)
        ax2.set_ylabel("r (tailbeat)")
        ax2.set_ylim(-1.0, 1.0)
        ax2.grid(True, alpha=0.3)
        ax2r = ax2.twinx()
        ax2r.plot(centers, angle_smoothed, label="heading diff (smoothed)", linewidth=1.0, alpha=0.7)
        ax2r.set_ylabel("heading diff (deg)")

        ax3 = axes[2]
        ax3.plot(centers, corr_smoothed, label="tailbeat corr (r, smoothed)", linewidth=1.0)
        ax3.set_ylabel("r (tailbeat)")
        ax3.set_ylim(-1.0, 1.0)
        ax3.grid(True, alpha=0.3)
        ax3r = ax3.twinx()
        ax3r.plot(centers, speed_smoothed, label="speed dispersion (smoothed)", linewidth=1.0, alpha=0.7)
        ax3r.set_ylabel("10-frame speed dispersion (px^2)")
        ax3.set_xlabel("frame (center of window)")

        fig.tight_layout()
        out_ts = output_dir / f"overview_timeseries_{dataset_name}.png"
        fig.savefig(out_ts, dpi=300)
        plt.close(fig)
        print(f"[INFO] saved: {out_ts}")

    # ----- 8) 代表ウィンドウ tailbeat 波形（既存） -----
    categories = ["high", "normal", "minus"]

    for group_label in labels_all:
        wins = group_windows[group_label]
        if not wins:
            print(f"[INFO] {group_label}: ウィンドウがないため代表プロットは作成しません。")
            continue

        high_candidates = [w for w in wins if w["corr_raw"] >= POS_THR]
        high_win = max(high_candidates, key=lambda w: w["corr_raw"]) if high_candidates else None

        normal_candidates = [w for w in wins if (w["corr_raw"] > NEG_THR) and (w["corr_raw"] < POS_THR)]
        normal_win = min(normal_candidates, key=lambda w: abs(w["corr_raw"])) if normal_candidates else None

        minus_candidates = [w for w in wins if w["corr_raw"] <= NEG_THR]
        minus_win = min(minus_candidates, key=lambda w: w["corr_raw"]) if minus_candidates else None

        rep_dict = {"high": high_win, "normal": normal_win, "minus": minus_win}

        for cat in categories:
            winfo = rep_dict[cat]
            if winfo is None:
                print(f"[INFO] {group_label}: {cat} カテゴリの代表ウィンドウなし。")
                continue

            dataset_name = winfo["dataset"]
            win_idx      = winfo["win_idx"]
            corr_raw_val = winfo["corr_raw"]
            corr_abs_val = winfo["corr_abs"]

            if dataset_name not in dataset_to_record:
                print(f"[WARN] dataset {dataset_name} が dataset_to_record に見つかりません。")
                continue

            rec_ds = dataset_to_record[dataset_name]
            tb0_raw = rec_ds["tb0_raw"]
            tb1_raw = rec_ds["tb1_raw"]
            tb0_bp  = rec_ds["tb0_bp"]
            tb1_bp  = rec_ds["tb1_bp"]
            frames  = rec_ds["frames"]
            N = len(tb0_raw)

            starts = np.arange(0, N - WIN + 1, STEP)
            if win_idx >= len(starts):
                print(f"[WARN] {dataset_name} win_idx={win_idx} が starts 長={len(starts)} を超えています。")
                continue
            s_idx = starts[win_idx]
            e_idx = s_idx + WIN

            seg0_raw = tb0_raw[s_idx:e_idx]
            seg1_raw = tb1_raw[s_idx:e_idx]
            seg0_bp  = tb0_bp[s_idx:e_idx]
            seg1_bp  = tb1_bp[s_idx:e_idx]

            frame_start = int(frames[s_idx])
            frame_end   = int(frames[e_idx-1])

            x = np.arange(WIN)

            fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
            title = (
                f"{group_label} | {cat} | r={corr_raw_val:.3f}, |r|={corr_abs_val:.3f} "
                f"(dataset={dataset_name}, window_index={win_idx}, "
                f"frames={frame_start}-{frame_end})"
            )

            ax1.plot(x, seg0_raw, label="track_id=0 (raw)")
            ax1.plot(x, seg1_raw, label="track_id=1 (raw)")
            ax1.set_ylabel("Tailbeat (raw)")
            ax1.set_title(title)
            ax1.legend()
            text_str = (
                f"{group_label}, {cat}, r={corr_raw_val:.3f}, |r|={corr_abs_val:.3f}\n"
                f"frames {frame_start}-{frame_end}"
            )
            ax1.text(
                0.01, 0.95, text_str,
                transform=ax1.transAxes,
                ha="left", va="top",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
            )

            ax2.plot(x, seg0_bp, label="track_id=0 (band-pass)")
            ax2.plot(x, seg1_bp, label="track_id=1 (band-pass)")
            ax2.set_xlabel(f"Window sample (0–{WIN-1})")
            ax2.set_ylabel("Tailbeat (band-pass)")
            ax2.legend()

            fig.tight_layout()
            out_example = output_dir / f"tailbeat_example_{group_label}_{cat}.png"
            fig.savefig(out_example, dpi=300)
            plt.close(fig)
            print(f"[INFO] saved: {out_example}")


if __name__ == "__main__":
    main()
