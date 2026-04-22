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

★相関係数 r（符号付き）を内部・出力ともに用いる。

★閾値 thr は
  - カウント / 割合 CSV の under/over 分け
  - B_u/B_o などのラベリング
  にのみ使い，図のヒストグラムや時系列には適用しない。

★新規追加：
  - 「10 frame のトラベル距離」を速度とみなした 2個体平均速度を
    window 平均した指標（mean_speed10）を計算。
  - その分布について、B / R / W / ALL のヒストグラム（縦軸 Fraction）
  - B / R / W のオーバーレイ線図（縦軸 Fraction）を出力。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ========== ユーザ設定 ==========

INPUT_DIR  = r"data_fixed_id"                        # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"sync_corr_out_multi_step50_somoose1_hist_400_sp"   # 出力先

# カラム名
THEME     = "tailbeat"  # 相関を取る変数（このスクリプト内で新たに作る）
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# パラメータ（窓など）
WIN       = 50          # ウィンドウサイズ [frame]
STEP      = 50          # ステップサイズ [frame]
FPS       = 30.0        # frame/sec

# tailbeat 用バンドパスフィルタ（Hz）
BP_LO_HZ  = 1.0         # 下限周波数
BP_HI_HZ  = 5.0         # 上限周波数

POS_THR   = 0.2         # In-phase 閾値
NEG_THR   = -0.2        # Anti-phase 閾値（= -POS_THR）

# 距離 outlier 閾値モード（※ウィンドウの除外には使わない）
OUTLIER_MODE = "manual"        # "percentile" または "manual"

# OUTLIER_MODE = "percentile" のときのみ使用
DIST_OUTLIER_PERCENTILE = 60.0

# OUTLIER_MODE = "manual" のときのみ使用
MANUAL_DIST_THRESHOLD_PIXELS = 400.0

# 時系列プロット用スムージング窓長（ウィンドウ数）
SMOOTH_WIN = 1  # ここを変更すればスムージングの幅を調整可能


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
    """
    x, y: 1次元時系列
    win: ウィンドウサイズ
    step: ステップサイズ
    -> corr: 各ウィンドウの相関係数配列（符号付き）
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
    符号付き corr を用いて In / Anti / Non-corr を判定。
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
    """
    kp3 -> kp0 のベクトル角度を heading [rad] として算出
    """
    x0 = df[KP0_X_COL].to_numpy(dtype=float)
    y0 = df[KP0_Y_COL].to_numpy(dtype=float)
    x3 = df[KP3_X_COL].to_numpy(dtype=float)
    y3 = df[KP3_Y_COL].to_numpy(dtype=float)

    dx = x0 - x3
    dy = y0 - y3
    heading = np.arctan2(dy, dx)
    return heading


def compute_heading_angle_series(heading0, heading1):
    """
    各フレームで 2 個体の heading(kp3→kp0) のなす角度 [deg] を計算（0〜180度）

      Δθ = heading0 - heading1 を [-π, π] に wrap して |Δθ| を度に変換
    """
    heading0 = np.asarray(heading0)
    heading1 = np.asarray(heading1)

    dtheta = heading0 - heading1
    dtheta = (dtheta + np.pi) % (2 * np.pi) - np.pi   # [-π, π] に wrap

    angle_deg = np.degrees(np.abs(dtheta))  # 0〜180
    return angle_deg


def compute_window_mean_distances(x0, y0, x1, y1, win=50, step=50):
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


def compute_window_mean_speed_kp3(x0, y0, x1, y1, win=50, step=50, interval=10):
    """
    kp3 座標から「10フレームごとの移動距離」を速度とみなし、

      speed0(t) = |pos0(t+interval) - pos0(t)|
      speed1(t) = |pos1(t+interval) - pos1(t)|

    として、各 t で 2個体の平均速度からの分散（=速度のズレ）を計算:

      m(t) = (speed0(t) + speed1(t)) / 2
      disp(t) = ((speed0(t) - m(t))**2 + (speed1(t) - m(t))**2) / 2

    さらに各 window 内で disp(t) の平均をとったものを
    「速度ズレ指標」として返す。

    値が大きいほど 2個体の速度が揃っていない（ズレている）ことを意味する。
    """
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
        # 個体ごとの 10フレーム速度（距離）
        dx0 = x0[t0 + interval] - x0[t0]
        dy0 = y0[t0 + interval] - y0[t0]
        dx1 = x1[t0 + interval] - x1[t0]
        dy1 = y1[t0 + interval] - y1[t0]

        speed0 = np.sqrt(dx0**2 + dy0**2)
        speed1 = np.sqrt(dx1**2 + dy1**2)

        speeds_pair = np.vstack([speed0, speed1])  # (2, M)
        if speeds_pair.size == 0:
            continue

        mean_speed = np.nanmean(speeds_pair, axis=0)              # (M,)
        disp = np.nanmean((speeds_pair - mean_speed)**2, axis=0)  # (M,)
        if disp.size == 0:
            continue
        mean_speeds[i] = np.nanmean(disp)

    return mean_speeds, starts


def compute_window_mean_pair_speed_kp3(x0, y0, x1, y1, win=50, step=50, interval=10):
    """
    新規追加：
    「10フレームごとのトラベル距離」を速度とみなし、

      speed0(t) = |pos0(t+interval) - pos0(t)|
      speed1(t) = |pos1(t+interval) - pos1(t)|

    として、各 t で 2個体の平均速度:

      m(t) = (speed0(t) + speed1(t)) / 2

    を求め、各 window 内で m(t) の平均を取ったものを返す。
    これを「window 平均の 2個体平均速度」として利用する。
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
        dx0 = x0[t0 + interval] - x0[t0]
        dy0 = y0[t0 + interval] - y0[t0]
        dx1 = x1[t0 + interval] - x1[t0]
        dy1 = y1[t0 + interval] - y1[t0]

        speed0 = np.sqrt(dx0**2 + dy0**2)
        speed1 = np.sqrt(dx1**2 + dy1**2)

        mean_speed = (speed0 + speed1) / 2.0  # 各 t の2個体平均
        if mean_speed.size == 0:
            continue
        mean_pair_speeds[i] = np.nanmean(mean_speed)

    return mean_pair_speeds, starts


def normalize_frame_column(df):
    """
    df['frame'] から必ず「数値フレーム列」を作る。
    例: 0,1,2... / "123" / "frame_000123" など。
    """
    if "frame" not in df.columns:
        return np.arange(len(df), dtype=int)

    s = df["frame"]

    if np.issubdtype(s.dtype, np.number):
        arr = s.to_numpy(dtype=float)
    else:
        # 1) 数値文字列ならそのまま
        s_num = pd.to_numeric(s, errors="coerce")
        if s_num.notna().all():
            arr = s_num.to_numpy(dtype=float)
        else:
            # 2) "frame_000123" などから数字だけ抜き出す
            s_str = s.astype(str)
            s_digits = s_str.str.extract(r"(\d+)")[0]
            s_num2 = pd.to_numeric(s_digits, errors="coerce")
            if s_num2.notna().all():
                arr = s_num2.to_numpy(dtype=float)
            else:
                # 3) 最悪の場合は単なるインデックスを使う
                arr = np.arange(len(df), dtype=float)

    return arr.astype(int)


def smooth3(x, win=SMOOTH_WIN):
    """
    移動平均によるスムージング。
    win: スムージングに使う窓長（デフォルトは SMOOTH_WIN）

    np.convolve(..., mode="same") で全点を平滑化する。
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()

    win = int(win)
    if win <= 1:
        # win=1 ならスムージングなし
        return x.copy()
    if win > x.size:
        win = x.size

    kernel = np.ones(win, dtype=float) / float(win)
    y = np.convolve(x, kernel, mode="same")
    return y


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

    # 1パス目: 各 CSV の中間結果を保存 & 分布用データを集める
    records = []
    all_dists        = []   # 全ウィンドウ距離
    all_angles       = []   # 全ウィンドウ角度差
    all_speeds_disp  = []   # 速度ズレ指標（既存）
    all_speeds_mean  = []   # ★新規: 2個体平均速度のウィンドウ平均

    for csv_path in csv_files:
        print(f"[INFO] (pass1) processing: {csv_path.name}")
        df = pd.read_csv(csv_path)

        if "track_id" not in df.columns:
            print(f"  [SKIP] track_id カラムがありません: {csv_path.name}")
            continue

        # 数値フレーム列を作成
        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        # track 0 / 1 で分けて frame_num でアライン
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

        N = len(common_frames)
        frames = common_frames.astype(int)

        # 必要カラムチェック
        required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        for col in required_cols:
            if col not in df0.columns or col not in df1.columns:
                print(f"  [SKIP] 必要カラム {col} が不足: {csv_path.name}")
                break
        else:
            # tailbeat を計算（raw）
            df0[THEME] = compute_tailbeat_from_df(df0)
            df1[THEME] = compute_tailbeat_from_df(df1)

            x_raw = df0[THEME].to_numpy(dtype=float)
            y_raw = df1[THEME].to_numpy(dtype=float)

            # heading 差 [deg] のフレーム系列
            h0 = compute_heading_series(df0)
            h1 = compute_heading_series(df1)
            angle_frame = compute_heading_angle_series(h0, h1)

            # band-pass（相関用）
            x_bp = bandpass(x_raw, lo_hz=BP_LO_HZ, hi_hz=BP_HI_HZ, fs=FPS)
            y_bp = bandpass(y_raw, lo_hz=BP_LO_HZ, hi_hz=BP_HI_HZ, fs=FPS)

            corr_raw, starts_idx = crosscorr_no_lag(x_bp, y_bp, win=WIN, step=STEP)
            if len(corr_raw) == 0:
                print(f"  [SKIP] 有効なウィンドウがありません: {csv_path.name}")
                continue

            # 各窓の平均 heading 差 [deg]
            starts_idx = np.asarray(starts_idx, dtype=int)
            win_angle = np.zeros(len(starts_idx), dtype=float)
            for i, s_idx in enumerate(starts_idx):
                seg = angle_frame[s_idx : s_idx + WIN]
                win_angle[i] = np.nanmean(seg)

            # 状態判定は符号付き corr_raw を用いる
            states = classify_sync_state(corr_raw, pos=POS_THR, neg=NEG_THR)

            # kp3 の距離（frame アライン済み）
            x0 = df0[KP3_X_COL].to_numpy(dtype=float)
            y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
            x1 = df1[KP3_X_COL].to_numpy(dtype=float)
            y1 = df1[KP3_Y_COL].to_numpy(dtype=float)
            mean_dists, _ = compute_window_mean_distances(
                x0, y0, x1, y1, win=WIN, step=STEP
            )

            # 速度ズレ指標（10フレーム当たり速度の分散のウィンドウ平均）
            win_speed10_disp, _ = compute_window_mean_speed_kp3(
                x0, y0, x1, y1, win=WIN, step=STEP, interval=10
            )

            # ★新規: 2個体平均速度（10frameトラベル距離）のウィンドウ平均
            win_speed10_mean, _ = compute_window_mean_pair_speed_kp3(
                x0, y0, x1, y1, win=WIN, step=STEP, interval=10
            )

            # 長さそろえ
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
            group = detect_group_from_name(stem)
            if group is None:
                group = "Unknown"

            records.append({
                "dataset": dataset_name,
                "group": group,
                "corr_raw": corr_raw,   # 符号付き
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

            # 分布用（閾値なし、全ウィンドウ）
            all_dists.extend(mean_dists.tolist())
            all_angles.extend(win_angle.tolist())
            all_speeds_disp.extend(win_speed10_disp.tolist())
            all_speeds_mean.extend(win_speed10_mean.tolist())

    if not records:
        print("[WARN] 有効なデータが 1つもありませんでした。")
        return

    # ---------- 新規: 閾値なし・全ウィンドウの分布可視化 ----------

    def plot_global_hist(values, xlabel, filename):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            print(f"[WARN] {xlabel}: 有効な値がありません。ヒストグラムは作成しません。")
            return
        vmin, vmax = float(v.min()), float(v.max())
        if vmin == vmax:
            print(f"[WARN] {xlabel}: min==max なのでヒストグラムをスキップします。")
            return
        bins = np.linspace(vmin, vmax, 101)
        hist, edges = np.histogram(v, bins=bins)
        total = hist.sum()
        if total == 0:
            print(f"[WARN] {xlabel}: ヒストグラムが全0です。スキップします。")
            return
        frac = hist / total
        centers = (edges[:-1] + edges[1:]) / 2.0

        plt.figure(figsize=(8, 5))
        plt.bar(centers, frac, width=(edges[1] - edges[0]), align="center")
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
    # ★新規: 2個体平均速度の全体ヒストグラム
    plot_global_hist(all_speeds_mean,
                     "Mean 10-frame pair speed of kp3 (pixels per 10 frames)",
                     "global_hist_speed10mean_allwindows.png")

    # ---------- 距離 outlier 閾値（※ラベル分け用のみ） ----------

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

    # 2パス目: 集計
    corr_dict = {}       # dataset ごとの corr_raw（出力用；距離閾値以下のウィンドウのみ）
    dataset_info = {}
    # ヒストグラム用（距離閾値は適用しない：finite なもの全部）
    group_dists      = {"B": [], "R": [], "W": [], "ALL": []}
    group_angles2    = {"B": [], "R": [], "W": [], "ALL": []}  # 角度分布用
    group_speed_mean = {"B": [], "R": [], "W": [], "ALL": []}  # ★新規: 2個体平均速度

    labels_all = ["B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    corr_groups  = {k: [] for k in labels_all}   # 各 group_label ごとの r
    angle_groups = {k: [] for k in labels_all}   # 各 group_label ごとの angle
    group_windows = {k: [] for k in labels_all}  # 代表ウィンドウ選択用

    for rec in records:
        dataset_name = rec["dataset"]
        group        = rec["group"]
        corr_raw     = np.asarray(rec["corr_raw"], dtype=float)
        states       = np.asarray(rec["states"])
        mean_dists   = np.asarray(rec["mean_dists"], dtype=float)
        angles       = np.asarray(rec["angle_deg"], dtype=float)
        speed_mean   = np.asarray(rec["speed10_mean"], dtype=float)

        # ---------- (A) ヒストグラム用: 距離・角度・速度（mean） ----------
        allfinite_mask   = np.isfinite(mean_dists)
        dists_allfinite  = mean_dists[allfinite_mask]
        angles_allfinite = angles[allfinite_mask]

        # 速度は速度の finite だけを利用
        speeds_allfinite = speed_mean[np.isfinite(speed_mean)]

        if group in group_dists:
            group_dists[group].extend(dists_allfinite.tolist())
            group_angles2[group].extend(angles_allfinite.tolist())
            group_speed_mean[group].extend(speeds_allfinite.tolist())
        group_dists["ALL"].extend(dists_allfinite.tolist())
        group_angles2["ALL"].extend(angles_allfinite.tolist())
        group_speed_mean["ALL"].extend(speeds_allfinite.tolist())

        # ---------- (B) カウント & corr_windows_wide 用: 距離閾値 thr を適用 ----------
        # under: 距離が finite かつ閾値以下
        under_mask = allfinite_mask & (mean_dists <= thr)
        # over: 距離が finite かつ閾値より大きい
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

        # corr_windows_wide_filtered_signed.csv 用：距離閾値以下のみ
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

        # ---------- (C) B_u / B_o / ... への登録（ラベル目的；ここも thr を利用） ----------
        if group in ["B", "R", "W"]:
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
                corr_groups[group_label].append(corr_raw_val)  # r（符号付き）
                angle_groups[group_label].append(angle_val)
                group_windows[group_label].append({
                    "corr_raw": corr_raw_val,
                    "corr_abs": corr_abs_val,
                    "dataset": dataset_name,
                    "win_idx": idx,
                })

    # 1) window × dataset wide CSV（r；under のみ）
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

    # 2) dataset ごとの状態カウント CSV（under / over 両方）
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

    # 3) group ごとの合計カウント CSV
    group_rows = []
    for group in ["B", "R", "W"]:
        mask = df_state_dataset["group"] == group
        if not mask.any():
            continue
        sub = df_state_dataset[mask]

        # under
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

        # over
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

    # 4) 平均距離の分布（ヒストグラム；全ウィンドウ）

    if not group_dists["ALL"]:
        print("[WARN] 距離データが空です。ヒストグラムは作成しません。")
    else:
        global_max = max(np.max(v) for v in group_dists.values() if len(v) > 0)
        bins = np.linspace(0, global_max, 101)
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
                f"(all windows; no distance outlier removal)"
            )
            plt.tight_layout()
            out_path = output_dir / filename
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if len(group_dists[g]) == 0:
                continue
            plot_hist_for_group(g, group_dists[g], f"dist_hist_{g}.png")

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
            "(all windows; no distance outlier removal)"
        )
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "dist_hist_groups_overlay.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")

    # 4') heading diff の分布（ヒストグラム；全ウィンドウ, B/R/W/ALL）

    if not group_angles2["ALL"]:
        print("[WARN] 角度データが空です。ヒストグラムは作成しません。")
    else:
        global_max_angle = max(np.max(v) for v in group_angles2.values() if len(v) > 0)
        # 0〜180deg の範囲に収まるはずだが、念のため max をとる
        upper = max(180.0, float(global_max_angle))
        angle_bins = np.linspace(0.0, upper, 101)
        angle_centers = (angle_bins[:-1] + angle_bins[1:]) / 2.0

        def plot_angle_hist_for_group(group_name, angles, filename):
            angles = np.asarray(angles, dtype=float)
            if len(angles) == 0:
                print(f"[WARN] group {group_name}: 角度データなし。図は作りません。")
                return
            hist, _ = np.histogram(angles, bins=angle_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist, dtype=float)

            plt.figure(figsize=(8, 5))
            plt.bar(angle_centers, ratios, width=(angle_bins[1] - angle_bins[0]), align="center")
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
            if len(group_angles2[g]) == 0:
                continue
            plot_angle_hist_for_group(g, group_angles2[g], f"angle_hist_{g}.png")

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}

        for g in ["B", "R", "W"]:
            if len(group_angles2[g]) == 0:
                continue
            vals = np.asarray(group_angles2[g], dtype=float)
            hist, _ = np.histogram(vals, bins=angle_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist, dtype=float)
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

    # 4'') ★新規: window 平均 2個体平均速度の分布（B/R/W/ALL）

    if not group_speed_mean["ALL"]:
        print("[WARN] 平均速度データが空です。ヒストグラムは作成しません。")
    else:
        global_max_speed = max(np.max(v) for v in group_speed_mean.values() if len(v) > 0)
        speed_bins = np.linspace(0.0, global_max_speed, 101)
        speed_centers = (speed_bins[:-1] + speed_bins[1:]) / 2.0

        def plot_speed_hist_for_group(group_name, speeds, filename):
            speeds = np.asarray(speeds, dtype=float)
            if len(speeds) == 0:
                print(f"[WARN] group {group_name}: 平均速度データなし。図は作りません。")
                return
            hist, _ = np.histogram(speeds, bins=speed_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist, dtype=float)

            plt.figure(figsize=(8, 5))
            plt.bar(speed_centers, ratios, width=(speed_bins[1] - speed_bins[0]), align="center")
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

        # 各グループごと 1枚
        for g in ["B", "R", "W", "ALL"]:
            if len(group_speed_mean[g]) == 0:
                continue
            plot_speed_hist_for_group(g, group_speed_mean[g], f"speed_mean_hist_{g}.png")

        # B/R/W オーバーレイ（線描画）
        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if len(group_speed_mean[g]) == 0:
                continue
            vals = np.asarray(group_speed_mean[g], dtype=float)
            hist, _ = np.histogram(vals, bins=speed_bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist, dtype=float)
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

    # 4''') tailbeat 相関係数 r のヒストグラム（-1〜1, 100 bin）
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

    # (a) 各 group_label (B_u, B_o, ...) ごとに1枚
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

    # (b) 条件ペアごと (B_u vs B_o, R_u vs R_o, W_u vs W_o)
    colors = {"B": "blue", "R": "red", "W": "gray"}
    pair_specs = [
        ("B", "B_u", "B_o"),
        ("R", "R_u", "R_o"),
        ("W", "W_u", "W_o"),
    ]

    for base, u_lbl, o_lbl in pair_specs:
        frac_u = compute_corr_hist(corr_groups[u_lbl])
        frac_o = compute_corr_hist(corr_groups[o_lbl])
        if frac_u is None and frac_o is None:
            print(f"[WARN] corr pair hist: {u_lbl}, {o_lbl} have no valid data.")
            continue

        plt.figure(figsize=(8, 5))
        col = colors.get(base, "black")
        if frac_u is not None:
            plt.plot(corr_centers, frac_u, linestyle="-", linewidth=2,
                     color=col, label=f"{u_lbl} (under)")
        if frac_o is not None:
            plt.plot(corr_centers, frac_o, linestyle="--", linewidth=2,
                     color=col, label=f"{o_lbl} (over)")

        plt.xlabel("Tailbeat correlation r")
        plt.ylabel("Fraction of windows")
        plt.title(f"Tailbeat correlation distribution (pair: {base}_u vs {base}_o)")
        plt.legend()
        plt.tight_layout()
        out_path = output_dir / f"corr_hist_pair_{base}_u_o.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    # (c) under (B_u, R_u, W_u) のオーバーレイ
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

    # (d) over (B_o, R_o, W_o) のオーバーレイ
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

    # 5) 相関係数のヴァイオリン＋ドット図 & CSV（r）

    plot_labels = [lbl for lbl in labels_all if len(corr_groups[lbl]) > 0]
    if plot_labels:
        data = [np.asarray(corr_groups[lbl], dtype=float) for lbl in plot_labels]
        positions = np.arange(1, len(plot_labels) + 1)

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

    # 6) 角度差 vs 相関係数 r 散布図（B_u, B_o, ...）＋線形近似＆相関係数

    summary_rows = []
    for group_label in labels_all:
        angles = np.asarray(angle_groups[group_label], dtype=float)
        corrs  = np.asarray(corr_groups[group_label], dtype=float)  # 符号付き r

        mask = np.isfinite(angles) & np.isfinite(corrs)
        angles = angles[mask]
        corrs  = corrs[mask]

        if len(angles) < 2:
            print(f"[INFO] {group_label}: 有効な (angle, corr) ペアが少ないため散布図をスキップします。")
            continue

        # 線形近似: r = slope * angle + intercept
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

    # 7) 各 CSV ごとの「全ウィンドウ」時系列オーバーレイ
    #    tailbeat 相関 (左軸) + 距離 / 角度 / 速度ズレ (右軸)
    #    ※ここは既存どおり「速度ズレ指標 speed10_disp」を使用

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

        # 念のため長さを合わせる
        L = min(len(starts), len(corr_raw), len(mean_dists), len(angles), len(speed10_disp))
        starts = starts[:L]
        corr_raw = corr_raw[:L]
        mean_dists = mean_dists[:L]
        angles = angles[:L]
        speed10_disp = speed10_disp[:L]

        # スムージング（プロット用）※窓長は SMOOTH_WIN
        corr_smoothed   = smooth3(corr_raw,       win=SMOOTH_WIN)
        dist_smoothed   = smooth3(mean_dists,     win=SMOOTH_WIN)
        angle_smoothed  = smooth3(angles,         win=SMOOTH_WIN)
        speed_smoothed  = smooth3(speed10_disp,   win=SMOOTH_WIN)

        # 窓中心フレームを横軸にする
        centers = []
        for s in starts:
            c_idx = s + WIN // 2
            if c_idx >= len(frames):
                centers.append(frames[-1])
            else:
                centers.append(frames[c_idx])
        centers = np.asarray(centers, dtype=int)

        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))

        # 1段目: tailbeat corr & distance
        ax1 = axes[0]
        ax1.plot(centers, corr_smoothed, label="tailbeat corr (r, smoothed)", linewidth=1.0)
        ax1.set_ylabel("r (tailbeat)")
        ax1.set_ylim(-1.0, 1.0)
        ax1.grid(True, alpha=0.3)
        ax1r = ax1.twinx()
        ax1r.plot(centers, dist_smoothed, label="distance (smoothed)", linewidth=1.0, alpha=0.7)
        ax1r.set_ylabel("distance (pixels)")
        ax1.set_title(f"Window-wise indicators (dataset={dataset_name})")

        # 2段目: tailbeat corr & angle
        ax2 = axes[1]
        ax2.plot(centers, corr_smoothed, label="tailbeat corr (r, smoothed)", linewidth=1.0)
        ax2.set_ylabel("r (tailbeat)")
        ax2.set_ylim(-1.0, 1.0)
        ax2.grid(True, alpha=0.3)
        ax2r = ax2.twinx()
        ax2r.plot(centers, angle_smoothed, label="heading diff (smoothed)", linewidth=1.0, alpha=0.7)
        ax2r.set_ylabel("heading diff (deg)")

        # 3段目: tailbeat corr & speed dispersion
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

    # 8) 代表ウィンドウの tailbeat 波形プロット（raw & bandpass）
    #    代表ウィンドウ選択は corr_raw の符号込み。
    #    タイトルには r と |r| の両方を表示。

    categories = ["high", "normal", "minus"]

    for group_label in labels_all:
        wins = group_windows[group_label]
        if not wins:
            print(f"[INFO] {group_label}: ウィンドウがないため代表プロットは作成しません。")
            continue

        # high: corr_raw >= POS_THR
        high_candidates = [w for w in wins if w["corr_raw"] >= POS_THR]
        high_win = max(high_candidates, key=lambda w: w["corr_raw"]) if high_candidates else None

        # normal: NEG_THR < corr_raw < POS_THR（絶対値が低い）
        normal_candidates = [w for w in wins if (w["corr_raw"] > NEG_THR) and (w["corr_raw"] < POS_THR)]
        normal_win = min(normal_candidates, key=lambda w: abs(w["corr_raw"])) if normal_candidates else None

        # minus: corr_raw <= NEG_THR（強い負の相関）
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
            frame_end   = int(frames[e_idx - 1])

            x = np.arange(WIN)  # 0〜WIN-1 のサンプル番号

            fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

            title = (
                f"{group_label} | {cat} | r={corr_raw_val:.3f}, |r|={corr_abs_val:.3f} "
                f"(dataset={dataset_name}, window_index={win_idx}, "
                f"frames={frame_start}-{frame_end})"
            )

            # 上段：raw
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

            # 下段：band-pass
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
