#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
フォルダ内のすべての 2匹 tailbeat CSV（pose clean_all_fixedid 形式）について、

- track_id 0 & 1 の tailbeat を WIN frame 窓で相関 (lag=0)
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
- 各ウィンドウの相関係数を B_u, B_o, R_u, R_o, W_u, W_o の6グループに分けて
  ヴァイオリン＋ドットプロット & CSV 出力
- 各グループごとに「相関係数が高い / 普通 / マイナス」の代表ウィンドウを
  1つずつ選び，そのウィンドウ内の 2個体 tailbeat（バンドパス前＆後）を
  上下2段の図として PNG 出力する。
  （図のタイトルに window の開始・終了フレーム番号を表示）

- さらに，各ウィンドウについて
    「window 平均の heading 差 [deg]」 vs 「tailbeat 相関係数」
  を B_u, B_o, R_u, R_o, W_u, W_o の各グループごとに散布図として出力。
  その際，線形近似直線を描画し，ピアソン相関係数 r を算出して図中に表示，
  まとめ CSV も保存する。

- 本修正版ではさらに，
    * window 平均 heading 差 [deg] <= ALPHA_THR_DEG
    * window 平均距離 <= thr（グローバル距離閾値）
  を満たすウィンドウのみを「解析対象」として用いる（★速度の閾値は使わない）。
  そのうえで，距離＋向き条件を満たすすべてのウィンドウについて，
  グループごとに「速度相関 vs tailbeat 相関」の散布図を出力する。

前提:
- CSV は YOLO pose *_all_fixedid 形式:
    frame, id, track_id,
    kp0_x, kp0_y, kp0_c, ..., kp5_x, kp5_y, kp5_c
- tailbeat はこのスクリプト内で
    「体軸 kp3→kp0 に対する kp5 の符号付き横偏位」 (band-pass フィルタ前後)
  として計算する。
- heading は kp3->kp0 のベクトル角度 [rad] をこのスクリプト内で算出する。
- track_id は 0,1 に統一済み（fix_ids スクリプトの出力）
- ファイル名には B-, R-, W- のいずれかが含まれており，
  それがグループ(B/R/W)を表す。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ========== ユーザ設定 ==========

INPUT_DIR  = r"data_fixed_id"                        # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"thresh\sync_corr_out_1000_win50_step50_band_plot_20_0.6_T-S"   # 出力先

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
BP_HI_HZ  = 6.0         # 上限周波数

POS_THR   = 0.2         # In-phase 閾値
NEG_THR   = -0.2        # Anti-phase 閾値（= -POS_THR）

# 距離 outlier 閾値モード
OUTLIER_MODE = "manual"        # "percentile" または "manual"

# OUTLIER_MODE = "percentile" のときのみ使用
DIST_OUTLIER_PERCENTILE = 60.0

# OUTLIER_MODE = "manual" のときのみ使用
MANUAL_DIST_THRESHOLD_PIXELS = 1000.0

# 向き・距離のフィルタ条件
ALPHA_THR_DEG   = 30.0   # window 平均 heading 差 [deg] の閾値
SPEED_CORR_THR  = 0.4    # ★今はフィルタには使わず、記録だけ（散布図の軸に使う）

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


def compute_window_speed_corr_from_kp3(x0, y0, x1, y1, win=50, step=50):
    """
    kp3 座標から速度スカラー列を作り，window ごとに速度の相関係数 r_s を計算する。
    速度は「1フレーム間の移動距離 [pixel/frame]」として定義。
    """
    x0 = np.asarray(x0, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    y1 = np.asarray(y1, dtype=float)

    N = len(x0)
    if N < win:
        return np.array([]), np.array([])

    # frame 間の移動量
    dx0 = np.diff(x0, prepend=np.nan)
    dy0 = np.diff(y0, prepend=np.nan)
    dx1 = np.diff(x1, prepend=np.nan)
    dy1 = np.diff(y1, prepend=np.nan)

    s0 = np.sqrt(dx0**2 + dy0**2)
    s1 = np.sqrt(dx1**2 + dy1**2)

    starts = np.arange(0, N - win + 1, step)
    rs = np.full(len(starts), np.nan, dtype=float)

    for i, s in enumerate(starts):
        seg0 = s0[s : s + win]
        seg1 = s1[s : s + win]

        mask = np.isfinite(seg0) & np.isfinite(seg1)
        if mask.sum() < 5:
            continue
        xs = seg0[mask]
        ys = seg1[mask]
        if np.std(xs) == 0 or np.std(ys) == 0:
            continue
        r_val = np.corrcoef(xs, ys)[0, 1]
        if np.isnan(r_val):
            continue
        rs[i] = r_val

    return rs, starts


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

    # 1パス目: 各 CSV の中間結果を保存 & 距離分布を集める
    records = []
    all_dists = []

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

            corr, starts_idx = crosscorr_no_lag(x_bp, y_bp, win=WIN, step=STEP)
            if len(corr) == 0:
                print(f"  [SKIP] 有効なウィンドウがありません: {csv_path.name}")
                continue

            # 各窓の平均 heading 差 [deg]
            starts_idx = np.asarray(starts_idx, dtype=int)
            win_angle = np.zeros(len(starts_idx), dtype=float)
            for i, s_idx in enumerate(starts_idx):
                seg = angle_frame[s_idx : s_idx + WIN]
                win_angle[i] = np.nanmean(seg)

            states = classify_sync_state(corr, pos=POS_THR, neg=NEG_THR)

            # kp3 の距離（frame アライン済み）
            x0 = df0[KP3_X_COL].to_numpy(dtype=float)
            y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
            x1 = df1[KP3_X_COL].to_numpy(dtype=float)
            y1 = df1[KP3_Y_COL].to_numpy(dtype=float)
            mean_dists, _ = compute_window_mean_distances(
                x0, y0, x1, y1, win=WIN, step=STEP
            )

            # 速度相関 r_s（kp3 移動量から）
            speed_corr, _ = compute_window_speed_corr_from_kp3(
                x0, y0, x1, y1, win=WIN, step=STEP
            )

            # 長さそろえ
            L = min(len(corr), len(mean_dists), len(win_angle), len(speed_corr))
            corr       = corr[:L]
            states     = states[:L]
            mean_dists = mean_dists[:L]
            win_angle  = win_angle[:L]
            speed_corr = speed_corr[:L]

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
                "angle_deg": win_angle,     # window 平均 heading 差
                "speed_corr": speed_corr,   # 速度系列の window 相関 r_s
                "tb0_raw": x_raw,
                "tb1_raw": y_raw,
                "tb0_bp": x_bp,
                "tb1_bp": y_bp,
                "frames": frames,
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
        f.write(f"ALPHA_THR_DEG = {ALPHA_THR_DEG}\n")
        f.write(f"SPEED_CORR_THR (unused for filter) = {SPEED_CORR_THR}\n")
    print(f"[INFO] saved: {threshold_txt}")

    dataset_to_record = {rec["dataset"]: rec for rec in records}

    # 2パス目: 集計
    corr_dict = {}
    dataset_info = {}
    group_dists = {"B": [], "R": [], "W": [], "ALL": []}

    labels_all = ["B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    corr_groups  = {k: [] for k in labels_all}
    angle_groups = {k: [] for k in labels_all}
    group_windows = {k: [] for k in labels_all}

    # ★ 速度 vs tailbeat 相関の散布図用（B/R/W 単位）
    speedcorr_groups = {"B": [], "R": [], "W": []}
    tailcorr_groups_for_speed = {"B": [], "R": [], "W": []}

    for rec in records:
        dataset_name = rec["dataset"]
        group = rec["group"]
        corr = rec["corr"]
        states = rec["states"]
        mean_dists = rec["mean_dists"]
        angles = rec["angle_deg"]
        spcorr = rec["speed_corr"]

        # 解析に用いるウィンドウの条件:
        #   mean_dists <= thr
        #   angles <= ALPHA_THR_DEG
        # ★速度相関の閾値はここでは使わない
        analysis_mask = (
            (mean_dists <= thr) &
            np.isfinite(angles) &
            (angles <= ALPHA_THR_DEG)
        )

        valid_mask   = analysis_mask
        outlier_mask = ~analysis_mask

        states_valid   = states[valid_mask]
        states_outlier = states[outlier_mask]
        corr_valid     = corr[valid_mask]
        dists_valid    = mean_dists[valid_mask]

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

        if n_win_valid > 0:
            corr_dict[dataset_name] = corr_valid
            if group in group_dists:
                group_dists[group].extend(dists_valid.tolist())
            group_dists["ALL"].extend(dists_valid.tolist())
        else:
            print(f"[INFO] dataset {dataset_name}: 条件を満たすウィンドウが 0")

        dataset_info[dataset_name] = {
            "group": group,
            "n_win": n_win_valid,
            "n_in": n_in_valid,
            "n_anti": n_anti_valid,
            "n_non": n_non_valid,
            "In_pct": in_pct_valid,
            "Anti_pct": anti_pct_valid,
            "Noncorr_pct": non_pct_valid,
            "out_n_win": n_win_out,
            "out_n_in": n_in_out,
            "out_n_anti": n_anti_out,
            "out_n_non": n_non_out,
            "out_In_pct": in_pct_out,
            "out_Anti_pct": anti_pct_out,
            "out_Noncorr_pct": non_pct_out,
        }

        # B_u / B_o / ... への登録（距離で u/o に分ける）
        if group in ["B", "R", "W"]:
            for idx, d in enumerate(mean_dists):
                suffix = "u" if d <= thr else "o"
                group_label = f"{group}_{suffix}"
                if group_label not in corr_groups:
                    continue

                # 解析条件（距離＋向き）を満たしていない window はスキップ
                if not analysis_mask[idx]:
                    continue

                corr_val  = float(corr[idx])
                angle_val = float(angles[idx])
                corr_groups[group_label].append(corr_val)
                angle_groups[group_label].append(angle_val)
                group_windows[group_label].append({
                    "corr": corr_val,
                    "dataset": dataset_name,
                    "win_idx": idx,
                })

        # ★速度 vs tailbeat 散布図用データの登録（距離＋向き条件のみ）
        if group in ["B", "R", "W"]:
            scatter_mask = (
                (mean_dists <= thr) &
                np.isfinite(angles) &
                (angles <= ALPHA_THR_DEG) &
                np.isfinite(spcorr)
            )
            if scatter_mask.any():
                speedcorr_groups[group].extend(spcorr[scatter_mask].tolist())
                tailcorr_groups_for_speed[group].extend(corr[scatter_mask].tolist())

    # 1) window × dataset wide CSV
    if corr_dict:
        max_len = max(len(v) for v in corr_dict.values())
        df_corr = pd.DataFrame(index=range(max_len))
        for dataset_name, corr_vals in corr_dict.items():
            s = pd.Series(corr_vals, index=range(len(corr_vals)), dtype=float)
            df_corr[dataset_name] = s
        df_corr.index.name = "window_index"
        out_corr_csv = output_dir / "corr_windows_wide_filtered.csv"
        df_corr.to_csv(out_corr_csv, float_format="%.6f")
        print(f"[INFO] saved: {out_corr_csv}")

    # 2) dataset ごとの状態カウント CSV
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

    # 4) 平均距離の分布（ヒストグラム；解析対象ウィンドウのみ）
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
                f"(filtered by angle <= {ALPHA_THR_DEG} deg)"
            )
            plt.tight_layout()
            out_path = output_dir / filename
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if len(group_dists[g]) == 0:
                continue
            plot_hist_for_group(g, group_dists[g], f"dist_hist_{g}_filtered.png")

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
            f"(filtered: angle <= {ALPHA_THR_DEG} deg)"
        )
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "dist_hist_groups_overlay_filtered.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")

    # 5) 相関係数のヴァイオリン＋ドット図 & CSV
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
        plt.ylabel("Correlation coefficient")
        plt.title(
            "Tailbeat correlation by distance group\n"
            f"(filtered: angle <= {ALPHA_THR_DEG} deg)"
        )
        plt.tight_layout()
        out_violin = output_dir / "corr_violin_under_over_groups.png"
        plt.savefig(out_violin, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_violin}")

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

    # 6) 角度差 vs 相関係数 散布図（B_u, B_o, ...）＋線形近似＆相関係数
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

        # 線形近似
        slope, intercept = np.polyfit(angles, corrs, 1)
        r = np.corrcoef(angles, corrs)[0, 1]

        x_line = np.linspace(0, 180, 200)
        y_line = slope * x_line + intercept

        plt.figure(figsize=(6, 5))
        plt.scatter(angles, corrs, s=12, alpha=0.5)
        plt.plot(x_line, y_line, linewidth=2)
        plt.xlabel("Mean heading difference in window [deg]")
        plt.ylabel("Tailbeat correlation (lag 0, band-pass)")
        plt.xlim(0, 180)
        plt.ylim(-1.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.title(
            f"Heading diff vs tailbeat corr ({group_label})\n"
            f"y = {slope:.3f} x + {intercept:.3f}, r = {r:.3f}, n = {len(angles)}"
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
            "pearson_r": r,
        })

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        out_summary_csv = output_dir / "theta_diff_vs_corr_linear_fit_summary.csv"
        df_summary.to_csv(out_summary_csv, index=False, float_format="%.6f")
        print(f"[INFO] saved: {out_summary_csv}")
    else:
        print("[WARN] 角度差 vs 相関係数の有効データがありません。")

    # ★ 6b) 速度相関 vs tailbeat 相関 散布図（B / R / W）
    for g in ["B", "R", "W"]:
        sp_list = np.asarray(speedcorr_groups[g], dtype=float)
        tb_list = np.asarray(tailcorr_groups_for_speed[g], dtype=float)

        mask = np.isfinite(sp_list) & np.isfinite(tb_list)
        sp_list = sp_list[mask]
        tb_list = tb_list[mask]

        if len(sp_list) < 2:
            print(f"[INFO] {g}: speed vs tailbeat corr 用の有効データが少ないため散布図をスキップします。")
            continue

        plt.figure(figsize=(6, 5))
        plt.scatter(sp_list, tb_list, s=12, alpha=0.5)
        plt.xlabel("Speed correlation r_s (kp3 speed)")
        plt.ylabel("Tailbeat correlation (lag 0, band-pass)")
        plt.xlim(-1.0, 1.0)
        plt.ylim(-1.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.title(
            f"Speed corr vs tailbeat corr (group = {g})\n"
            f"(filtered: dist <= {thr:.1f}px, angle <= {ALPHA_THR_DEG} deg)"
        )
        plt.tight_layout()
        out_scatter_speed = output_dir / f"speedcorr_vs_tailcorr_{g}.png"
        plt.savefig(out_scatter_speed, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_scatter_speed}")

    # 7) 代表ウィンドウの tailbeat 波形プロット（raw & bandpass）
    categories = ["high", "normal", "minus"]

    for group_label in labels_all:
        wins = group_windows[group_label]
        if not wins:
            print(f"[INFO] {group_label}: ウィンドウがないため代表プロットは作成しません。")
            continue

        high_candidates = [w for w in wins if w["corr"] >= POS_THR]
        high_win = max(high_candidates, key=lambda w: w["corr"]) if high_candidates else None

        normal_candidates = [w for w in wins if (w["corr"] > NEG_THR) and (w["corr"] < POS_THR)]
        normal_win = min(normal_candidates, key=lambda w: abs(w["corr"])) if normal_candidates else None

        minus_candidates = [w for w in wins if w["corr"] <= NEG_THR]
        minus_win = min(minus_candidates, key=lambda w: w["corr"]) if minus_candidates else None

        rep_dict = {"high": high_win, "normal": normal_win, "minus": minus_win}

        for cat in categories:
            winfo = rep_dict[cat]
            if winfo is None:
                print(f"[INFO] {group_label}: {cat} カテゴリの代表ウィンドウなし。")
                continue

            dataset_name = winfo["dataset"]
            win_idx      = winfo["win_idx"]
            corr_val     = winfo["corr"]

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
                f"{group_label} | {cat} | r={corr_val:.3f} "
                f"(dataset={dataset_name}, window_index={win_idx}, "
                f"frames={frame_start}-{frame_end})"
            )

            # 上段：raw
            ax1.plot(x, seg0_raw, label="track_id=0 (raw)")
            ax1.plot(x, seg1_raw, label="track_id=1 (raw)")
            ax1.set_ylabel("Tailbeat (raw)")
            ax1.set_title(title)
            ax1.legend()

            text_str = f"{group_label}, {cat}, r={corr_val:.3f}\nframes {frame_start}-{frame_end}"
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
            ax2.set_xlabel("Window sample (0–59)")
            ax2.set_ylabel("Tailbeat (band-pass)")
            ax2.legend()

            fig.tight_layout()
            out_example = output_dir / f"tailbeat_example_{group_label}_{cat}.png"
            fig.savefig(out_example, dpi=300)
            plt.close(fig)
            print(f"[INFO] saved: {out_example}")


if __name__ == "__main__":
    main()
