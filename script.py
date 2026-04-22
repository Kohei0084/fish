#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
指定フォルダ内の 2匹 tailbeat CSV（*_all_fixedid.csv）について、

- track_id 0 & 1 の tailbeat を WIN frame 窓で相関 (lag=0)
- 相関係数 > +POS_THR: In-phase, < NEG_THR: Anti-phase, それ以外: Non-corr

その上で，各ウィンドウについて
  - 平均 kp3 間距離（mean_dist, pixels）
  - 平均 heading 差（angle_deg, kp3→kp0 の向きの差）

を算出し，

  [フィルタ条件]
  - mean_dist <= DIST_THR_PIX
  - angle_deg <= ANGLE_THR_DEG

を両方満たすウィンドウだけを「選択ウィンドウ」とする。

出力:

1) データセットごとの同期状態カウント＆割合 (選択ウィンドウのみ)
   -> sync_counts_per_dataset_dist_angle_filtered.csv

2) グループ (B/R/W) ごとの同期状態カウント＆割合 (選択ウィンドウのみ)
   -> sync_counts_per_group_dist_angle_filtered.csv

3) 選択ウィンドウにおける tailbeat 相関係数のヴァイオリン + ドットプロット
   -> corr_violin_selected_by_group.png
   （B, R, W の3群）

4) 全ウィンドウ (フィルタなし) について
   - 横軸: mean_dist
   - 縦軸: angle_deg
   グループ別に色を変えた散布図
   -> dist_vs_angle_scatter_all_windows.png
   （距離・角度の分布とフィルタ領域を可視化）

5) すべてのウィンドウの情報をまとめた long CSV
   -> window_stats_all.csv

   各行 = 1 window
   - dataset, group, win_index, mean_dist, angle_deg, corr_r, state, selected(0/1)

※ INPUT_DIR / OUTPUT_DIR, DIST_THR_PIX, ANGLE_THR_DEG, POS_THR などは
   スクリプト先頭の「ユーザ設定」で変更してください。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ========== ユーザ設定 ==========

# 入力フォルダ: yolo_pose_track_*_all_fixedid.csv が入っている場所
INPUT_DIR  = r"data_fixed_id"

# 出力フォルダ
OUTPUT_DIR = r"output_dist_angle_filter"

# カラム名
THEME     = "tailbeat"  # このスクリプト内で計算して入れる列名
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# ウィンドウ関連
WIN       = 30        # window size [frame]
STEP      = 30        # step size [frame]
FPS       = 30.0      # frame/sec

# tailbeat 用バンドパスフィルタ（Hz）
BP_LO_HZ  = 0.3
BP_HI_HZ  = 6.0

# 同期状態判定用・相関係数の閾値
POS_THR   = 0.25      # r > POS_THR -> In-phase
NEG_THR   = -0.25     # r < NEG_THR -> Anti-phase

# フィルタ条件
DIST_THR_PIX   = 400.0   # mean_dist <= 400 pix
ANGLE_THR_DEG  = 30.0    # angle_deg <= 30 deg

# グループラベルに使う記号
STATE_LABELS = ["In", "Anti", "Non-corr"]


# ========== 基本関数 ==========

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
    2系列 x, y について、長さ win の窓を step ごとにずらしながら
    lag=0 の相関係数 r を計算する。
    Returns: corr (ndarray), starts (窓の開始 index の配列)
    """
    N = len(x)
    if N < win:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step, dtype=int)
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
    """
    相関係数列 corr に対して，同期状態ラベル ("In", "Anti", "Non-corr") を返す。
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
    ファイル名 stem から B / R / W グループを検出。
    例: "2-B-1", "yolo_pose_track_2-R-5_all_fixedid" など。
    """
    if "B-" in name:
        return "B"
    if "R-" in name:
        return "R"
    if "W-" in name:
        return "W"
    return "Unknown"


def extract_dataset_name(stem):
    """
    yolo_pose_track_2-B-1_all_fixedid のような stem から
    "2-B-1" の部分だけ取り出す。
    それ以外はそのまま stem を返す。
    """
    m = re.search(r"yolo_pose_track_(.+?)_all_fixedid", stem)
    if m:
        return m.group(1)
    return stem


def compute_tailbeat_from_df(df):
    """
    tailbeat = (body 軸に対する尾側の横偏位) を kp0,kp3,kp5 から算出。
    """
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
    kp3 -> kp0 の向きを heading (rad) で返す。
    """
    x0 = df[KP0_X_COL].to_numpy(dtype=float)
    y0 = df[KP0_Y_COL].to_numpy(dtype=float)
    x3 = df[KP3_X_COL].to_numpy(dtype=float)
    y3 = df[KP3_Y_COL].to_numpy(dtype=float)

    dx = x0 - x3
    dy = y0 - y3
    return np.arctan2(dy, dx)


def compute_heading_angle_series(heading0, heading1):
    """
    2系列の heading (rad) から，フレームごとの absolute heading 差 [deg] を算出。
    """
    heading0 = np.asarray(heading0)
    heading1 = np.asarray(heading1)
    dtheta = heading0 - heading1
    # [-pi, pi) に wrap
    dtheta = (dtheta + np.pi) % (2*np.pi) - np.pi
    angle_deg = np.degrees(np.abs(dtheta))
    return angle_deg


def compute_window_mean_distances(x0, y0, x1, y1, win=50, step=50):
    """
    kp3 座標から，window ごとの平均距離 (pixels) を算出。
    """
    N = len(x0)
    if N < win:
        return np.array([]), np.array([])

    starts = np.arange(0, N - win + 1, step, dtype=int)
    mean_dists = np.zeros(len(starts), dtype=float)

    for i, s in enumerate(starts):
        dx = x0[s:s+win] - x1[s:s+win]
        dy = y0[s:s+win] - y1[s:s+win]
        d = np.sqrt(dx**2 + dy**2)
        mean_dists[i] = np.nanmean(d)
    return mean_dists, starts


def normalize_frame_column(df):
    """
    frame カラムがない/おかしい場合に備えて，0,1,2,... の index を返す保険。
    """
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

    # window 情報をすべて貯めるリスト
    window_records = []

    # ---------- 各 CSV を1つずつ処理 ----------
    for csv_path in csv_files:
        print(f"[INFO] processing: {csv_path.name}")
        df = pd.read_csv(csv_path)

        if "track_id" not in df.columns:
            print(f"  [SKIP] track_id カラムがありません: {csv_path.name}")
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        df0_all = df[df["track_id"] == 0]
        df1_all = df[df["track_id"] == 1]
        if df0_all.empty or df1_all.empty:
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

        required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        for col in required_cols:
            if col not in df0.columns or col not in df1.columns:
                print(f"  [SKIP] 必要カラム {col} が不足: {csv_path.name}")
                break
        else:
            # tailbeat 計算
            df0[THEME] = compute_tailbeat_from_df(df0)
            df1[THEME] = compute_tailbeat_from_df(df1)

            x_raw = df0[THEME].to_numpy(dtype=float)
            y_raw = df1[THEME].to_numpy(dtype=float)

            # heading 差（フレームごと）
            h0 = compute_heading_series(df0)
            h1 = compute_heading_series(df1)
            angle_frame = compute_heading_angle_series(h0, h1)  # [deg]

            # band-pass tailbeat
            x_bp = bandpass(x_raw, BP_LO_HZ, BP_HI_HZ, FPS)
            y_bp = bandpass(y_raw, BP_LO_HZ, BP_HI_HZ, FPS)

            # window ごとの相関係数
            corr_raw, starts_idx = crosscorr_no_lag(x_bp, y_bp, WIN, STEP)
            if len(corr_raw) == 0:
                print(f"  [SKIP] 有効なウィンドウがありません: {csv_path.name}")
                continue

            starts_idx = np.asarray(starts_idx, dtype=int)

            # window ごとの mean heading 差
            win_angle = np.zeros(len(starts_idx), dtype=float)
            for i, s_idx in enumerate(starts_idx):
                seg = angle_frame[s_idx:s_idx+WIN]
                win_angle[i] = np.nanmean(seg)

            # window ごとの mean distance(kp3 間)
            x0 = df0[KP3_X_COL].to_numpy(dtype=float)
            y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
            x1 = df1[KP3_X_COL].to_numpy(dtype=float)
            y1 = df1[KP3_Y_COL].to_numpy(dtype=float)
            mean_dists, _ = compute_window_mean_distances(x0, y0, x1, y1, WIN, STEP)

            # 長さ合わせ
            L = min(len(corr_raw), len(mean_dists), len(win_angle))
            corr_raw   = corr_raw[:L]
            mean_dists = mean_dists[:L]
            win_angle  = win_angle[:L]

            # 同期状態ラベル
            states = classify_sync_state(corr_raw, POS_THR, NEG_THR)

            stem = csv_path.stem
            dataset_name = extract_dataset_name(stem)
            group = detect_group_from_name(stem) or "Unknown"

            # window ごとの情報を貯める
            for i in range(L):
                dist = float(mean_dists[i])
                ang  = float(win_angle[i])
                r    = float(corr_raw[i])
                state = states[i]

                if np.isnan(dist) or np.isnan(ang) or np.isnan(r):
                    selected = 0
                else:
                    selected = int((dist <= DIST_THR_PIX) and (ang <= ANGLE_THR_DEG))

                window_records.append({
                    "dataset": dataset_name,
                    "group": group,
                    "win_index": i,
                    "mean_dist": dist,
                    "angle_deg": ang,
                    "corr_r": r,
                    "state": state,
                    "selected": selected,
                })

    if not window_records:
        print("[WARN] window データが 1つもありません。")
        return

    # ---------- long CSV 出力 ----------
    df_win = pd.DataFrame(window_records)
    out_win_csv = output_dir / "window_stats_all.csv"
    df_win.to_csv(out_win_csv, index=False, float_format="%.6f")
    print(f"[INFO] saved: {out_win_csv}")

    # ========== 1) データセットごとの同期状態カウント & 割合 (選択ウィンドウのみ) ==========

    df_sel = df_win[df_win["selected"] == 1].copy()
    if df_sel.empty:
        print("[WARN] フィルタ条件を満たすウィンドウが 1つもありません。")
    else:
        dataset_rows = []
        for dataset, sub in df_sel.groupby("dataset"):
            group = sub["group"].iloc[0]
            n_win = len(sub)
            n_in   = (sub["state"] == "In").sum()
            n_anti = (sub["state"] == "Anti").sum()
            n_non  = (sub["state"] == "Non-corr").sum()

            in_pct   = n_in   / n_win * 100.0 if n_win > 0 else np.nan
            anti_pct = n_anti / n_win * 100.0 if n_win > 0 else np.nan
            non_pct  = n_non  / n_win * 100.0 if n_win > 0 else np.nan

            dataset_rows.append({
                "dataset": dataset,
                "group": group,
                "N_selected_windows": n_win,
                "In_count": int(n_in),
                "Anti_count": int(n_anti),
                "Noncorr_count": int(n_non),
                "In_pct": in_pct,
                "Anti_pct": anti_pct,
                "Noncorr_pct": non_pct,
            })

        df_dataset = pd.DataFrame(dataset_rows).set_index("dataset")
        out_dataset_csv = output_dir / "sync_counts_per_dataset_dist_angle_filtered.csv"
        df_dataset.to_csv(out_dataset_csv, float_format="%.3f")
        print(f"[INFO] saved: {out_dataset_csv}")

        # ========== 2) グループ (B/R/W) ごとの同期状態カウント & 割合 ==========

        group_rows = []
        for group, sub in df_sel.groupby("group"):
            n_win = len(sub)
            n_in   = (sub["state"] == "In").sum()
            n_anti = (sub["state"] == "Anti").sum()
            n_non  = (sub["state"] == "Non-corr").sum()

            in_pct   = n_in   / n_win * 100.0 if n_win > 0 else np.nan
            anti_pct = n_anti / n_win * 100.0 if n_win > 0 else np.nan
            non_pct  = n_non  / n_win * 100.0 if n_win > 0 else np.nan

            group_rows.append({
                "group": group,
                "N_selected_windows": n_win,
                "In_count": int(n_in),
                "Anti_count": int(n_anti),
                "Noncorr_count": int(n_non),
                "In_pct": in_pct,
                "Anti_pct": anti_pct,
                "Noncorr_pct": non_pct,
            })

        df_group = pd.DataFrame(group_rows).set_index("group")
        out_group_csv = output_dir / "sync_counts_per_group_dist_angle_filtered.csv"
        df_group.to_csv(out_group_csv, float_format="%.3f")
        print(f"[INFO] saved: {out_group_csv}")

        # ========== 3) 選択ウィンドウの相関係数 ヴァイオリン + ドット ==========
        plt.figure(figsize=(8, 5))
        plot_groups = []
        data = []

        for grp in ["B", "R", "W"]:
            sub = df_sel[df_sel["group"] == grp]
            vals = sub["corr_r"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            plot_groups.append(grp)
            data.append(vals)

        if data:
            positions = np.arange(1, len(data) + 1)
            plt.violinplot(
                data,
                positions=positions,
                showmeans=False,
                showmedians=True,
                showextrema=False,
            )
            rng = np.random.default_rng(0)
            for pos, vals in zip(positions, data):
                x = np.full_like(vals, pos, dtype=float)
                x = x + (rng.random(len(vals)) - 0.5) * 0.1
                plt.scatter(x, vals, s=6, alpha=0.6)

            plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
            plt.xticks(positions, plot_groups)
            plt.ylabel("Tailbeat correlation r")
            plt.ylim(-1.0, 1.0)
            plt.title(
                f"Tailbeat correlation (selected windows only)\n"
                f"(mean_dist <= {DIST_THR_PIX:.1f} px & angle <= {ANGLE_THR_DEG:.1f} deg)"
            )
            plt.tight_layout()
            out_violin = output_dir / "corr_violin_selected_by_group.png"
            plt.savefig(out_violin, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_violin}")
        else:
            plt.close()
            print("[WARN] ヴァイオリン図用のデータがありません。")

    # ========== 4) 距離 vs 角度差 散布図（全ウィンドウ） ==========

    df_plot = df_win.copy()
    df_plot = df_plot[np.isfinite(df_plot["mean_dist"]) & np.isfinite(df_plot["angle_deg"])]

    if df_plot.empty:
        print("[WARN] 距離・角度散布図用のデータがありません。")
    else:
        plt.figure(figsize=(7, 6))
        colors = {"B": "blue", "R": "red", "W": "gray", "Unknown": "black"}

        for grp, sub in df_plot.groupby("group"):
            plt.scatter(
                sub["mean_dist"],
                sub["angle_deg"],
                s=6,
                alpha=0.3,
                label=grp,
                color=colors.get(grp, "black")
            )

        # フィルタ閾値の可視化
        plt.axvline(DIST_THR_PIX, color="green", linestyle="--", linewidth=1.0,
                    label=f"dist <= {DIST_THR_PIX:.0f}")
        plt.axhline(ANGLE_THR_DEG, color="orange", linestyle="--", linewidth=1.0,
                    label=f"angle <= {ANGLE_THR_DEG:.0f}")

        plt.xlabel("Mean distance of kp3 (pixels)")
        plt.ylabel("Mean heading difference (deg)")
        plt.title("Window mean distance vs heading difference (all windows)")
        plt.legend(markerscale=2, fontsize=8)
        plt.tight_layout()
        out_scatter = output_dir / "dist_vs_angle_scatter_all_windows.png"
        plt.savefig(out_scatter, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_scatter}")


if __name__ == "__main__":
    main()
