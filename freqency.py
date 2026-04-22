#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
各CSV（2個体, track_id=0/1）について、windowごとに
- 個体0の tailbeat 波形からピーク周波数 f0 [Hz]
- 個体1の tailbeat 波形からピーク周波数 f1 [Hz]
を推定（FFT最大ピーク）し、

各CSVごとに
- 散布図: x=f0, y=f1（各点=各window）
- 近似直線（最小二乗）
- Pearson相関
をPNG出力する。

さらに
- windowごとの周波数CSV（各datasetごと）
- datasetごとの回帰サマリCSV
- 全datasetまとめCSV
を出力する。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


# ================== ユーザ設定 ==================

INPUT_DIR  = r"data_fixed_id"      # yolo_pose_track_*_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"output_peakfreq\peak_120"    # 出力先

# カラム名
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# window設定
WIN  = 120          # window size [frame]
STEP = 120          # step [frame]
FPS  = 30.0        # sampling rate [Hz]

# peak周波数探索レンジ（尾鰭周波数として妥当な範囲を指定）
FREQ_MIN_HZ = 0.3
FREQ_MAX_HZ = 12.0

# 任意：tailbeatをlow-passしてから周波数推定（必要なければ False）
USE_LOWPASS = True
LP_CUTOFF_HZ = 8.0
LP_ORDER = 3

# FFT窓（リーク低減）
USE_HANNING = True


# ================== ユーティリティ ==================

def lowpass(x, cutoff_hz, fs, order=3):
    nyq = fs / 2.0
    hi = cutoff_hz / nyq
    hi = min(max(hi, 1e-6), 0.999)
    b, a = butter(order, hi, btype="low")
    return filtfilt(b, a, x)


def normalize_frame_column(df: pd.DataFrame) -> np.ndarray:
    """frame列が数値/文字列混在でも int 配列に正規化"""
    if "frame" not in df.columns:
        return np.arange(len(df), dtype=int)

    s = df["frame"]
    if np.issubdtype(s.dtype, np.number):
        arr = s.to_numpy(dtype=float)
        return arr.astype(int)

    s_num = pd.to_numeric(s, errors="coerce")
    if s_num.notna().all():
        return s_num.to_numpy(dtype=float).astype(int)

    s_str = s.astype(str)
    s_digits = s_str.str.extract(r"(\d+)")[0]
    s_num2 = pd.to_numeric(s_digits, errors="coerce")
    if s_num2.notna().all():
        return s_num2.to_numpy(dtype=float).astype(int)

    return np.arange(len(df), dtype=int)


def extract_dataset_name(stem: str) -> str:
    m = re.search(r"yolo_pose_track_(.+?)_all_fixedid", stem)
    if m:
        return m.group(1)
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


def compute_tailbeat_from_df(df: pd.DataFrame) -> np.ndarray:
    """
    kp3→kp0 を通る直線を体軸とし、その直線から tail(kp5) までの距離（符号付き）を tailbeat とする。
      b = kp0 - kp3
      t = kp5 - kp3
      tailbeat = cross(b, t) / ||b||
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

    out = np.zeros_like(cross, dtype=float)
    mask = norm_b > 1e-6
    out[mask] = cross[mask] / norm_b[mask]
    out[~np.isfinite(out)] = np.nan
    return out


def _fill_nan_1d(x: np.ndarray) -> np.ndarray:
    """少数NaNを線形補間。補間不能ならNaNのまま。"""
    x = np.asarray(x, dtype=float)
    if np.isfinite(x).all():
        return x
    s = pd.Series(x)
    s = s.interpolate(limit_direction="both")
    return s.to_numpy(dtype=float)


def peak_frequency_fft(x: np.ndarray, fs: float, fmin: float, fmax: float, use_hanning: bool = True) -> float:
    """
    1D信号xからFFTピーク周波数[Hz]を返す（最大パワーの周波数）。
    - DC除去（平均引き）
    - fmin〜fmax内で探索
    """
    x = np.asarray(x, dtype=float)
    if x.size < 4:
        return np.nan

    x = _fill_nan_1d(x)
    if not np.isfinite(x).all():
        return np.nan

    x = x - np.mean(x)
    if np.std(x) <= 1e-12:
        return np.nan

    n = x.size
    if use_hanning:
        w = np.hanning(n)
        xw = x * w
    else:
        xw = x

    X = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    power = (np.abs(X) ** 2)

    # 探索レンジ制限（0Hzは除外したいので fmin>=0.5 など推奨）
    m = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(m):
        return np.nan

    freqs_m = freqs[m]
    power_m = power[m]
    if power_m.size == 0 or np.all(power_m <= 0):
        return np.nan

    k = int(np.argmax(power_m))
    return float(freqs_m[k])


def iter_windows(n: int, win: int, step: int):
    """(win_index, start_idx, end_idx) を返す"""
    if n < win:
        return
    starts = np.arange(0, n - win + 1, step, dtype=int)
    for i, s in enumerate(starts):
        yield i, s, s + win


# ================== メイン ==================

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

    required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]

    all_rows = []
    summary_rows = []

    for csv_path in csv_files:
        print(f"[INFO] processing: {csv_path.name}")
        df = pd.read_csv(csv_path)

        if "track_id" not in df.columns:
            print(f"  [SKIP] track_id カラムがありません: {csv_path.name}")
            continue

        for c in required_cols:
            if c not in df.columns:
                print(f"  [SKIP] 必要カラム {c} が不足: {csv_path.name}")
                break
        else:
            df = df.copy()
            df["frame_num"] = normalize_frame_column(df)

            df0_all = df[df["track_id"] == 0].sort_values("frame_num").set_index("frame_num")
            df1_all = df[df["track_id"] == 1].sort_values("frame_num").set_index("frame_num")
            if len(df0_all) == 0 or len(df1_all) == 0:
                print(f"  [SKIP] track_id 0/1 が揃っていません: {csv_path.name}")
                continue

            common_frames = np.intersect1d(df0_all.index.values, df1_all.index.values)
            if len(common_frames) < WIN:
                print(f"  [SKIP] 共通フレームが少なすぎます: {csv_path.name}")
                continue

            df0 = df0_all.loc[common_frames].reset_index()
            df1 = df1_all.loc[common_frames].reset_index()
            frames = common_frames.astype(int)

            tb0 = compute_tailbeat_from_df(df0)
            tb1 = compute_tailbeat_from_df(df1)

            # 周波数推定前に（任意）low-pass
            if USE_LOWPASS:
                tb0_f = _fill_nan_1d(tb0)
                tb1_f = _fill_nan_1d(tb1)
                if np.isfinite(tb0_f).all() and np.isfinite(tb1_f).all():
                    tb0 = lowpass(tb0_f, LP_CUTOFF_HZ, FPS, order=LP_ORDER)
                    tb1 = lowpass(tb1_f, LP_CUTOFF_HZ, FPS, order=LP_ORDER)
                else:
                    # NaNが多くて補間不能なら、そのまま（窓ごとにNaN扱いになる）
                    pass

            dataset_name = extract_dataset_name(csv_path.stem)

            # windowごとにピーク周波数
            rows_ds = []
            n = len(tb0)
            for win_idx, s, e in iter_windows(n, WIN, STEP):
                seg0 = tb0[s:e]
                seg1 = tb1[s:e]

                f0 = peak_frequency_fft(seg0, FPS, FREQ_MIN_HZ, FREQ_MAX_HZ, use_hanning=USE_HANNING)
                f1 = peak_frequency_fft(seg1, FPS, FREQ_MIN_HZ, FREQ_MAX_HZ, use_hanning=USE_HANNING)

                frame_start = int(frames[s])
                frame_end = int(frames[e-1])

                row = {
                    "dataset": dataset_name,
                    "window_index": win_idx,
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "peak_freq_id0_hz": f0,
                    "peak_freq_id1_hz": f1,
                }
                rows_ds.append(row)
                all_rows.append(row)

            if not rows_ds:
                print(f"  [SKIP] windowが作れませんでした: {csv_path.name}")
                continue

            df_win = pd.DataFrame(rows_ds)

            # window CSV出力
            out_csv = output_dir / f"peakfreq_windows_{dataset_name}.csv"
            df_win.to_csv(out_csv, index=False, float_format="%.6f")
            print(f"[INFO] saved: {out_csv}")

            # 散布図 + 近似直線
            x = df_win["peak_freq_id0_hz"].to_numpy(dtype=float)
            y = df_win["peak_freq_id1_hz"].to_numpy(dtype=float)
            m = np.isfinite(x) & np.isfinite(y)
            x = x[m]
            y = y[m]

            if x.size < 2:
                print(f"  [WARN] 有効点が少なすぎて散布図/回帰をスキップ: {dataset_name}")
                continue

            slope, intercept = np.polyfit(x, y, 1)
            r_xy = float(np.corrcoef(x, y)[0, 1]) if x.size >= 2 else np.nan

            # 描画レンジ
            xmin, xmax = float(np.min(x)), float(np.max(x))
            if xmin == xmax:
                xmin -= 0.5
                xmax += 0.5
            xx = np.linspace(xmin, xmax, 200)
            yy = slope * xx + intercept

            plt.figure(figsize=(6, 6))
            plt.scatter(x, y, s=18, alpha=0.6)
            plt.plot(xx, yy, linewidth=2)
            plt.xlabel("Peak frequency of ID=0 [Hz]")
            plt.ylabel("Peak frequency of ID=1 [Hz]")
            title_lp = f" (low-pass <= {LP_CUTOFF_HZ:.1f}Hz)" if USE_LOWPASS else ""
            plt.title(
                f"Peak frequency scatter per window: {dataset_name}{title_lp}\n"
                f"y = {slope:.3f} x + {intercept:.3f}, Pearson r = {r_xy:.3f}, n = {x.size}"
            )
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            out_png = output_dir / f"peakfreq_scatter_{dataset_name}.png"
            plt.savefig(out_png, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_png}")

            summary_rows.append({
                "dataset": dataset_name,
                "n_windows_valid": int(x.size),
                "slope_y_on_x": float(slope),
                "intercept_y_on_x": float(intercept),
                "pearson_r": float(r_xy),
                "WIN": int(WIN),
                "STEP": int(STEP),
                "FPS": float(FPS),
                "FREQ_MIN_HZ": float(FREQ_MIN_HZ),
                "FREQ_MAX_HZ": float(FREQ_MAX_HZ),
                "USE_LOWPASS": bool(USE_LOWPASS),
                "LP_CUTOFF_HZ": float(LP_CUTOFF_HZ) if USE_LOWPASS else np.nan,
            })

    # 全体まとめ
    if all_rows:
        df_all = pd.DataFrame(all_rows)
        out_all = Path(OUTPUT_DIR) / "peakfreq_windows_ALL.csv"
        df_all.to_csv(out_all, index=False, float_format="%.6f")
        print(f"[INFO] saved: {out_all}")

    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        out_sum = Path(OUTPUT_DIR) / "peakfreq_regression_summary_per_dataset.csv"
        df_sum.to_csv(out_sum, index=False, float_format="%.6f")
        print(f"[INFO] saved: {out_sum}")

    print("[DONE]")


if __name__ == "__main__":
    main()
