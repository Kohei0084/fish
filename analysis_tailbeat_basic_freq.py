#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
フォルダ内のすべての 2匹 tailbeat CSV（*_all_fixedid.csv 想定）について，

- track_id ごとに tailbeat 時系列を計算
- tailbeat を (FMIN〜FMAX Hz) でバンドパス
- その帯域の FFT スペクトルから，最大ピーク周波数を「基本振動数」として推定

して，以下のような summary CSV を出力する：

  tailbeat_basic_freq_summary.csv

  columns:
    dataset   : 例 "2-B-1"
    group     : "B" / "R" / "W" / Unknown
    track_id  : 個体ID
    n_samples : tailbeat 時系列のサンプル数
    basic_freq_hz : 推定された基本振動数 [Hz]（取れなければ NaN）

必要に応じて INPUT_DIR, OUTPUT_DIR, FPS, FMIN, FMAX を変更してください。
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# ========== ユーザ設定 ==========

# 入力 CSV が入っているフォルダ
INPUT_DIR  = r"data_fixed_id"

# 出力先フォルダ
OUTPUT_DIR = r"tailbeat_basic_freq_out"

# 体のキーポイントカラム名（これまでのスクリプトと同じ前提）
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

FRAME_COL = "frame"
TRACK_COL = "track_id"

# フレームレート [fps]（必要に応じて 30 / 60 などに変更）
FPS = 30.0

# 基本振動数を探索する周波数範囲 [Hz]
FMIN = 1.0
FMAX = 6.0

# tailbeat band-pass filter の設定（通常は FMIN, FMAX と同じでよい）
BP_LO_HZ = FMIN
BP_HI_HZ = FMAX

# 最低何サンプルあれば解析するか（短すぎるデータは NaN 扱い）
MIN_SAMPLES = int(FPS * 2)  # 2秒分くらい


# ========== ユーティリティ関数 ==========

def detect_group_from_name(name: str) -> str:
    """
    ファイル名・dataset名から B/R/W グループを検出
    """
    if "B-" in name:
        return "B"
    if "R-" in name:
        return "R"
    if "W-" in name:
        return "W"
    return "Unknown"


def extract_dataset_name(stem: str) -> str:
    """
    ファイル名 (stem) から dataset 名を抽出。
    例: yolo_pose_track_2-B-1_all_fixedid → "2-B-1"
    """
    m = re.search(r"yolo_pose_track_(.+?)_(all|clean)_tailbeat_raw_dheading_timeseries", stem)
    if m:
        return m.group(1)

    m = re.search(r"yolo_pose_track_(.+?)_clean_all", stem)
    if m:
        return m.group(1)

    m = re.search(r"yolo_pose_track_(.+?)_all", stem)
    if m:
        return m.group(1)

    # それっぽく取れなければそのまま返す
    return stem


def normalize_frame_column(df: pd.DataFrame, frame_col: str = FRAME_COL) -> np.ndarray:
    """
    df[frame_col] から「数値フレーム列」を作る。

    - すでに数値ならそのまま
    - "123" のような数値文字列ならそのまま
    - "frame_000123" のような文字列は数字部分を抽出
    - それでもダメなら単なるインデックスを使う
    """
    if frame_col not in df.columns:
        return np.arange(len(df), dtype=int)

    s = df[frame_col]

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
                # 3) 最悪の場合は単なるインデックス
                arr = np.arange(len(df), dtype=float)

    return arr.astype(int)


def bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, fs: float, order: int = 3) -> np.ndarray:
    """
    バンドパスフィルタ（Butterworth + filtfilt）
    """
    x = np.asarray(x, float)
    nyq = fs / 2.0
    lo = max(lo_hz / nyq, 1e-6)
    hi = min(hi_hz / nyq, 0.999)
    if hi <= lo:
        hi = min(lo * 1.5, 0.999)
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, x)


def compute_tailbeat_from_df(df: pd.DataFrame) -> np.ndarray:
    """
    kp0, kp3, kp5 から tailbeat（体軸に対する尾先の横偏位）を計算。
    これまでのスクリプトと同じ定義。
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


def fill_nan_with_interp(x: np.ndarray) -> np.ndarray:
    """
    NaN を線形補間で埋める（両端は nearest）。
    """
    x = np.asarray(x, float)
    if np.all(np.isfinite(x)):
        return x

    s = pd.Series(x)
    s_interp = s.interpolate(limit_direction="both")
    return s_interp.to_numpy(dtype=float)


def estimate_basic_freq_tailbeat(tb: np.ndarray,
                                 fps: float,
                                 fmin: float = FMIN,
                                 fmax: float = FMAX) -> float:
    """
    tailbeat 時系列から基本振動数 [Hz] を推定。

    手順:
      - NaN を補間で埋める
      - 平均値を引く
      - (fmin, fmax) 帯域でバンドパス
      - Hanning window をかけて rFFT
      - fmin〜fmax の範囲で最大振幅の周波数を返す
    """
    tb = np.asarray(tb, float)
    n = tb.size
    if n < MIN_SAMPLES:
        return np.nan

    tb = fill_nan_with_interp(tb)
    tb = tb - np.nanmean(tb)

    try:
        tb_bp = bandpass(tb, lo_hz=fmin, hi_hz=fmax, fs=fps, order=3)
    except Exception as e:
        print(f"  [WARN] bandpass failed: {e}")
        return np.nan

    # FFT
    window = np.hanning(n)
    y = tb_bp * window
    spec = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)

    # fmin〜fmax の範囲に絞る
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return np.nan

    spec_abs = np.abs(spec[mask])
    if spec_abs.size == 0:
        return np.nan

    idx = int(np.argmax(spec_abs))
    return float(freqs[mask][idx])


# ========== メイン処理 ==========

def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # CSV ファイル一覧
    csv_files = sorted(input_dir.glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        print(f"[WARN] CSV が見つかりません: {input_dir}")
        return

    summary_rows = []

    for csv_path in csv_files:
        print(f"[INFO] processing: {csv_path.name}")
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"  [SKIP] 読み込み失敗: {e}")
            continue

        # 必要カラムチェック
        required_cols = [TRACK_COL, KP0_X_COL, KP0_Y_COL,
                         KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        if any(col not in df.columns for col in required_cols):
            print(f"  [SKIP] 必要カラム不足: {csv_path.name}")
            continue

        # frame_num 生成 & ソート
        df = df.copy()
        df["frame_num"] = normalize_frame_column(df, FRAME_COL)

        # dataset / group 名
        stem = csv_path.stem
        dataset_name = extract_dataset_name(stem)
        group = detect_group_from_name(stem)

        # 各 track_id ごとに解析
        track_ids = sorted(df[TRACK_COL].dropna().unique())
        for tid in track_ids:
            df_t = df[df[TRACK_COL] == tid].copy()
            if df_t.empty:
                continue

            df_t = df_t.sort_values("frame_num")

            # tailbeat 計算
            tb = compute_tailbeat_from_df(df_t)
            n_samples = tb.size

            if n_samples < MIN_SAMPLES:
                basic_freq = np.nan
                print(f"  [INFO] track_id={tid}: サンプル数 {n_samples} < MIN_SAMPLES({MIN_SAMPLES}) → NaN")
            else:
                basic_freq = estimate_basic_freq_tailbeat(tb, fps=FPS, fmin=FMIN, fmax=FMAX)
                print(f"  [INFO] track_id={tid}: n={n_samples}, basic_freq ≈ {basic_freq:.3f} Hz")

            summary_rows.append({
                "dataset": dataset_name,
                "group": group,
                "track_id": int(tid),
                "n_samples": int(n_samples),
                "basic_freq_hz": basic_freq,
            })

    # summary CSV 出力
    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        out_csv = output_dir / "tailbeat_basic_freq_summary.csv"
        df_summary.to_csv(out_csv, index=False, float_format="%.6f")
        print(f"[INFO] saved summary: {out_csv}")
    else:
        print("[WARN] 有効な結果がありませんでした。")


if __name__ == "__main__":
    main()
