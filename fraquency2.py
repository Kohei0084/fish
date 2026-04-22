#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2匹 tailbeat（pose clean_all_fixedid 形式）から Wavelet Coherence (WTC) を計算して、
「時間×周波数でどれだけ揃っているか」を可視化する最小スクリプト。

出力（各CSVごと）:
- WTC 図（coherence scalogram + COI + 有意領域輪郭 + 位相矢印 + 帯域平均coherenceの時系列）
- 帯域平均coherenceの時系列CSV（frame, time_sec, coh_band）

依存:
  pip install pycwt
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# =========================
# ユーザ設定
# =========================
INPUT_DIR  = r"data_fixed_id"
OUTPUT_DIR = r"output_wtc"

# CSV columns
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

FPS = 30.0  # frame/sec

# tailbeat 前処理（任意）
APPLY_LOWPASS = True
LP_CUTOFF_HZ = 8.0
LP_ORDER = 3

# WTC パラメータ（PyCWT）
DJ = 1 / 12
S0 = -1
J  = -1
WAVELET = "morlet"
SIGNIFICANCE_LEVEL = 0.95  # sig=True のときに使用

# 「周波数がどれだけ近いか」を時系列で見るための帯域（Hz）
COH_BAND_FMIN = 0.5
COH_BAND_FMAX = 8.0

# 位相矢印の間引き（大きいほど矢印が少なくなる）
PHASE_ARROW_TIME_STEP = 15   # time方向（サンプル）
PHASE_ARROW_SCALE_STEP = 6   # 周波数方向（スケール）

# =========================
# 基本関数
# =========================
def normalize_frame_column(df: pd.DataFrame) -> np.ndarray:
    """frame 列が数値/文字列混在でも int 配列にする。無ければ 0..N-1。"""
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

def detect_group_from_name(name: str):
    if "B-" in name: return "B"
    if "R-" in name: return "R"
    if "W-" in name: return "W"
    return "Unknown"

def extract_dataset_name(stem: str) -> str:
    m = re.search(r"yolo_pose_track_(.+?)_(all|clean)_tailbeat_raw_dheading_timeseries", stem)
    if m: return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_clean_all", stem)
    if m: return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_all", stem)
    if m: return m.group(1)
    return stem

def compute_tailbeat_from_df(df: pd.DataFrame) -> np.ndarray:
    """
    kp3→kp0 を体軸、kp5 を尾先として、
    尾先の「体軸直線からの符号付き距離」を tailbeat とする。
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
    m = norm_b > 1e-6
    out[m] = cross[m] / norm_b[m]
    return out

def lowpass(x: np.ndarray, cutoff_hz: float, fs: float, order: int = 3) -> np.ndarray:
    nyq = fs / 2.0
    wn = cutoff_hz / nyq
    wn = min(max(wn, 1e-6), 0.999)
    b, a = butter(order, wn, btype="low")
    return filtfilt(b, a, x)

def build_continuous_pair_series(df: pd.DataFrame, frame_col="frame_num"):
    """
    track_id 0/1 を同じ連続フレーム軸に揃える。
    欠損フレームは線形補間（両端は forward/back fill）。
    """
    df0 = df[df["track_id"] == 0].copy()
    df1 = df[df["track_id"] == 1].copy()
    if len(df0) == 0 or len(df1) == 0:
        return None

    df0 = df0.sort_values(frame_col).set_index(frame_col)
    df1 = df1.sort_values(frame_col).set_index(frame_col)

    # 両方がカバーしている範囲だけ使う（外側は補間誤差が出やすい）
    fmin = max(int(df0.index.min()), int(df1.index.min()))
    fmax = min(int(df0.index.max()), int(df1.index.max()))
    if fmax - fmin + 1 < 50:
        return None

    frames_full = np.arange(fmin, fmax + 1, dtype=int)

    def tailbeat_on_full(dfi: pd.DataFrame) -> np.ndarray:
        tb = compute_tailbeat_from_df(dfi.reset_index())
        s = pd.Series(tb, index=dfi.index.values, dtype=float)
        s = s.reindex(frames_full)
        s = s.interpolate(method="linear", limit_direction="both")
        s = s.fillna(method="ffill").fillna(method="bfill")
        return s.to_numpy(dtype=float)

    x = tailbeat_on_full(df0)
    y = tailbeat_on_full(df1)
    return frames_full, x, y

# =========================
# メイン
# =========================
def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    csvs = sorted(Path(INPUT_DIR).glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csvs:
        csvs = sorted(Path(INPUT_DIR).glob("*.csv"))
    if not csvs:
        print(f"[WARN] CSV が見つかりません: {INPUT_DIR}")
        return

    try:
        import pycwt as wavelet
    except ImportError:
        print("[ERROR] pycwt が見つかりません。以下で導入してください:")
        print("  pip install pycwt")
        return

    dt = 1.0 / float(FPS)

    for csv_path in csvs:
        print(f"[INFO] processing: {csv_path.name}")
        df = pd.read_csv(csv_path)
        if "track_id" not in df.columns:
            print("  [SKIP] track_id カラムなし")
            continue

        # 必須カラムチェック
        need = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        if any(c not in df.columns for c in need):
            print("  [SKIP] 必須kpカラム不足")
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        built = build_continuous_pair_series(df, frame_col="frame_num")
        if built is None:
            print("  [SKIP] 連続フレーム系列の構築に失敗（データが短い/欠損多い）")
            continue

        frames_full, x, y = built

        if APPLY_LOWPASS:
            x = lowpass(x, LP_CUTOFF_HZ, FPS, order=LP_ORDER)
            y = lowpass(y, LP_CUTOFF_HZ, FPS, order=LP_ORDER)

        # WTC
        WCT, aWCT, coi, freq, sig = wavelet.wct(
            x, y, dt,
            dj=DJ, s0=S0, J=J,
            sig=True,
            significance_level=SIGNIFICANCE_LEVEL,
            wavelet=WAVELET,
            normalize=True,
        )

        # 軸
        t_sec = (frames_full - frames_full[0]) / float(FPS)  # seconds
        period = 1.0 / freq  # seconds (Fourier equivalent period)

        # COI マスク（period > coi[t] はエッジ影響が強い）
        coi = np.asarray(coi, dtype=float)
        mask_coi = period[:, None] > coi[None, :]
        WCTm = np.ma.array(WCT, mask=mask_coi)

        # 有意領域（scaleごとの閾値 sig を time 方向に拡張）
        sig = np.asarray(sig, dtype=float).reshape(-1, 1)
        sig95 = np.repeat(sig, WCT.shape[1], axis=1)
        sig_masked = np.ma.array(sig95, mask=mask_coi)
        signif_region = (WCTm >= sig_masked)

        # 「どれだけ近いか」の時系列：指定帯域の平均coherence
        band = (freq >= COH_BAND_FMIN) & (freq <= COH_BAND_FMAX)
        if np.any(band):
            coh_band = np.nanmean(np.asarray(WCT)[band, :], axis=0)
        else:
            coh_band = np.full_like(t_sec, np.nan, dtype=float)

        # ====== 図 ======
        dataset = extract_dataset_name(csv_path.stem)
        group = detect_group_from_name(csv_path.stem)

        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.15)

        ax = fig.add_subplot(gs[0, 0])
        # pcolormesh は (time, period) で表示、yをlogにして上を高周波にする
        pcm = ax.pcolormesh(
            t_sec, period, WCTm,
            shading="auto"
        )
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_ylabel("Period [s] (log)")
        ax.set_title(f"WTC (Wavelet Coherence) | {dataset} | group={group}")

        # COI（境界線）
        ax.plot(t_sec, coi, linewidth=1.5, label="COI")

        # 有意領域輪郭（WCT >= sig）
        try:
            ax.contour(
                t_sec, period, signif_region.astype(int),
                levels=[0.5],
                linewidths=1.0
            )
        except Exception:
            pass

        # 位相矢印（間引き）
        ii_t = slice(0, WCT.shape[1], PHASE_ARROW_TIME_STEP)
        ii_s = slice(0, WCT.shape[0], PHASE_ARROW_SCALE_STEP)
        A = aWCT[ii_s, ii_t]
        Tq = t_sec[ii_t]
        Pq = period[ii_s]
        U = np.cos(A)
        V = np.sin(A)
        TT, PP = np.meshgrid(Tq, Pq)
        ax.quiver(TT, PP, U, V, pivot="mid", angles="xy", scale_units="xy")

        cbar = fig.colorbar(pcm, ax=ax, pad=0.01)
        cbar.set_label("Coherence (0–1)")

        ax.legend(loc="upper right")

        ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
        ax2.plot(t_sec, coh_band, linewidth=1.5)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_ylabel("Mean coherence\n(in band)")
        ax2.set_xlabel("Time [s]")
        ax2.grid(True, alpha=0.3)
        ax2.set_title(f"Band-averaged coherence: {COH_BAND_FMIN:.2f}–{COH_BAND_FMAX:.2f} Hz")

        fig.tight_layout()

        out_png = outdir / f"wtc_{dataset}.png"
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"  [OK] saved: {out_png}")

        # ====== CSV（帯域平均coherence） ======
        out_csv = outdir / f"coh_band_{dataset}.csv"
        pd.DataFrame({
            "frame": frames_full,
            "time_sec": t_sec,
            "coh_band": coh_band,
        }).to_csv(out_csv, index=False, float_format="%.6f")
        print(f"  [OK] saved: {out_csv}")

if __name__ == "__main__":
    main()
