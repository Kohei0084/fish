#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
[Lightweight] Wavelet Coherence (WTC) for 2-fish tailbeat

入力:
  - pose clean_all_fixedid 形式のCSV（track_id=0/1 が同一CSVに入っている想定）

出力（各CSVごと）:
  - wtc_<dataset>_light.png
      上段: WTC (coherence) ヒートマップ + COI（矢印/有意輪郭なしで軽量化）
      下段: 指定帯域の平均coherence時系列
  - coh_band_<dataset>_light.csv
      sample_index, time_sec, coh_band, frame_start

依存:
  pip install pycwt
"""

import re
from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, resample_poly


# =========================
# ユーザ設定
# =========================
INPUT_DIR  = r"data_fixed_id"
OUTPUT_DIR = r"output_wtc_light"

# CSV columns
KP0_X_COL = "kp0_x"; KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"; KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"; KP5_Y_COL = "kp5_y"

FPS = 30.0

# tailbeat 前処理（任意）
APPLY_LOWPASS = True
LP_CUTOFF_HZ = 8.0
LP_ORDER = 3

# 解析したい周波数帯（ここを中心に計算範囲も制限して軽量化）
FMIN_HZ = 0.5
FMAX_HZ = 8.0

# 「周波数がどれだけ近いか」を時系列で見る帯域（Hz）
COH_BAND_FMIN = 0.5
COH_BAND_FMAX = 8.0

# 軽量化ノブ
DJ = 1/6          # 1/12より粗く（スケール数減）
SIG = False       # 有意検定は重いのでOFF（軽量）
FIG_DPI = 200     # 300だと描画が重いことがある

# データ整形：
# 「2個体が両方いる共通フレーム」のうち、最長の“連続区間”だけ使う（補間で全フレーム化しない）
MIN_SAMPLES = 300   # 例：30fpsなら10秒相当

# ダウンサンプル（計算量Nを削る）：必要ならON
DOWNSAMPLE = True
TARGET_FS = 15.0    # ※ナイキストを満たさない場合は自動で引き上げます（止めません）
NYQUIST_MARGIN = 2.2  # >2.0 を少し余裕持たせる（2.2*FMAX を最低サンプリングとする）

# さらに軽量化したい場合：解析する最大秒数（先頭から）。Noneで制限なし
MAX_SECONDS = None   # 例：120.0


# =========================
# 基本関数
# =========================
def normalize_frame_column(df: pd.DataFrame) -> np.ndarray:
    """frame列が数値/文字列混在でも int 配列にする。無ければ 0..N-1。"""
    if "frame" not in df.columns:
        return np.arange(len(df), dtype=int)
    s = df["frame"]
    if np.issubdtype(s.dtype, np.number):
        return s.to_numpy(dtype=float).astype(int)
    s_num = pd.to_numeric(s, errors="coerce")
    if s_num.notna().all():
        return s_num.to_numpy(dtype=float).astype(int)
    s_str = s.astype(str)
    s_digits = s_str.str.extract(r"(\d+)")[0]
    s_num2 = pd.to_numeric(s_digits, errors="coerce")
    if s_num2.notna().all():
        return s_num2.to_numpy(dtype=float).astype(int)
    return np.arange(len(df), dtype=int)

def detect_group_from_name(name: str):
    if "B-" in name: return "B"
    if "R-" in name: return "R"
    if "W-" in name: return "W"
    return "Unknown"

def extract_dataset_name(stem: str) -> str:
    m = re.search(r"yolo_pose_track_(.+?)_all_fixedid", stem)
    if m: return m.group(1)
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
    out[~np.isfinite(out)] = 0.0
    return out

def lowpass(x: np.ndarray, cutoff_hz: float, fs: float, order: int = 3) -> np.ndarray:
    nyq = fs / 2.0
    wn = cutoff_hz / nyq
    wn = min(max(wn, 1e-6), 0.999)
    b, a = butter(order, wn, btype="low")
    return filtfilt(b, a, x)

def longest_contiguous_block(frames: np.ndarray):
    """frames: sorted unique ints. diff==1 の連続区間のうち最長を返す (s,e) index."""
    if frames.size == 0:
        return None
    d = np.diff(frames)
    breaks = np.where(d != 1)[0]
    starts = np.r_[0, breaks + 1]
    ends   = np.r_[breaks + 1, frames.size]
    lens = ends - starts
    k = int(np.argmax(lens))
    return int(starts[k]), int(ends[k])

def build_pair_series_longest_contiguous(df: pd.DataFrame, frame_col="frame_num"):
    """
    軽量化の要：
    - track_id 0/1 の共通フレームを取り
    - その中で最長の「連続フレーム区間」だけを使う（補間して全範囲に伸ばさない）
    """
    df0 = df[df["track_id"] == 0].copy()
    df1 = df[df["track_id"] == 1].copy()
    if len(df0) == 0 or len(df1) == 0:
        return None

    df0 = df0.sort_values(frame_col).set_index(frame_col)
    df1 = df1.sort_values(frame_col).set_index(frame_col)

    common = np.intersect1d(df0.index.values, df1.index.values)
    common = np.unique(common.astype(int))
    common.sort()

    blk = longest_contiguous_block(common)
    if blk is None:
        return None
    s, e = blk
    frames = common[s:e]
    if frames.size < MIN_SAMPLES:
        return None

    d0 = df0.loc[frames].reset_index()
    d1 = df1.loc[frames].reset_index()
    x = compute_tailbeat_from_df(d0)
    y = compute_tailbeat_from_df(d1)
    return frames, x, y

def downsample_if_needed(frames, x, y, fs_in, fs_target):
    """
    TARGET_FS がナイキストを満たさない場合は自動で引き上げて続行する（止めない）
    """
    fs_in = float(fs_in)
    if (not DOWNSAMPLE) or (fs_target is None) or (fs_target >= fs_in):
        return frames, x, y, fs_in

    # ナイキスト条件：fs > 2*FMAX を少し余裕もって満たす
    min_fs = float(NYQUIST_MARGIN) * float(FMAX_HZ)
    fs_target = float(fs_target)
    if fs_target <= min_fs:
        new_fs = min(fs_in, float(np.ceil(min_fs)))
        print(f"[WARN] TARGET_FS={fs_target:.1f} Hz is too low for FMAX_HZ={FMAX_HZ:.1f}. "
              f"Adjusted TARGET_FS -> {new_fs:.1f} Hz.")
        fs_target = new_fs

    if fs_target >= fs_in:
        return frames, x, y, fs_in

    # 有理近似で resample_poly の up/down を作る
    frac = Fraction(fs_target / fs_in).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator

    x2 = resample_poly(x, up, down)
    y2 = resample_poly(y, up, down)
    n = min(len(x2), len(y2))
    x2 = x2[:n]
    y2 = y2[:n]

    # フレームは「開始フレームを基準にした擬似連番」にする（時間軸は t_sec で持つのでOK）
    frames2 = np.arange(int(frames[0]), int(frames[0]) + n, dtype=int)
    return frames2, x2, y2, fs_target

def limit_duration(frames, x, y, fs, max_seconds):
    if max_seconds is None:
        return frames, x, y
    nmax = int(float(max_seconds) * float(fs))
    if nmax <= 0 or len(x) <= nmax:
        return frames, x, y
    return frames[:nmax], x[:nmax], y[:nmax]

def compute_wct_robust(wavelet_module, x, y, dt, dj, s0, J, sig=False):
    """
    PyCWT の wct() は環境で返り値の個数が違うので out[:4] で吸収する。
    また、引数名が違う/受け付けないケースに備えて最小引数で試す。
    """
    # まずは「よくある呼び方」
    try:
        out = wavelet_module.wct(x, y, dt, dj=dj, s0=s0, J=J, sig=sig, normalize=True)
        WCT, aWCT, coi, freq = out[:4]
        return WCT, aWCT, coi, freq
    except TypeError:
        # normalize 引数が無い/違う等の可能性 → normalizeなしで再試行
        out = wavelet_module.wct(x, y, dt, dj=dj, s0=s0, J=J, sig=sig)
        WCT, aWCT, coi, freq = out[:4]
        return WCT, aWCT, coi, freq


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
        print(f"[WARN] CSV not found: {INPUT_DIR}")
        return

    try:
        import pycwt as wavelet
    except ImportError:
        print("[ERROR] pycwt が見つかりません。以下で導入してください:")
        print("  pip install pycwt")
        return

    for csv_path in csvs:
        print(f"[INFO] processing: {csv_path.name}")

        df = pd.read_csv(csv_path)
        if "track_id" not in df.columns:
            print("  [SKIP] track_id missing")
            continue

        need = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        if any(c not in df.columns for c in need):
            print("  [SKIP] kp columns missing")
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        built = build_pair_series_longest_contiguous(df, frame_col="frame_num")
        if built is None:
            print("  [SKIP] no long contiguous common segment (or too short)")
            continue

        frames, x, y = built

        fs = float(FPS)
        if APPLY_LOWPASS:
            # ダウンサンプル前にローパス（aliasing対策としても良い）
            x = lowpass(x, LP_CUTOFF_HZ, fs, order=LP_ORDER)
            y = lowpass(y, LP_CUTOFF_HZ, fs, order=LP_ORDER)

        frames, x, y, fs = downsample_if_needed(frames, x, y, FPS, TARGET_FS)
        frames, x, y = limit_duration(frames, x, y, fs, MAX_SECONDS)

        dt = 1.0 / fs

        # ---- スケール範囲を帯域で制限（軽量化） ----
        # 対象周期: Pmin=1/FMAX 〜 Pmax=1/FMIN
        Pmin = 1.0 / float(FMAX_HZ)
        Pmax = 1.0 / float(FMIN_HZ)

        # s0 は小さすぎると不安定になりやすいので dt の数倍以上にする
        s0 = max(2 * dt, Pmin)
        J = int(np.floor(np.log2(Pmax / s0) / float(DJ)))
        J = max(J, 1)

        # ---- WTC（返り値の個数差分を吸収） ----
        WCT, aWCT, coi, freq = compute_wct_robust(
            wavelet_module=wavelet,
            x=x, y=y,
            dt=dt,
            dj=float(DJ),
            s0=float(s0),
            J=int(J),
            sig=SIG,
        )

        freq = np.asarray(freq, dtype=float)
        period = 1.0 / freq

        # 時間軸（0開始の秒）
        t_sec = (np.arange(len(x), dtype=float) / fs)

        # COI でマスク（period > coi[t]）
        coi = np.asarray(coi, dtype=float)
        mask_coi = period[:, None] > coi[None, :]
        WCTm = np.ma.array(WCT, mask=mask_coi)

        # 帯域平均 coherence
        band = (freq >= COH_BAND_FMIN) & (freq <= COH_BAND_FMAX)
        if np.any(band):
            coh_band = np.nanmean(np.asarray(WCT)[band, :], axis=0)
        else:
            coh_band = np.full_like(t_sec, np.nan, dtype=float)

        dataset = extract_dataset_name(csv_path.stem)
        group = detect_group_from_name(csv_path.stem)

        # ---- plot（軽量：pcolormesh + COI + band平均のみ） ----
        fig = plt.figure(figsize=(12, 7))
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.18)

        ax = fig.add_subplot(gs[0, 0])
        pcm = ax.pcolormesh(t_sec, period, WCTm, shading="auto")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_ylabel("Period [s] (log)")
        ax.set_title(f"WTC (LIGHT) | {dataset} | group={group}")

        ax.plot(t_sec, coi, linewidth=1.2, label="COI")
        ax.legend(loc="upper right")

        cbar = fig.colorbar(pcm, ax=ax, pad=0.01)
        cbar.set_label("Coherence (0–1)")

        ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
        ax2.plot(t_sec, coh_band, linewidth=1.3)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_ylabel("Mean coherence\n(in band)")
        ax2.set_xlabel("Time [s]")
        ax2.grid(True, alpha=0.3)
        ax2.set_title(f"Band avg coherence: {COH_BAND_FMIN:.2f}–{COH_BAND_FMAX:.2f} Hz")

        fig.tight_layout()

        out_png = outdir / f"wtc_{dataset}_light.png"
        fig.savefig(out_png, dpi=FIG_DPI)
        plt.close(fig)
        print(f"  [OK] saved: {out_png}")

        # ---- CSV ----
        out_csv = outdir / f"coh_band_{dataset}_light.csv"
        pd.DataFrame({
            "frame_start": np.full_like(t_sec, int(frames[0]), dtype=int),
            "sample_index": np.arange(len(t_sec), dtype=int),
            "time_sec": t_sec,
            "coh_band": coh_band,
        }).to_csv(out_csv, index=False, float_format="%.6f")
        print(f"  [OK] saved: {out_csv}")


if __name__ == "__main__":
    main()
