#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch Wavelet Coherence (WTC) for 2-fish tailbeat (pose clean_all_fixedid format)

INPUT_DIR 内の CSV を一括処理し、各CSVごとに：

  1) id0 tailbeat の CWT スカログラム（log10 power）
  2) id1 tailbeat の CWT スカログラム（log10 power）
  3) WTC（wavelet coherence）スカログラム
  4) 帯域平均 coherence（赤）と kp3距離 IID（青）
     （1秒窓平均・1秒ステップ）のオーバーレイ（右軸：IID）

を「縦4段・横軸(秒)を揃えた 1枚のPNG」として出力する。

さらに全データをまとめて：
  - summary_per_dataset.csv（dataset代表値＋coh-distance相関：1秒窓ベース）
  - summary_by_group.csv（B/R/W集計）
  - window_scatter_points_1s.csv（全ウィンドウ点：距離-コヒーレンス）
  - scatter_{B,R,W,ALL}_dist_vs_coh_1s.png（散布図＋近似直線：計4枚）
    * scatter の x/y 範囲は全出力で統一（ALLのglobal範囲）
  - violin_coh_by_dist_threshold_400px.png
    * dist<400 / dist>=400 の2分割を ALL/B/R/W それぞれで並べた8カテゴリの
      ヴァイオリンプロット（ドット重ね）

依存：
  pip install pycwt
"""

import re
from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, resample_poly
from scipy.stats import pearsonr


# =========================
# ユーザ設定（ここだけ触ればOK）
# =========================
INPUT_DIR  = r"data_fixed_id"       # ←入力フォルダ
OUTPUT_DIR = r"output_wtc_light"    # ←出力フォルダ

FPS = 30.0  # 元データのフレームレート（基本 30 を想定）

# --- tailbeat 前処理（任意）---
APPLY_LOWPASS = True
LP_CUTOFF_HZ = 8.0
LP_ORDER = 3

# --- 軽量化：必要ならダウンサンプル ---
# ※「1秒=30frame」を厳密に保ちたいなら None 推奨
TARGET_FS = None

# --- 解析帯域（Hz）---
FMIN_HZ = 0.01
FMAX_HZ = 8.0

# 帯域平均 coherence（下段の線）の帯域（Hz）
COH_BAND_FMIN = 0.01
COH_BAND_FMAX = 8.0

# WTC/CWT 解像度（小さいほど細かいが遅い）
DJ = 1 / 8

# 画像出力 dpi
SAVE_DPI = 250

# 距離・cohの窓（秒）とステップ（秒）
WIN_SEC  = 1.0
STEP_SEC = 1.0   # ← fs=30 なら「30フレーム(=1秒)ステップ」相当（非重複）

# プロット色（ユーザー指定）
COH_COLOR  = "red"
IID_COLOR  = "blue"

# scatter 縦軸レンジ（coherence は原理的に 0..1）
SCATTER_YLIM = (0.0, 1.0)

# Violin の距離しきい値（px）
DIST_THR_PX = 400.0

# CSV columns
KP0_X_COL = "kp0_x"; KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"; KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"; KP5_Y_COL = "kp5_y"


# =========================
# Utility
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


def detect_group_from_name(name: str) -> str:
    if "-B-" in name or "_B_" in name: return "B"
    if "-R-" in name or "_R_" in name: return "R"
    if "-W-" in name or "_W_" in name: return "W"
    return "Unknown"


def extract_dataset_name(stem: str) -> str:
    m = re.search(r"yolo_pose_track_(.+?)_(all|clean)_fixedid", stem)
    if m: return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_clean_all_fixedid", stem)
    if m: return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_all_fixedid", stem)
    if m: return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_", stem)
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


def _series_on_full(dfi: pd.DataFrame, frames_full: np.ndarray, col: str) -> np.ndarray:
    s = pd.Series(dfi[col].to_numpy(dtype=float), index=dfi.index.values, dtype=float)
    s = s.reindex(frames_full)
    s = s.interpolate(method="linear", limit_direction="both").ffill().bfill()
    return s.to_numpy(dtype=float)


def build_continuous_pair_series(df: pd.DataFrame, frame_col="frame_num"):
    """
    track_id 0/1 を同じ連続フレーム軸に揃える。
    欠損フレームは線形補間（両端は forward/back fill）。
    返り値：frames_full, tailbeat0, tailbeat1, dist_kp3
    """
    df0 = df[df["track_id"] == 0].copy()
    df1 = df[df["track_id"] == 1].copy()
    if len(df0) == 0 or len(df1) == 0:
        return None

    df0 = df0.sort_values(frame_col).set_index(frame_col)
    df1 = df1.sort_values(frame_col).set_index(frame_col)

    fmin = max(int(df0.index.min()), int(df1.index.min()))
    fmax = min(int(df0.index.max()), int(df1.index.max()))
    if fmax - fmin + 1 < 60:
        return None

    frames_full = np.arange(fmin, fmax + 1, dtype=int)

    tb0 = compute_tailbeat_from_df(df0.reset_index())
    tb1 = compute_tailbeat_from_df(df1.reset_index())
    s0 = pd.Series(tb0, index=df0.index.values, dtype=float).reindex(frames_full)
    s1 = pd.Series(tb1, index=df1.index.values, dtype=float).reindex(frames_full)
    s0 = s0.interpolate("linear", limit_direction="both").ffill().bfill()
    s1 = s1.interpolate("linear", limit_direction="both").ffill().bfill()
    x = s0.to_numpy(dtype=float)
    y = s1.to_numpy(dtype=float)

    x0 = _series_on_full(df0, frames_full, KP3_X_COL)
    y0 = _series_on_full(df0, frames_full, KP3_Y_COL)
    x1 = _series_on_full(df1, frames_full, KP3_X_COL)
    y1 = _series_on_full(df1, frames_full, KP3_Y_COL)
    dist = np.sqrt((x0 - x1)**2 + (y0 - y1)**2)

    return frames_full, x, y, dist


def downsample_if_needed(frames, x, y, dist, fs, fs_target):
    """resample_poly でダウンサンプル（必要なら）。dist も同じ時間軸に合わせる。"""
    if fs_target is None:
        return frames, x, y, dist, float(fs)

    fs_target = float(fs_target)
    if fs_target >= fs:
        return frames, x, y, dist, float(fs)

    if fs_target <= 2.0 * FMAX_HZ:
        raise ValueError(f"TARGET_FS must be > 2*FMAX_HZ. TARGET_FS={fs_target}, FMAX_HZ={FMAX_HZ}")

    x_f = lowpass(x, cutoff_hz=0.45 * fs_target, fs=fs, order=3)
    y_f = lowpass(y, cutoff_hz=0.45 * fs_target, fs=fs, order=3)
    d_f = lowpass(dist, cutoff_hz=0.45 * fs_target, fs=fs, order=3)

    frac = Fraction(fs_target / fs).limit_denominator(200)
    up, down = frac.numerator, frac.denominator

    x_ds = resample_poly(x_f, up, down)
    y_ds = resample_poly(y_f, up, down)
    d_ds = resample_poly(d_f, up, down)

    n = min(len(x_ds), len(y_ds), len(d_ds))
    x_ds = x_ds[:n]; y_ds = y_ds[:n]; d_ds = d_ds[:n]

    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    frames_ds = frames[idx]

    fs_new = fs * up / down
    return frames_ds, x_ds, y_ds, d_ds, float(fs_new)


def safe_wct_call(wavelet_mod, x, y, dt, dj, s0, J, wavelet_obj):
    out = wavelet_mod.wct(
        x, y, dt,
        dj=dj, s0=s0, J=J,
        sig=False,
        wavelet=wavelet_obj,
        normalize=True,
    )
    if isinstance(out, tuple) and len(out) == 4:
        return out
    if isinstance(out, tuple) and len(out) >= 5:
        return out[:4]
    raise RuntimeError(f"Unexpected return from pycwt.wct: type={type(out)}")


def safe_cwt_call(wavelet_mod, x, dt, dj, s0, J, wavelet_obj):
    out = wavelet_mod.cwt(x, dt, dj=dj, s0=s0, J=J, wavelet=wavelet_obj)
    if not isinstance(out, tuple) or len(out) < 4:
        raise RuntimeError("Unexpected return from pycwt.cwt")
    W = out[0]
    scales = out[1]
    freqs = out[2]
    coi = out[3]
    return W, scales, freqs, coi


def edges_from_centers(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.array([x[0]-0.5, x[0]+0.5], dtype=float)
    e = np.empty(len(x) + 1, dtype=float)
    e[1:-1] = 0.5 * (x[:-1] + x[1:])
    e[0] = x[0] - 0.5 * (x[1] - x[0])
    e[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return e


def edges_from_period_centers(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.maximum(p, 1e-12)
    if len(p) < 2:
        return np.array([p[0]/np.sqrt(2), p[0]*np.sqrt(2)], dtype=float)
    e = np.empty(len(p) + 1, dtype=float)
    e[1:-1] = np.sqrt(p[:-1] * p[1:])
    e[0] = p[0]**2 / e[1]
    e[-1] = p[-1]**2 / e[-2]
    return e


def window_mean_stride(x: np.ndarray, w: int, step: int):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= 0 or w <= 0 or step <= 0:
        return np.array([], float), np.array([], int), np.array([], int)

    starts = np.arange(0, n - w + 1, step, dtype=int)
    ends = starts + w
    means = np.empty(len(starts), dtype=float)
    for i, (s, e) in enumerate(zip(starts, ends)):
        seg = x[s:e]
        means[i] = np.nanmean(seg) if np.any(np.isfinite(seg)) else np.nan
    return means, starts, ends


def _compute_global_scatter_xlim(df_w: pd.DataFrame):
    """scatterのx軸レンジを全グループで統一するため、ALLから決める。"""
    x = df_w["dist_1s"].to_numpy(dtype=float)
    m = np.isfinite(x)
    if np.sum(m) == 0:
        return None
    xmin = float(np.nanmin(x[m]))
    xmax = float(np.nanmax(x[m]))
    if np.isclose(xmin, xmax):
        pad = 1.0
    else:
        pad = 0.05 * (xmax - xmin)
    return (xmin - pad, xmax + pad)


def save_scatter_with_fit(df_pts: pd.DataFrame, out_png: Path, title: str, xlim=None, ylim=None):
    """
    df_pts: columns must contain ['dist_1s', 'coh_1s']
    scatter 範囲は xlim/ylim で固定可能（全出力で統一したい場合に使う）
    """
    x = df_pts["dist_1s"].to_numpy(dtype=float)
    y = df_pts["coh_1s"].to_numpy(dtype=float)
    m = np.isfinite(x) & np.isfinite(y)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.scatter(x[m], y[m], s=14, alpha=0.25)
    ax.set_xlabel("Mean kp3 distance (1 s window, step=1 s) [px]")
    ax.set_ylabel(f"Mean coherence in band (1 s window) [{COH_BAND_FMIN:.2f}-{COH_BAND_FMAX:.2f} Hz]")
    ax.grid(True, alpha=0.3)

    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])

    n = int(np.sum(m))
    if n >= 5:
        a, b = np.polyfit(x[m], y[m], 1)
        if xlim is not None:
            xline = np.linspace(xlim[0], xlim[1], 200)
        else:
            xline = np.linspace(np.nanmin(x[m]), np.nanmax(x[m]), 200)
        yline = a * xline + b
        ax.plot(xline, yline, linewidth=2.0)

        r, p = pearsonr(x[m], y[m])
        ax.set_title(f"{title}\nN={n}  fit: y={a:.3g}x+{b:.3g}  Pearson r={r:.3f}, p={p:.2g}")
    else:
        ax.set_title(f"{title}\nN={n} (not enough points)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def save_violin_coh_by_dist_groups(df_w: pd.DataFrame, out_png: Path, thr_px: float = 400.0):
    """
    指定しきい値 thr_px で dist を under/over に分割し、
    以下8カテゴリを横並びで mean coherence のヴァイオリン＋ドットを描く。

    1. ALL_u: all windows with dist < thr
    2. ALL_o: all windows with dist >= thr
    3. B_u
    4. B_o
    5. R_u
    6. R_o
    7. W_u
    8. W_o
    """
    # 有効点のみ
    df = df_w.copy()
    df = df[np.isfinite(df["dist_1s"].to_numpy(float)) & np.isfinite(df["coh_1s"].to_numpy(float))].copy()

    order = ["ALL_u", "ALL_o", "B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    data = {k: np.array([], dtype=float) for k in order}

    # under/over（重複を避けるため under: <, over: >=）
    under = df["dist_1s"] < thr_px
    over  = df["dist_1s"] >= thr_px

    data["ALL_u"] = df.loc[under, "coh_1s"].to_numpy(dtype=float)
    data["ALL_o"] = df.loc[over,  "coh_1s"].to_numpy(dtype=float)

    for g in ["B", "R", "W"]:
        dfg = df[df["group"] == g]
        data[f"{g}_u"] = dfg.loc[dfg["dist_1s"] <  thr_px, "coh_1s"].to_numpy(dtype=float)
        data[f"{g}_o"] = dfg.loc[dfg["dist_1s"] >= thr_px, "coh_1s"].to_numpy(dtype=float)

    # plot
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(1, 1, 1)

    positions = np.arange(1, len(order) + 1, dtype=float)

    # violin（n>=2 のカテゴリだけ描画）
    pos_v = []
    arr_v = []
    for i, k in enumerate(order):
        y = data[k]
        y = y[np.isfinite(y)]
        if len(y) >= 2:
            pos_v.append(positions[i])
            arr_v.append(y)

    if len(arr_v) > 0:
        parts = ax.violinplot(
            arr_v,
            positions=pos_v,
            widths=0.8,
            showmeans=False,
            showmedians=True,
            showextrema=False,
        )
        # 見やすさだけ調整（過度な指定はしない）
        for b in parts["bodies"]:
            b.set_alpha(0.35)
        if "cmedians" in parts:
            parts["cmedians"].set_linewidth(2.0)

    # dots（全カテゴリ）
    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        y = data[k]
        y = y[np.isfinite(y)]
        if len(y) == 0:
            continue
        xj = positions[i] + rng.uniform(-0.18, 0.18, size=len(y))
        ax.scatter(xj, y, s=14, alpha=0.35, linewidths=0)

        # N 表示
        ax.text(positions[i], 1.02, f"N={len(y)}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(positions)
    ax.set_xticklabels(order, rotation=0)
    ax.set_ylabel(f"Mean coherence in band [{COH_BAND_FMIN:.2f}-{COH_BAND_FMAX:.2f} Hz]")
    ax.set_ylim(SCATTER_YLIM[0], SCATTER_YLIM[1])
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(f"Mean coherence by distance groups (threshold = {thr_px:.0f} px; under: <thr, over: ≥thr)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


# =========================
# Main
# =========================
def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "png").mkdir(exist_ok=True)
    (outdir / "timeseries").mkdir(exist_ok=True)
    (outdir / "scatter").mkdir(exist_ok=True)

    csvs = sorted(Path(INPUT_DIR).glob("yolo_pose_track_*_all_fixedid.csv"))
    csvs += sorted(Path(INPUT_DIR).glob("yolo_pose_track_*_clean_all_fixedid.csv"))
    if not csvs:
        csvs = sorted(Path(INPUT_DIR).glob("*.csv"))

    if not csvs:
        print(f"[WARN] CSV が見つかりません: {INPUT_DIR}")
        return

    try:
        import pycwt as wavelet
    except ImportError:
        print("[ERROR] pycwt が見つかりません。以下で導入してください:\n  pip install pycwt")
        return

    wobj = wavelet.Morlet(6)

    rows_summary = []
    rows_window_pts = []

    for csv_path in csvs:
        print(f"[INFO] processing: {csv_path.name}")
        df = pd.read_csv(csv_path)

        if "track_id" not in df.columns:
            print("  [SKIP] track_id カラムなし")
            continue
        need = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        if any(c not in df.columns for c in need):
            print("  [SKIP] 必須kpカラム不足")
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        built = build_continuous_pair_series(df, frame_col="frame_num")
        if built is None:
            print("  [SKIP] 連続フレーム系列の構築に失敗（短い/欠損多い）")
            continue

        frames, x, y, dist = built
        fs = float(FPS)

        if APPLY_LOWPASS:
            x = lowpass(x, LP_CUTOFF_HZ, fs, order=LP_ORDER)
            y = lowpass(y, LP_CUTOFF_HZ, fs, order=LP_ORDER)

        frames, x, y, dist, fs_used = downsample_if_needed(frames, x, y, dist, fs, TARGET_FS)
        dt = 1.0 / fs_used

        if TARGET_FS is not None and abs(fs_used - FPS) > 1e-6:
            print(f"  [NOTE] fs_used={fs_used:.3f} (TARGET_FS) なので「30frame=1秒」が厳密一致しません。"
                  f" 1秒窓は w=round(fs_used*1s), step=round(fs_used*1s) で処理します。")

        # スケール設定
        period_min = 1.0 / float(FMAX_HZ)
        period_max = 1.0 / float(FMIN_HZ)
        fourier_factor = wobj.flambda()
        s0 = period_min / fourier_factor
        J = int(np.ceil(np.log2((period_max / fourier_factor) / s0) / DJ))
        J = max(J, 10)

        # CWT
        W0, _, freq0, coi0 = safe_cwt_call(wavelet, x, dt, DJ, s0, J, wobj)
        W1, _, freq1, coi1 = safe_cwt_call(wavelet, y, dt, DJ, s0, J, wobj)

        W0 = np.asarray(W0); W1 = np.asarray(W1)
        freq0 = np.asarray(freq0, dtype=float)
        freq1 = np.asarray(freq1, dtype=float)
        coi0  = np.asarray(coi0, dtype=float)
        coi1  = np.asarray(coi1, dtype=float)

        period0 = 1.0 / np.maximum(freq0, 1e-12)
        period1 = 1.0 / np.maximum(freq1, 1e-12)

        # WTC
        WCT, aWCT, coi, freq = safe_wct_call(wavelet, x, y, dt, DJ, s0, J, wobj)
        WCT = np.asarray(WCT, dtype=float)
        freq = np.asarray(freq, dtype=float)
        coi  = np.asarray(coi,  dtype=float)
        period = 1.0 / np.maximum(freq, 1e-12)

        # 時間軸（秒）
        t_sec = (frames - frames[0]) / fs_used

        # COI mask（CWT）
        mask0 = period0[:, None] > coi0[None, :]
        mask1 = period1[:, None] > coi1[None, :]
        pow0m = np.ma.array(np.log10(np.abs(W0)**2 + 1e-12), mask=mask0)
        pow1m = np.ma.array(np.log10(np.abs(W1)**2 + 1e-12), mask=mask1)

        # COI mask（WTC）
        mask_coi = period[:, None] > coi[None, :]
        WCTm = np.ma.array(WCT, mask=mask_coi)

        # 帯域平均 coherence（COI内）
        band = (freq >= COH_BAND_FMIN) & (freq <= COH_BAND_FMAX)
        if np.any(band):
            W_band = np.ma.array(WCTm[band, :], mask=WCTm[band, :].mask)
            coh_band = np.ma.mean(W_band, axis=0).filled(np.nan)
        else:
            coh_band = np.full_like(t_sec, np.nan, dtype=float)

        # 1秒窓（非重複）
        w = int(max(1, round(fs_used * WIN_SEC)))
        step = int(max(1, round(fs_used * STEP_SEC)))
        coh_win, st, ed = window_mean_stride(coh_band, w=w, step=step)
        dist_win, _, _  = window_mean_stride(dist,     w=w, step=step)

        center_idx = (st + ed - 1) // 2
        center_idx = np.clip(center_idx, 0, len(t_sec) - 1)
        t_win = t_sec[center_idx]

        # 代表値
        coh_valid = coh_win[np.isfinite(coh_win)]
        coh_mean = float(np.nanmean(coh_valid)) if len(coh_valid) else np.nan
        coh_med  = float(np.nanmedian(coh_valid)) if len(coh_valid) else np.nan
        coh_p90  = float(np.nanpercentile(coh_valid, 90)) if len(coh_valid) else np.nan
        frac_gt05 = float(np.mean(coh_valid > 0.5)) if len(coh_valid) else np.nan

        d_valid = dist_win[np.isfinite(dist_win)]
        dist_mean = float(np.nanmean(d_valid)) if len(d_valid) else np.nan
        dist_med  = float(np.nanmedian(d_valid)) if len(d_valid) else np.nan

        # 相関（1秒窓）
        m_cd = np.isfinite(coh_win) & np.isfinite(dist_win)
        if np.sum(m_cd) >= 5:
            r_cd, p_cd = pearsonr(coh_win[m_cd], dist_win[m_cd])
            r_cd = float(r_cd); p_cd = float(p_cd)
        else:
            r_cd = np.nan; p_cd = np.nan

        dataset = extract_dataset_name(csv_path.stem)
        group = detect_group_from_name(dataset)

        # ===== 4段 図 =====
        fig = plt.figure(figsize=(12, 14), constrained_layout=True)
        gs = fig.add_gridspec(4, 1, height_ratios=[2.2, 2.2, 2.2, 1.4])

        t_edges = edges_from_centers(t_sec)

        # (1) id0
        ax0 = fig.add_subplot(gs[0, 0])
        p0_edges = edges_from_period_centers(period0)
        pcm0 = ax0.pcolormesh(t_edges, p0_edges, pow0m, shading="auto")
        ax0.set_yscale("log"); ax0.invert_yaxis()
        ax0.set_ylabel("Period [s] (log)")
        ax0.set_title(f"CWT power (log10) | id0 tailbeat | {dataset} | group={group}")
        ax0.plot(t_sec, coi0, linewidth=1.2, label="COI")
        ax0.legend(loc="upper right")
        cbar0 = fig.colorbar(pcm0, ax=ax0, pad=0.01)
        cbar0.set_label("log10 Power")

        # (2) id1
        ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
        p1_edges = edges_from_period_centers(period1)
        pcm1 = ax1.pcolormesh(t_edges, p1_edges, pow1m, shading="auto")
        ax1.set_yscale("log"); ax1.invert_yaxis()
        ax1.set_ylabel("Period [s] (log)")
        ax1.set_title(f"CWT power (log10) | id1 tailbeat | {dataset} | group={group}")
        ax1.plot(t_sec, coi1, linewidth=1.2, label="COI")
        ax1.legend(loc="upper right")
        cbar1 = fig.colorbar(pcm1, ax=ax1, pad=0.01)
        cbar1.set_label("log10 Power")

        # (3) WTC
        ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
        p_edges = edges_from_period_centers(period)
        pcm2 = ax2.pcolormesh(t_edges, p_edges, WCTm, shading="auto")
        ax2.set_yscale("log"); ax2.invert_yaxis()
        ax2.set_ylabel("Period [s] (log)")
        ax2.set_title(f"WTC (coherence) | {dataset} | group={group}")
        ax2.plot(t_sec, coi, linewidth=1.2, label="COI")
        ax2.legend(loc="upper right")
        cbar2 = fig.colorbar(pcm2, ax=ax2, pad=0.01)
        cbar2.set_label("Coherence (0–1)")

        # (4) coherence + IID（色指定）
        ax3 = fig.add_subplot(gs[3, 0], sharex=ax0)
        l1, = ax3.plot(
            t_win, coh_win, linewidth=1.6, marker="o", markersize=3.0,
            color=COH_COLOR,
            label=f"Mean coherence ({WIN_SEC:g}s, step={STEP_SEC:g}s)"
        )
        ax3.set_ylim(0.0, 1.0)
        ax3.set_ylabel("Mean coherence\n(in band)")
        ax3.set_xlabel("Time [s]")
        ax3.grid(True, alpha=0.3)

        ax3r = ax3.twinx()
        l2, = ax3r.plot(
            t_win, dist_win, linewidth=1.4, marker="o", markersize=3.0,
            color=IID_COLOR, alpha=0.9,
            label=f"IID (kp3 distance) ({WIN_SEC:g}s, step={STEP_SEC:g}s)"
        )
        ax3r.set_ylabel("Mean IID [px]")

        ax3.set_title(
            f"Band avg coherence: {COH_BAND_FMIN:.2f}–{COH_BAND_FMAX:.2f} Hz"
            f" | mean={coh_mean:.3f}  p90={coh_p90:.3f}  frac>0.5={frac_gt05:.3f}"
            f" | corr(coh,IID) r={r_cd:.3f} p={p_cd:.2g}"
        )
        ax3.legend(handles=[l1, l2], loc="upper left")

        ax0.set_xlim(t_sec[0], t_sec[-1])

        out_png = outdir / "png" / f"wtc_{dataset}_4panel_light.png"
        fig.savefig(out_png, dpi=SAVE_DPI)
        plt.close(fig)
        print(f"  [OK] saved: {out_png}")

        # ===== window系列CSV =====
        out_csv = outdir / "timeseries" / f"coh_dist_win_{dataset}_1s.csv"
        pd.DataFrame({
            "dataset": dataset,
            "group": group,
            "win_index": np.arange(len(t_win), dtype=int),
            "sample_start": st,
            "sample_end_excl": ed,
            "frame_start": frames[st],
            "frame_end_incl": frames[np.clip(ed - 1, 0, len(frames) - 1)],
            "time_center_sec": t_win,
            "coh_1s": coh_win,
            "dist_1s": dist_win,
        }).to_csv(out_csv, index=False, float_format="%.6f")
        print(f"  [OK] saved: {out_csv}")

        # 散布図用
        if np.any(m_cd):
            rows_window_pts.append(pd.DataFrame({
                "dataset": dataset,
                "group": group,
                "time_sec": t_win[m_cd],
                "dist_1s": dist_win[m_cd],
                "coh_1s": coh_win[m_cd],
            }))

        # summary row
        rows_summary.append({
            "dataset": dataset,
            "group": group,
            "n_windows": int(len(t_win)),
            "duration_sec": float(t_sec[-1] - t_sec[0]) if len(t_sec) else np.nan,
            "fs_used": float(fs_used),
            "win_sec": float(WIN_SEC),
            "step_sec": float(STEP_SEC),

            "coh_mean_1s": coh_mean,
            "coh_median_1s": coh_med,
            "coh_p90_1s": coh_p90,
            "coh_frac_gt_0.5_1s": frac_gt05,

            "kp3_dist_mean_1s": dist_mean,
            "kp3_dist_median_1s": dist_med,

            "corr_coh_dist_r_1s": r_cd,
            "corr_coh_dist_p_1s": p_cd,
        })

    # ===== 全体 summary =====
    if not rows_summary:
        print("[WARN] summary を作れませんでした（処理対象が無い）")
        return

    df_sum = pd.DataFrame(rows_summary)
    out_sum = outdir / "summary_per_dataset.csv"
    df_sum.to_csv(out_sum, index=False, float_format="%.6f")
    print(f"[OK] saved: {out_sum}")

    df_grp = (df_sum
              .groupby("group", dropna=False)
              .agg(
                  n=("dataset", "count"),
                  coh_mean=("coh_mean_1s", "mean"),
                  coh_median=("coh_mean_1s", "median"),
                  coh_p90_mean=("coh_p90_1s", "mean"),
                  frac_gt05_mean=("coh_frac_gt_0.5_1s", "mean"),
                  dist_mean=("kp3_dist_mean_1s", "mean"),
                  corr_r_mean=("corr_coh_dist_r_1s", "mean"),
              )
              .reset_index())
    out_grp = outdir / "summary_by_group.csv"
    df_grp.to_csv(out_grp, index=False, float_format="%.6f")
    print(f"[OK] saved: {out_grp}")

    # ===== scatter（範囲統一）+ violin追加 =====
    if not rows_window_pts:
        print("[WARN] window scatter points が作れませんでした。")
        return

    df_w = pd.concat(rows_window_pts, ignore_index=True)
    out_wcsv = outdir / "window_scatter_points_1s.csv"
    df_w.to_csv(out_wcsv, index=False, float_format="%.6f")
    print(f"[OK] saved: {out_wcsv}")

    global_xlim = _compute_global_scatter_xlim(df_w)
    if global_xlim is None:
        print("[WARN] scatter 用の dist 範囲が決められませんでした（distが全てNaNなど）")
        return

    # ALL
    save_scatter_with_fit(
        df_w,
        outdir / "scatter" / "scatter_ALL_dist_vs_coh_1s.png",
        title="ALL groups: distance vs coherence (1 s window, step=1 s)",
        xlim=global_xlim,
        ylim=SCATTER_YLIM
    )
    print(f"[OK] saved: {outdir / 'scatter' / 'scatter_ALL_dist_vs_coh_1s.png'}")

    # B/R/W（ALL と同じ x/y 範囲）
    for g in ["B", "R", "W"]:
        dfg = df_w[df_w["group"] == g].copy()
        if len(dfg) == 0:
            print(f"[WARN] group {g}: no points")
            continue
        save_scatter_with_fit(
            dfg,
            outdir / "scatter" / f"scatter_{g}_dist_vs_coh_1s.png",
            title=f"Group {g}: distance vs coherence (1 s window, step=1 s)",
            xlim=global_xlim,
            ylim=SCATTER_YLIM
        )
        print(f"[OK] saved: {outdir / 'scatter' / f'scatter_{g}_dist_vs_coh_1s.png'}")

    # ★追加：距離 400px で分けたヴァイオリン＋ドット（8カテゴリ）
    out_violin = outdir / "scatter" / f"violin_coh_by_dist_threshold_{int(DIST_THR_PX)}px.png"
    save_violin_coh_by_dist_groups(df_w, out_violin, thr_px=DIST_THR_PX)
    print(f"[OK] saved: {out_violin}")


if __name__ == "__main__":
    main()
