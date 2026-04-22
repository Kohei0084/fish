#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch Wavelet Coherence (WTC) for 2-fish tailbeat (pose clean_all_fixedid format)

追加機能（今回）：
  - 各個体の heading（kp3→kp0 の角度）をフレームごとに算出
  - 2個体間の Δheading（0〜180 deg）をフレームごとに算出
  - Δheading を 1秒窓（step=1秒）で平均（dheading_1s_deg）
  - (B/R/W)×(under/over) 群ごとに
      x=mean Δheading（窓平均）, y=mean coherence（窓平均）
    の散布図を出力

既存出力：
  - summary_per_dataset.csv
  - summary_by_group.csv
  - window_scatter_points_1s.csv（←dheading_1s_deg列を追加）
  - scatter_{B,R,W,ALL}_distlog10_vs_coh_1s.png（距離 vs coherence）
  - violin_coh_by_dist_threshold_400px.png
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
OUTPUT_DIR = r"output_wtc_light_log_dheading_sig"    # ←出力フォルダ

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

# 距離・coh・Δheading の窓（秒）とステップ（秒）
WIN_SEC  = 1.0
STEP_SEC = 1.0

# 下段（4段目）の色（ユーザー指定）
COH_COLOR  = "red"
IID_COLOR  = "blue"

# scatter 縦軸レンジ（coherence は 0..1）
SCATTER_YLIM = (0.0, 1.0)

# 距離しきい値（px）※線形距離で under/over 分割に使用
DIST_THR_PX = 400.0

# ★ scatter の距離は log10(distance[px]) に統一
USE_LOG10_DISTANCE = True
LOG10_EPS = 1e-6

# ★ scatter 右軸ヒストの bin 数
HIST_BINS = 100

# グループ色（指定）
GROUP_COLORS = {
    "B": "blue",
    "R": "red",
    "W": "gray",
    "Unknown": "black",
}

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


def _heading_deg_from_kp3_to_kp0(x3, y3, x0, y0) -> np.ndarray:
    """heading in [0,360) deg from kp3->kp0."""
    dx = np.asarray(x0, float) - np.asarray(x3, float)
    dy = np.asarray(y0, float) - np.asarray(y3, float)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    return ang


def _delta_heading_0_180_deg(h0, h1) -> np.ndarray:
    """Δheading in [0,180] deg (smallest circular difference)."""
    h0 = np.asarray(h0, float)
    h1 = np.asarray(h1, float)
    d = np.abs(h0 - h1) % 360.0
    d = np.where(d > 180.0, 360.0 - d, d)
    return d


def build_continuous_pair_series(df: pd.DataFrame, frame_col="frame_num"):
    """
    track_id 0/1 を同じ連続フレーム軸に揃える。
    欠損フレームは線形補間（両端は forward/back fill）。
    返り値：frames_full, tailbeat0, tailbeat1, dist_kp3, dheading_deg(0-180)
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

    # tailbeat (interp on full)
    tb0 = compute_tailbeat_from_df(df0.reset_index())
    tb1 = compute_tailbeat_from_df(df1.reset_index())
    s0 = pd.Series(tb0, index=df0.index.values, dtype=float).reindex(frames_full)
    s1 = pd.Series(tb1, index=df1.index.values, dtype=float).reindex(frames_full)
    s0 = s0.interpolate("linear", limit_direction="both").ffill().bfill()
    s1 = s1.interpolate("linear", limit_direction="both").ffill().bfill()
    x = s0.to_numpy(dtype=float)
    y = s1.to_numpy(dtype=float)

    # kp3 for dist
    x3_0 = _series_on_full(df0, frames_full, KP3_X_COL)
    y3_0 = _series_on_full(df0, frames_full, KP3_Y_COL)
    x3_1 = _series_on_full(df1, frames_full, KP3_X_COL)
    y3_1 = _series_on_full(df1, frames_full, KP3_Y_COL)
    dist = np.sqrt((x3_0 - x3_1)**2 + (y3_0 - y3_1)**2)

    # heading for each fish (kp3->kp0)
    x0_0 = _series_on_full(df0, frames_full, KP0_X_COL)
    y0_0 = _series_on_full(df0, frames_full, KP0_Y_COL)
    x0_1 = _series_on_full(df1, frames_full, KP0_X_COL)
    y0_1 = _series_on_full(df1, frames_full, KP0_Y_COL)

    h0 = _heading_deg_from_kp3_to_kp0(x3_0, y3_0, x0_0, y0_0)
    h1 = _heading_deg_from_kp3_to_kp0(x3_1, y3_1, x0_1, y0_1)
    dheading = _delta_heading_0_180_deg(h0, h1)

    return frames_full, x, y, dist, dheading


def downsample_if_needed(frames, x, y, dist, dheading, fs, fs_target):
    """
    resample_poly でダウンサンプル（必要なら）
    dist と Δheading も同じ時間軸に合わせる。
    """
    if fs_target is None:
        return frames, x, y, dist, dheading, float(fs)

    fs_target = float(fs_target)
    if fs_target >= fs:
        return frames, x, y, dist, dheading, float(fs)

    if fs_target <= 2.0 * FMAX_HZ:
        raise ValueError(f"TARGET_FS must be > 2*FMAX_HZ. TARGET_FS={fs_target}, FMAX_HZ={FMAX_HZ}")

    # anti-alias
    x_f = lowpass(x, cutoff_hz=0.45 * fs_target, fs=fs, order=3)
    y_f = lowpass(y, cutoff_hz=0.45 * fs_target, fs=fs, order=3)
    d_f = lowpass(dist, cutoff_hz=0.45 * fs_target, fs=fs, order=3)
    # Δheading は 0..180 の実数系列として扱い、同様にlowpassしてresample
    h_f = lowpass(dheading, cutoff_hz=0.45 * fs_target, fs=fs, order=3)

    frac = Fraction(fs_target / fs).limit_denominator(200)
    up, down = frac.numerator, frac.denominator

    x_ds = resample_poly(x_f, up, down)
    y_ds = resample_poly(y_f, up, down)
    d_ds = resample_poly(d_f, up, down)
    h_ds = resample_poly(h_f, up, down)

    n = min(len(x_ds), len(y_ds), len(d_ds), len(h_ds))
    x_ds = x_ds[:n]; y_ds = y_ds[:n]; d_ds = d_ds[:n]; h_ds = h_ds[:n]

    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    frames_ds = frames[idx]

    fs_new = fs * up / down
    return frames_ds, x_ds, y_ds, d_ds, h_ds, float(fs_new)


def safe_wct_call(wavelet_mod, x, y, dt, dj, s0, J, wavelet_obj):
    out = wavelet_mod.wct(
        x, y, dt,
        dj=dj, s0=s0, J=J,
        sig=True,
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


def _dist_to_x(dist: np.ndarray) -> np.ndarray:
    """距離(px)→scatterのx値。USE_LOG10_DISTANCE=Trueなら log10(distance)。"""
    dist = np.asarray(dist, dtype=float)
    if USE_LOG10_DISTANCE:
        x = np.full_like(dist, np.nan, dtype=float)
        m = dist > 0
        x[m] = np.log10(np.maximum(dist[m], LOG10_EPS))
        return x
    else:
        return dist


def _compute_global_scatter_xlim(df_w: pd.DataFrame):
    dist = df_w["dist_1s"].to_numpy(dtype=float)
    x = _dist_to_x(dist)
    m = np.isfinite(x)
    if np.sum(m) == 0:
        return None
    xmin = float(np.nanmin(x[m]))
    xmax = float(np.nanmax(x[m]))
    pad = 0.1 if np.isclose(xmin, xmax) else 0.05 * (xmax - xmin)
    return (xmin - pad, xmax + pad)


def _hist_line(axr, xvals, xlim, bins, color, label=None, alpha=0.20, lw=2.0):
    xvals = np.asarray(xvals, dtype=float)
    m = np.isfinite(xvals)
    xvals = xvals[m]
    if len(xvals) == 0:
        return None

    edges = np.linspace(xlim[0], xlim[1], bins + 1)
    counts, _ = np.histogram(xvals, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h, = axr.plot(centers, counts, color=color, alpha=alpha, linewidth=lw, label=label)
    return h


def save_scatter_group_with_hist(df_pts: pd.DataFrame, out_png: Path, title_prefix: str,
                                 group: str, xlim, ylim):
    color = GROUP_COLORS.get(group, "black")

    dist = df_pts["dist_1s"].to_numpy(dtype=float)
    coh  = df_pts["coh_1s"].to_numpy(dtype=float)
    x = _dist_to_x(dist)
    y = coh
    m = np.isfinite(x) & np.isfinite(y)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.scatter(x[m], y[m], s=16, alpha=0.28, linewidths=0, color=color)

    n = int(np.sum(m))
    if n >= 5:
        a, b = np.polyfit(x[m], y[m], 1)
        xline = np.linspace(xlim[0], xlim[1], 200)
        yline = a * xline + b
        ax.plot(xline, yline, linewidth=2.8, color=color)

        r, p = pearsonr(x[m], y[m])
        ax.set_title(f"{title_prefix}\nN={n}  fit: y={a:.3g}x+{b:.3g}   Pearson r={r:.3f}, p={p:.2g}")
    else:
        ax.set_title(f"{title_prefix}\nN={n} (not enough points)")

    xlabel = "log10 Mean kp3 distance (1 s window) [px]" if USE_LOG10_DISTANCE else "Mean kp3 distance (1 s window) [px]"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Mean coherence in band (1 s window) [{COH_BAND_FMIN:.2f}-{COH_BAND_FMAX:.2f} Hz]")
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(ylim[0], ylim[1])
    ax.grid(True, alpha=0.3)

    axr = ax.twinx()
    h = _hist_line(axr, x[m], xlim=xlim, bins=HIST_BINS, color=color, label="Distance hist", alpha=0.18, lw=2.2)
    axr.set_ylabel("Count (distance windows)")

    handles, labels = [], []
    if h is not None:
        handles.append(h); labels.append("Distance hist (line)")
    ax.legend(handles, labels, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def save_scatter_all_colored_with_hist(df_w: pd.DataFrame, out_png: Path, title_prefix: str,
                                       xlim, ylim):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    dist_all = df_w["dist_1s"].to_numpy(dtype=float)
    coh_all  = df_w["coh_1s"].to_numpy(dtype=float)
    x_all = _dist_to_x(dist_all)
    y_all = coh_all
    m_all = np.isfinite(x_all) & np.isfinite(y_all)

    for g in ["B", "R", "W"]:
        dfg = df_w[df_w["group"] == g]
        if len(dfg) == 0:
            continue
        x = _dist_to_x(dfg["dist_1s"].to_numpy(dtype=float))
        y = dfg["coh_1s"].to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if np.sum(m) == 0:
            continue
        ax.scatter(x[m], y[m], s=16, alpha=0.26, linewidths=0, color=GROUP_COLORS[g], label=f"{g}")

    # group fits
    for g in ["B", "R", "W"]:
        dfg = df_w[df_w["group"] == g]
        if len(dfg) == 0:
            continue
        x = _dist_to_x(dfg["dist_1s"].to_numpy(dtype=float))
        y = dfg["coh_1s"].to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if np.sum(m) >= 5:
            a, b = np.polyfit(x[m], y[m], 1)
            xline = np.linspace(xlim[0], xlim[1], 200)
            ax.plot(xline, a * xline + b, linewidth=2.4, color=GROUP_COLORS[g], alpha=0.95)

    # overall fit
    n_all = int(np.sum(m_all))
    if n_all >= 5:
        a, b = np.polyfit(x_all[m_all], y_all[m_all], 1)
        xline = np.linspace(xlim[0], xlim[1], 200)
        ax.plot(xline, a * xline + b, linewidth=2.6, color="black", linestyle="--", alpha=0.9)
        r, p = pearsonr(x_all[m_all], y_all[m_all])
        ax.set_title(f"{title_prefix}\nN={n_all}  fit: y={a:.3g}x+{b:.3g}   Pearson r={r:.3f}, p={p:.2g}")
    else:
        ax.set_title(f"{title_prefix}\nN={n_all} (not enough points)")

    xlabel = "log10 Mean kp3 distance (1 s window) [px]" if USE_LOG10_DISTANCE else "Mean kp3 distance (1 s window) [px]"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Mean coherence in band (1 s window) [{COH_BAND_FMIN:.2f}-{COH_BAND_FMAX:.2f} Hz]")
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(ylim[0], ylim[1])
    ax.grid(True, alpha=0.3)

    axr = ax.twinx()
    h_handles, h_labels = [], []
    for g in ["B", "R", "W"]:
        dfg = df_w[df_w["group"] == g]
        if len(dfg) == 0:
            continue
        x = _dist_to_x(dfg["dist_1s"].to_numpy(dtype=float))
        m = np.isfinite(x)
        if np.sum(m) == 0:
            continue
        h = _hist_line(axr, x[m], xlim=xlim, bins=HIST_BINS, color=GROUP_COLORS[g],
                       label=f"{g} hist", alpha=0.18, lw=2.2)
        if h is not None:
            h_handles.append(h)
            h_labels.append(f"{g} distance hist")
    axr.set_ylabel("Count (distance windows)")

    ax.legend(loc="upper right", title="Scatter")
    if len(h_handles) > 0:
        axr.legend(h_handles, h_labels, loc="lower right", title="Histogram")

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def save_violin_coh_by_dist_groups(df_w: pd.DataFrame, out_png: Path, thr_px: float = 400.0):
    df = df_w.copy()
    df = df[np.isfinite(df["dist_1s"].to_numpy(float)) & np.isfinite(df["coh_1s"].to_numpy(float))].copy()

    order = ["ALL_u", "ALL_o", "B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    data = {k: np.array([], dtype=float) for k in order}

    under = df["dist_1s"] < thr_px
    over  = df["dist_1s"] >= thr_px

    data["ALL_u"] = df.loc[under, "coh_1s"].to_numpy(dtype=float)
    data["ALL_o"] = df.loc[over,  "coh_1s"].to_numpy(dtype=float)

    for g in ["B", "R", "W"]:
        dfg = df[df["group"] == g]
        data[f"{g}_u"] = dfg.loc[dfg["dist_1s"] <  thr_px, "coh_1s"].to_numpy(dtype=float)
        data[f"{g}_o"] = dfg.loc[dfg["dist_1s"] >= thr_px, "coh_1s"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(1, 1, 1)
    positions = np.arange(1, len(order) + 1, dtype=float)

    pos_v, arr_v = [], []
    for i, k in enumerate(order):
        y = data[k]
        y = y[np.isfinite(y)]
        if len(y) >= 2:
            pos_v.append(positions[i])
            arr_v.append(y)

    if len(arr_v) > 0:
        parts = ax.violinplot(arr_v, positions=pos_v, widths=0.8,
                              showmeans=False, showmedians=True, showextrema=False)
        for b in parts["bodies"]:
            b.set_alpha(0.35)
        if "cmedians" in parts:
            parts["cmedians"].set_linewidth(2.0)

    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        y = data[k]
        y = y[np.isfinite(y)]
        if len(y) == 0:
            continue
        xj = positions[i] + rng.uniform(-0.18, 0.18, size=len(y))
        ax.scatter(xj, y, s=14, alpha=0.35, linewidths=0)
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


# ===== 追加：Δheading vs coherence scatter（u/o群別） =====
def save_scatter_dheading_vs_coh(df_pts: pd.DataFrame, out_png: Path, title_prefix: str, color: str):
    """
    x = mean Δheading in window [deg] (0..180)
    y = mean coherence in band (1s window)
    """
    x = df_pts["dheading_1s_deg"].to_numpy(dtype=float)
    y = df_pts["coh_1s"].to_numpy(dtype=float)
    m = np.isfinite(x) & np.isfinite(y)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.scatter(x[m], y[m], s=16, alpha=0.28, linewidths=0, color=color)

    n = int(np.sum(m))
    if n >= 5:
        a, b = np.polyfit(x[m], y[m], 1)
        xline = np.linspace(0.0, 180.0, 200)
        ax.plot(xline, a * xline + b, linewidth=2.6, color=color)

        r, p = pearsonr(x[m], y[m])
        ax.set_title(f"{title_prefix}\nN={n}  fit: y={a:.3g}x+{b:.3g}   Pearson r={r:.3f}, p={p:.2g}")
    else:
        ax.set_title(f"{title_prefix}\nN={n} (not enough points)")

    ax.set_xlabel("Mean Δheading (kp3→kp0) in window [deg] (0–180)")
    ax.set_ylabel(f"Mean coherence in band (1 s window) [{COH_BAND_FMIN:.2f}-{COH_BAND_FMAX:.2f} Hz]")
    ax.set_xlim(0.0, 180.0)
    ax.set_ylim(SCATTER_YLIM[0], SCATTER_YLIM[1])
    ax.grid(True, alpha=0.3)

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
    (outdir / "scatter_dheading").mkdir(exist_ok=True)  # ★追加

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

        frames, x, y, dist, dheading = built
        fs = float(FPS)

        if APPLY_LOWPASS:
            x = lowpass(x, LP_CUTOFF_HZ, fs, order=LP_ORDER)
            y = lowpass(y, LP_CUTOFF_HZ, fs, order=LP_ORDER)

        frames, x, y, dist, dheading, fs_used = downsample_if_needed(
            frames, x, y, dist, dheading, fs, TARGET_FS
        )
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
        dhe_win,  _, _  = window_mean_stride(dheading, w=w, step=step)  # ★追加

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

        dh_valid = dhe_win[np.isfinite(dhe_win)]
        dhe_mean = float(np.nanmean(dh_valid)) if len(dh_valid) else np.nan
        dhe_med  = float(np.nanmedian(dh_valid)) if len(dh_valid) else np.nan

        # 相関（1秒窓：coh vs dist）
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

        # (4) coherence + IID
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
            f" | meanΔheading={dhe_mean:.1f}deg"
        )
        ax3.legend(handles=[l1, l2], loc="upper left")

        ax0.set_xlim(t_sec[0], t_sec[-1])

        out_png = outdir / "png" / f"wtc_{dataset}_4panel_light.png"
        fig.savefig(out_png, dpi=SAVE_DPI)
        plt.close(fig)
        print(f"  [OK] saved: {out_png}")

        # ===== window系列CSV（Δheading列を追加） =====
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
            "dheading_1s_deg": dhe_win,   # ★追加
        }).to_csv(out_csv, index=False, float_format="%.6f")
        print(f"  [OK] saved: {out_csv}")

        # 散布図用（window点）
        m_ok = np.isfinite(coh_win) & np.isfinite(dist_win) & np.isfinite(dhe_win)
        if np.any(m_ok):
            rows_window_pts.append(pd.DataFrame({
                "dataset": dataset,
                "group": group,
                "time_sec": t_win[m_ok],
                "dist_1s": dist_win[m_ok],
                "coh_1s": coh_win[m_ok],
                "dheading_1s_deg": dhe_win[m_ok],  # ★追加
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

            "dheading_mean_1s_deg": dhe_mean,    # ★追加
            "dheading_median_1s_deg": dhe_med,  # ★追加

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
                  dheading_mean=("dheading_mean_1s_deg", "mean"),
                  corr_r_mean=("corr_coh_dist_r_1s", "mean"),
              )
              .reset_index())
    out_grp = outdir / "summary_by_group.csv"
    df_grp.to_csv(out_grp, index=False, float_format="%.6f")
    print(f"[OK] saved: {out_grp}")

    # ===== scatter（範囲統一）+ violin + Δheading scatter =====
    if not rows_window_pts:
        print("[WARN] window scatter points が作れませんでした。")
        return

    df_w = pd.concat(rows_window_pts, ignore_index=True)

    # 便利列：log10(dist)
    dist_arr = df_w["dist_1s"].to_numpy(dtype=float)
    df_w["dist_log10_1s"] = _dist_to_x(dist_arr)

    out_wcsv = outdir / "window_scatter_points_1s.csv"
    df_w.to_csv(out_wcsv, index=False, float_format="%.6f")
    print(f"[OK] saved: {out_wcsv}")

    global_xlim = _compute_global_scatter_xlim(df_w)
    if global_xlim is None:
        print("[WARN] scatter 用の dist 範囲が決められませんでした（distが全てNaN/<=0など）")
        return

    # --- 既存：distance vs coherence scatter（B/R/W） ---
    for g in ["B", "R", "W"]:
        dfg = df_w[df_w["group"] == g].copy()
        if len(dfg) == 0:
            print(f"[WARN] group {g}: no points")
            continue
        out_png = outdir / "scatter" / f"scatter_{g}_distlog10_vs_coh_1s.png"
        save_scatter_group_with_hist(
            dfg,
            out_png,
            title_prefix=f"Group {g}: log10(distance) vs coherence (1 s window, step=1 s)",
            group=g,
            xlim=global_xlim,
            ylim=SCATTER_YLIM
        )
        print(f"[OK] saved: {out_png}")

    # --- 既存：ALL（distance vs coherence） ---
    out_all = outdir / "scatter" / "scatter_ALL_distlog10_vs_coh_1s.png"
    save_scatter_all_colored_with_hist(
        df_w,
        out_all,
        title_prefix="ALL groups: log10(distance) vs coherence (1 s window, step=1 s)",
        xlim=global_xlim,
        ylim=SCATTER_YLIM
    )
    print(f"[OK] saved: {out_all}")

    # --- 既存：violin（distance under/over） ---
    out_violin = outdir / "scatter" / f"violin_coh_by_dist_threshold_{int(DIST_THR_PX)}px.png"
    save_violin_coh_by_dist_groups(df_w, out_violin, thr_px=DIST_THR_PX)
    print(f"[OK] saved: {out_violin}")

    # ===== 追加：Δheading vs coherence scatter（u:o群別） =====
    # u/o の定義は「dist_1s（線形px）」で under/over
    df_w2 = df_w.copy()
    df_w2["uo"] = np.where(df_w2["dist_1s"] < DIST_THR_PX, "u", "o")

    # ALL_u / ALL_o も出す（必要なければ削除OK）
    for uo in ["u", "o"]:
        dfp = df_w2[df_w2["uo"] == uo]
        if len(dfp) == 0:
            continue
        out_png = outdir / "scatter_dheading" / f"scatter_ALL_{uo}_dheading_vs_coh_1s.png"
        save_scatter_dheading_vs_coh(
            dfp, out_png,
            title_prefix=f"ALL_{uo}: Δheading vs coherence (1 s window, step=1 s)  (dist {'<' if uo=='u' else '≥'} {DIST_THR_PX:.0f}px)",
            color="black"
        )
        print(f"[OK] saved: {out_png}")

    # B/R/W × u/o
    for g in ["B", "R", "W"]:
        for uo in ["u", "o"]:
            dfp = df_w2[(df_w2["group"] == g) & (df_w2["uo"] == uo)]
            if len(dfp) == 0:
                continue
            out_png = outdir / "scatter_dheading" / f"scatter_{g}_{uo}_dheading_vs_coh_1s.png"
            save_scatter_dheading_vs_coh(
                dfp, out_png,
                title_prefix=f"{g}_{uo}: Δheading vs coherence (1 s window, step=1 s)  (dist {'<' if uo=='u' else '≥'} {DIST_THR_PX:.0f}px)",
                color=GROUP_COLORS[g]
            )
            print(f"[OK] saved: {out_png}")


if __name__ == "__main__":
    main()
