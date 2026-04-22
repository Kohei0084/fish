#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch Wavelet Coherence (WTC) for 2-fish tailbeat (pose clean_all_fixedid format)

INPUT_DIR 内の CSV を一括処理し、各CSVごとに：
  - WTC scalogram 図（軽量版：位相矢印なし・有意差なし）
    * 上段と下段で x 軸（秒）を厳密に一致（pcolormesh を edge 座標で描画）
  - 帯域平均 coherence と、kp3 距離(1秒窓平均)のオーバーレイ（下段右軸）
    * 1秒窓（WIN_SEC）で平均し、ステップは 1秒（=30frame 相当）固定（非重複窓）
  - coh と距離の「1秒窓」系列 CSV（window単位）

さらに全データをまとめて：
  - summary_per_dataset.csv（dataset代表値＋coh-distance相関：1秒窓ベース）
  - summary_by_group.csv（B/R/W集計）
  - window_scatter_points_1s.csv（全ウィンドウ点：距離-コヒーレンス）
  - scatter_{B,R,W,ALL}_dist_vs_coh_1s.png（散布図＋近似直線：計4枚）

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

# --- WTC の解析帯域（Hz）---
FMIN_HZ = 0.01
FMAX_HZ = 8.0

# 帯域平均 coherence（下段の線）の帯域（Hz）
COH_BAND_FMIN = 0.01
COH_BAND_FMAX = 8.0

# WTC 解像度
DJ = 1 / 8

# 画像出力の dpi
SAVE_DPI = 250

# 距離・cohの窓（秒）とステップ（秒）
WIN_SEC  = 1.0
STEP_SEC = 1.0   # ← ここが「30フレーム(1秒)ステップ」に対応（fs=30ならstep=30）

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

    # tailbeat
    tb0 = compute_tailbeat_from_df(df0.reset_index())
    tb1 = compute_tailbeat_from_df(df1.reset_index())
    s0 = pd.Series(tb0, index=df0.index.values, dtype=float).reindex(frames_full)
    s1 = pd.Series(tb1, index=df1.index.values, dtype=float).reindex(frames_full)
    s0 = s0.interpolate("linear", limit_direction="both").ffill().bfill()
    s1 = s1.interpolate("linear", limit_direction="both").ffill().bfill()
    x = s0.to_numpy(dtype=float)
    y = s1.to_numpy(dtype=float)

    # kp3 distance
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

    # アンチエイリアス（ローパス）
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
    """
    長さNの系列 x を、窓幅w・ステップstepで区切り平均する（非重複なら step=w）。
    返り値: means, idx_start, idx_end (endはexclusive)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= 0 or w <= 0 or step <= 0:
        return np.array([], float), np.array([], int), np.array([], int)

    starts = np.arange(0, n - w + 1, step, dtype=int)
    ends = starts + w
    means = np.empty(len(starts), dtype=float)
    for i, (s, e) in enumerate(zip(starts, ends)):
        seg = x[s:e]
        if np.any(np.isfinite(seg)):
            means[i] = np.nanmean(seg)
        else:
            means[i] = np.nan
    return means, starts, ends


def save_scatter_with_fit(df_pts: pd.DataFrame, out_png: Path, title: str):
    """
    df_pts: columns must contain ['dist_1s', 'coh_1s']
    散布図 + 近似直線(一次回帰) を保存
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

    n = int(np.sum(m))
    if n >= 5:
        a, b = np.polyfit(x[m], y[m], 1)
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


# =========================
# Main
# =========================
def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "png").mkdir(exist_ok=True)
    (outdir / "timeseries").mkdir(exist_ok=True)
    (outdir / "scatter").mkdir(exist_ok=True)

    # 入力CSV探索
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
    rows_window_pts = []  # 1秒窓の(coh, dist)散布用点

    for csv_path in csvs:
        print(f"[INFO] processing: {csv_path.name}")
        df = pd.read_csv(csv_path)

        # 必須カラム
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

        # 前処理（任意）
        if APPLY_LOWPASS:
            x = lowpass(x, LP_CUTOFF_HZ, fs, order=LP_ORDER)
            y = lowpass(y, LP_CUTOFF_HZ, fs, order=LP_ORDER)

        # 軽量化：ダウンサンプル
        frames, x, y, dist, fs_used = downsample_if_needed(frames, x, y, dist, fs, TARGET_FS)
        dt = 1.0 / fs_used

        # “1秒=30frame”前提で解析したい場合の注意
        if TARGET_FS is not None and abs(fs_used - FPS) > 1e-6:
            print(f"  [NOTE] fs_used={fs_used:.3f} (TARGET_FS) なので「30frame=1秒」が厳密一致しません。"
                  f" 1秒窓は w=round(fs_used*1s) で処理します。")

        # WTC スケール
        period_min = 1.0 / float(FMAX_HZ)
        period_max = 1.0 / float(FMIN_HZ)
        fourier_factor = wobj.flambda()
        s0 = period_min / fourier_factor
        J = int(np.ceil(np.log2((period_max / fourier_factor) / s0) / DJ))
        J = max(J, 10)

        # WTC
        WCT, aWCT, coi, freq = safe_wct_call(wavelet, x, y, dt, DJ, s0, J, wobj)
        WCT = np.asarray(WCT, dtype=float)
        freq = np.asarray(freq, dtype=float)
        coi  = np.asarray(coi,  dtype=float)

        # 時間軸（秒）
        t_sec = (frames - frames[0]) / fs_used
        period = 1.0 / np.maximum(freq, 1e-12)

        # COI mask
        mask_coi = period[:, None] > coi[None, :]
        WCTm = np.ma.array(WCT, mask=mask_coi)

        # 帯域平均 coherence（COI内）
        band = (freq >= COH_BAND_FMIN) & (freq <= COH_BAND_FMAX)
        if np.any(band):
            W_band = np.ma.array(WCTm[band, :], mask=WCTm[band, :].mask)
            coh_band = np.ma.mean(W_band, axis=0).filled(np.nan)
        else:
            coh_band = np.full_like(t_sec, np.nan, dtype=float)

        # =========================
        # 1秒窓（WIN_SEC）で平均、ステップも 1秒（STEP_SEC）
        # =========================
        w = int(max(1, round(fs_used * WIN_SEC)))
        step = int(max(1, round(fs_used * STEP_SEC)))

        coh_win, st, ed = window_mean_stride(coh_band, w=w, step=step)
        dist_win, _, _  = window_mean_stride(dist,     w=w, step=step)

        # 窓代表時刻（中心）
        # t_sec はサンプル中心なので、窓中心は index_center を使う
        center_idx = (st + ed - 1) // 2
        center_idx = np.clip(center_idx, 0, len(t_sec) - 1)
        t_win = t_sec[center_idx]

        # 代表値（1秒窓系列）
        coh_valid = coh_win[np.isfinite(coh_win)]
        coh_mean = float(np.nanmean(coh_valid)) if len(coh_valid) else np.nan
        coh_med  = float(np.nanmedian(coh_valid)) if len(coh_valid) else np.nan
        coh_p90  = float(np.nanpercentile(coh_valid, 90)) if len(coh_valid) else np.nan
        frac_gt05 = float(np.mean(coh_valid > 0.5)) if len(coh_valid) else np.nan

        d_valid = dist_win[np.isfinite(dist_win)]
        dist_mean = float(np.nanmean(d_valid)) if len(d_valid) else np.nan
        dist_med  = float(np.nanmedian(d_valid)) if len(d_valid) else np.nan

        # 相関（1秒窓ベース）
        m_cd = np.isfinite(coh_win) & np.isfinite(dist_win)
        if np.sum(m_cd) >= 5:
            r_cd, p_cd = pearsonr(coh_win[m_cd], dist_win[m_cd])
            r_cd = float(r_cd); p_cd = float(p_cd)
        else:
            r_cd = np.nan; p_cd = np.nan

        dataset = extract_dataset_name(csv_path.stem)
        group = detect_group_from_name(dataset)

        # ===== 図（WTC + windowed coherence & distance overlay）=====
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.18)

        ax = fig.add_subplot(gs[0, 0])
        t_edges = edges_from_centers(t_sec)
        p_edges = edges_from_period_centers(period)
        pcm = ax.pcolormesh(t_edges, p_edges, WCTm, shading="auto")

        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_ylabel("Period [s] (log)")
        ax.set_title(f"WTC (LIGHT) | {dataset} | group={group}")

        ax.plot(t_sec, coi, linewidth=1.5, label="COI")
        ax.legend(loc="upper right")

        cbar = fig.colorbar(pcm, ax=ax, pad=0.01)
        cbar.set_label("Coherence (0–1)")

        ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
        l1, = ax2.plot(t_win, coh_win, linewidth=1.5, marker="o", markersize=3.0,
                       label=f"Band-avg coherence ({WIN_SEC:g}s mean, step={STEP_SEC:g}s)")
        ax2.set_ylim(0.0, 1.0)
        ax2.set_ylabel("Mean coherence\n(in band)")
        ax2.set_xlabel("Time [s]")
        ax2.grid(True, alpha=0.3)

        ax2r = ax2.twinx()
        l2, = ax2r.plot(t_win, dist_win, linewidth=1.2, marker="o", markersize=3.0, alpha=0.9,
                        label=f"kp3 distance ({WIN_SEC:g}s mean, step={STEP_SEC:g}s)")
        ax2r.set_ylabel(f"Mean kp3 distance [px]\n({WIN_SEC:g}s mean)")

        ax2.set_title(
            f"Band avg coherence: {COH_BAND_FMIN:.2f}–{COH_BAND_FMAX:.2f} Hz"
            f" | mean={coh_mean:.3f}  p90={coh_p90:.3f}  frac>0.5={frac_gt05:.3f}"
            f" | corr(coh,dist) r={r_cd:.3f} p={p_cd:.2g}"
        )
        ax2.legend(handles=[l1, l2], loc="upper left")

        ax.set_xlim(t_sec[0], t_sec[-1])
        fig.tight_layout()

        out_png = outdir / "png" / f"wtc_{dataset}_light.png"
        fig.savefig(out_png, dpi=SAVE_DPI)
        plt.close(fig)
        print(f"  [OK] saved: {out_png}")

        # ===== window系列CSV（1秒窓・1秒ステップ）=====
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

        # ===== 散布図用点を蓄積（window単位）=====
        if np.any(m_cd):
            rows_window_pts.append(pd.DataFrame({
                "dataset": dataset,
                "group": group,
                "time_sec": t_win[m_cd],
                "dist_1s": dist_win[m_cd],
                "coh_1s": coh_win[m_cd],
            }))

        # ===== summary row（windowベース）=====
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

    # ===== 全体 summary 出力 =====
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

    # ===== 距離-コヒーレンス（1秒窓、1秒ステップ）散布図＋近似直線：B/R/W/ALL =====
    if not rows_window_pts:
        print("[WARN] window scatter points が作れませんでした。")
        return

    df_w = pd.concat(rows_window_pts, ignore_index=True)
    out_wcsv = outdir / "window_scatter_points_1s.csv"
    df_w.to_csv(out_wcsv, index=False, float_format="%.6f")
    print(f"[OK] saved: {out_wcsv}")

    # ALL
    save_scatter_with_fit(
        df_w,
        outdir / "scatter" / "scatter_ALL_dist_vs_coh_1s.png",
        title="ALL groups: distance vs coherence (1 s window, step=1 s)"
    )
    print(f"[OK] saved: {outdir / 'scatter' / 'scatter_ALL_dist_vs_coh_1s.png'}")

    # B/R/W
    for g in ["B", "R", "W"]:
        dfg = df_w[df_w["group"] == g].copy()
        if len(dfg) == 0:
            print(f"[WARN] group {g}: no points")
            continue
        save_scatter_with_fit(
            dfg,
            outdir / "scatter" / f"scatter_{g}_dist_vs_coh_1s.png",
            title=f"Group {g}: distance vs coherence (1 s window, step=1 s)"
        )
        print(f"[OK] saved: {outdir / 'scatter' / f'scatter_{g}_dist_vs_coh_1s.png'}")


if __name__ == "__main__":
    main()
