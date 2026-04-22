#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch analysis for 2-fish tailbeat CSVs (pose clean_all_fixedid format)

Core:
- Compute tailbeat per fish (signed distance from body axis line kp3->kp0 to tail kp5)
- Low-pass filter tailbeat (default 8 Hz)
- Windowed (WIN, STEP) lag-0 correlation of tailbeat
- Classify sync states by r:
    r > +POS_THR  -> "In"
    r <  NEG_THR  -> "Anti"
    else          -> "Non-corr"
- Compute window mean distance (kp3-kp3) for labeling under/over using threshold thr
  (thr is NOT used for excluding windows; only labeling/aggregation)

Run-length persistence (Survival / CCDF version):
- Compute run lengths of consecutive windows for each state (run length >= RUN_MIN_LEN; default 1)
- Plot empirical survival function (CCDF):
      S(L) = P(run_length >= L)
  overlay B/R/W for each state and for all states combined.
- Default plot scale: log-log (x log, y log)

NOTE:
- In CCDF, y never hits 0 within [1..max_run] (unless no episodes), so log-y is safe.
- Mode:
    RUN_EPISODE_MODE = "under_only" or "all_windows"
      under_only : only windows with mean_dist <= thr contribute to runs
      all_windows: distance ignored for run detection

Outputs (same as your previous pipeline):
- global histograms: distance, angle, speed metrics
- per-group distance/angle/speed histograms and overlays
- correlation distributions and violin plots
- angle vs corr scatter
- overview timeseries per dataset
- representative window tailbeat waveforms per group_label (high/normal/minus)
- run-length CCDF figures (state-wise + all states combined)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


# ========== User settings ==========

INPUT_DIR  = r"data_fixed_id"           # folder containing *_all_fixedid.csv
OUTPUT_DIR = r"output/lp8_0.25_conse"         # output folder

# Column names
THEME     = "tailbeat"  # computed in this script
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# Window params
WIN  = 30
STEP = 30
FPS  = 30.0

# Low-pass filter for tailbeat
LP_CUTOFF_HZ = 8.0

# Sync thresholds
POS_THR = 0.25
NEG_THR = -0.25

# Distance threshold mode (for labels only)
OUTLIER_MODE = "manual"          # "percentile" or "manual"
DIST_OUTLIER_PERCENTILE = 60.0   # used only if OUTLIER_MODE="percentile"
MANUAL_DIST_THRESHOLD_PIXELS = 400.0

# Run episode definition
RUN_EPISODE_MODE = "under_only"  # "under_only" or "all_windows"
RUN_MIN_LEN = 1                  # include run length 1

# CCDF plot scale
CCDF_PLOT_LOGLOG = True          # True -> x log and y log

# Timeseries smoothing in window-index domain
SMOOTH_WIN = 1

STATE_LABELS = ["In", "Anti", "Non-corr"]


# ==================== Basic functions ====================

def lowpass(x, cutoff_hz, fs, order=3):
    nyq = fs / 2.0
    hi = cutoff_hz / nyq
    hi = min(max(hi, 1e-6), 0.999)
    b, a = butter(order, hi, btype="low")
    return filtfilt(b, a, x)


def crosscorr_no_lag(x, y, win=50, step=50):
    N = len(x)
    if N < win:
        return np.array([]), np.array([])
    starts = np.arange(0, N - win + 1, step)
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
    out = []
    for c in corr:
        if c > pos:
            out.append("In")
        elif c < neg:
            out.append("Anti")
        else:
            out.append("Non-corr")
    return np.array(out)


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
    """
    body axis: line through kp3->kp0
    tailbeat : signed distance from this line to kp5
      b = kp0 - kp3
      t = kp5 - kp3
      cross = b_x*t_y - b_y*t_x
      tailbeat = cross / ||b||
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

    tailbeat = np.zeros_like(cross, dtype=float)
    mask = norm_b > 1e-6
    tailbeat[mask] = cross[mask] / norm_b[mask]
    return tailbeat


def compute_heading_series(df):
    x0 = df[KP0_X_COL].to_numpy(dtype=float)
    y0 = df[KP0_Y_COL].to_numpy(dtype=float)
    x3 = df[KP3_X_COL].to_numpy(dtype=float)
    y3 = df[KP3_Y_COL].to_numpy(dtype=float)
    dx = x0 - x3
    dy = y0 - y3
    return np.arctan2(dy, dx)


def compute_heading_angle_series(heading0, heading1):
    dtheta = np.asarray(heading0) - np.asarray(heading1)
    dtheta = (dtheta + np.pi) % (2*np.pi) - np.pi
    return np.degrees(np.abs(dtheta))


def compute_window_mean_distances(x0, y0, x1, y1, win=50, step=50):
    N = len(x0)
    if N < win:
        return np.array([]), np.array([])
    starts = np.arange(0, N - win + 1, step)
    mean_dists = np.zeros(len(starts), dtype=float)
    for i, s in enumerate(starts):
        dx = x0[s:s+win] - x1[s:s+win]
        dy = y0[s:s+win] - y1[s:s+win]
        mean_dists[i] = np.sqrt(dx**2 + dy**2).mean()
    return mean_dists, starts


def compute_window_mean_speed_kp3(x0, y0, x1, y1, win=50, step=50, interval=10):
    """
    Using 10-frame travel distance per fish -> compute pair-average speed time series within window,
    then return mean dispersion (variance) within window.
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
        dx0 = x0[t0+interval] - x0[t0]
        dy0 = y0[t0+interval] - y0[t0]
        dx1 = x1[t0+interval] - x1[t0]
        dy1 = y1[t0+interval] - y1[t0]

        speed0 = np.sqrt(dx0**2 + dy0**2)
        speed1 = np.sqrt(dx1**2 + dy1**2)

        speeds_pair = np.vstack([speed0, speed1])
        if speeds_pair.size == 0:
            continue

        mean_speed = np.nanmean(speeds_pair, axis=0)
        disp = np.nanmean((speeds_pair - mean_speed)**2, axis=0)
        if disp.size == 0:
            continue
        mean_speeds[i] = np.nanmean(disp)

    return mean_speeds, starts


def compute_window_mean_pair_speed_kp3(x0, y0, x1, y1, win=50, step=50, interval=10):
    """
    10-frame travel distance -> speed for each fish, then pair average; return window-mean.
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
        dx0 = x0[t0+interval] - x0[t0]
        dy0 = y0[t0+interval] - y0[t0]
        dx1 = x1[t0+interval] - x1[t0]
        dy1 = y1[t0+interval] - y1[t0]

        speed0 = np.sqrt(dx0**2 + dy0**2)
        speed1 = np.sqrt(dx1**2 + dy1**2)
        mean_speed = (speed0 + speed1) / 2.0
        if mean_speed.size == 0:
            continue
        mean_pair_speeds[i] = np.nanmean(mean_speed)

    return mean_pair_speeds, starts


def normalize_frame_column(df):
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


def smooth3(x, win=SMOOTH_WIN):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    win = int(win)
    if win <= 1:
        return x.copy()
    if win > x.size:
        win = x.size
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(x, kernel, mode="same")


def compute_run_lengths_for_state(states, under_mask, target_state, mode="under_only", min_run=1):
    """
    states: array of {"In","Anti","Non-corr"}
    under_mask: bool array (mean_dists<=thr etc.)
    mode:
      - "under_only": only windows where under_mask True and state==target_state count
      - "all_windows": distance ignored; state==target_state count
    returns run lengths with length >= min_run
    """
    states = np.asarray(states)
    under_mask = np.asarray(under_mask, dtype=bool)

    run_lengths = []
    in_run = False
    cur_len = 0

    for s, u in zip(states, under_mask):
        if mode == "under_only":
            cond = u and (s == target_state)
        elif mode == "all_windows":
            cond = (s == target_state)
        else:
            raise ValueError(f"Unknown run-length mode: {mode}")

        if cond:
            if in_run:
                cur_len += 1
            else:
                in_run = True
                cur_len = 1
        else:
            if in_run:
                if cur_len >= min_run:
                    run_lengths.append(cur_len)
                in_run = False
                cur_len = 0

    if in_run and cur_len >= min_run:
        run_lengths.append(cur_len)

    return run_lengths


def empirical_ccdf(run_lengths, x_vals):
    """
    CCDF / survival function:
      S(x) = P(L >= x)
    run_lengths: list/array of ints
    x_vals: array of x at which to evaluate S
    """
    rl = np.asarray(run_lengths, dtype=int)
    rl = rl[np.isfinite(rl)]
    if rl.size == 0:
        return None
    total = rl.size
    s = np.array([(rl >= x).sum() / total for x in x_vals], dtype=float)
    # log-scale safe: values are in (0,1], but may hit 0 if x > max(rl)
    s[s <= 0] = np.nan
    return s


def plot_runlength_ccdf_figures(runlengths_by_group_state, output_dir: Path, thr: float):
    """
    Produce CCDF (survival) plots for run lengths:
      y = P(L >= x)
    """
    global_max = 0
    for g in ["B", "R", "W"]:
        for st in STATE_LABELS:
            vals = runlengths_by_group_state[g][st]
            if len(vals) > 0:
                global_max = max(global_max, int(np.max(vals)))

    if global_max < RUN_MIN_LEN:
        print("[WARN] No valid run-length episodes. Skip CCDF plots.")
        return

    x_vals = np.arange(RUN_MIN_LEN, global_max + 1, dtype=int)
    colors_group = {"B": "blue", "R": "red", "W": "gray"}

    if RUN_EPISODE_MODE == "under_only":
        cond_str = f"(only windows with mean distance <= {thr:.1f} px)"
    else:
        cond_str = "(all windows; no distance threshold for run detection)"

    scale_tag = "loglog" if CCDF_PLOT_LOGLOG else "linear"

    # per-state
    for st in STATE_LABELS:
        plt.figure(figsize=(8, 5))
        any_data = False
        for g in ["B", "R", "W"]:
            rl = runlengths_by_group_state[g][st]
            s = empirical_ccdf(rl, x_vals)
            if s is None or np.isfinite(s).sum() == 0:
                continue
            any_data = True
            plt.plot(
                x_vals, s,
                marker="o", linewidth=2,
                label=g, color=colors_group.get(g, None)
            )

        if not any_data:
            plt.close()
            print(f"[WARN] CCDF state={st}: no run-length data.")
            continue

        plt.xlabel("Run length (number of consecutive windows)")
        plt.ylabel("Survival probability  P(L ≥ x)")
        if CCDF_PLOT_LOGLOG:
            plt.xscale("log")
            plt.yscale("log")

        plt.grid(True, which="both", alpha=0.3)
        plt.legend(title="Group")
        plt.title(f"Survival (CCDF) of {st} episode duration ({scale_tag})\n{cond_str}")
        plt.tight_layout()

        tag = "Noncorr" if st == "Non-corr" else st
        out_path = output_dir / f"runlength_ccdf_{tag}_by_group_{scale_tag}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    # all states combined
    plt.figure(figsize=(8, 5))
    any_data = False
    for g in ["B", "R", "W"]:
        rl_all = []
        for st in STATE_LABELS:
            rl_all.extend(runlengths_by_group_state[g][st])
        s = empirical_ccdf(rl_all, x_vals)
        if s is None or np.isfinite(s).sum() == 0:
            continue
        any_data = True
        plt.plot(
            x_vals, s,
            marker="o", linewidth=2,
            label=g, color=colors_group.get(g, None)
        )

    if any_data:
        plt.xlabel("Run length (number of consecutive windows)")
        plt.ylabel("Survival probability  P(L ≥ x)  (all states combined)")
        if CCDF_PLOT_LOGLOG:
            plt.xscale("log")
            plt.yscale("log")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(title="Group")
        plt.title(
            f"Survival (CCDF) of all sync episodes ({scale_tag})\n"
            f"(In/Anti/Non-corr combined) {cond_str}"
        )
        plt.tight_layout()
        out_path = output_dir / f"runlength_ccdf_all_states_by_group_{scale_tag}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")
    else:
        plt.close()
        print("[WARN] CCDF all-states: no run-length data.")


# ==================== Main ====================

def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"[WARN] no CSV found in: {input_dir}")
        return

    records = []
    all_dists = []
    all_angles = []
    all_speeds_disp = []
    all_speeds_mean = []

    # ---------- Pass 1 ----------
    for csv_path in csv_files:
        print(f"[INFO] (pass1) processing: {csv_path.name}")
        df = pd.read_csv(csv_path)
        if "track_id" not in df.columns:
            print(f"  [SKIP] no track_id: {csv_path.name}")
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        df0_all = df[df["track_id"] == 0]
        df1_all = df[df["track_id"] == 1]
        if len(df0_all) == 0 or len(df1_all) == 0:
            print(f"  [SKIP] missing track_id 0 or 1: {csv_path.name}")
            continue

        df0_all = df0_all.sort_values("frame_num").set_index("frame_num")
        df1_all = df1_all.sort_values("frame_num").set_index("frame_num")

        common_frames = np.intersect1d(df0_all.index.values, df1_all.index.values)
        if len(common_frames) < WIN:
            print(f"  [SKIP] too few common frames: {csv_path.name}")
            continue

        df0 = df0_all.loc[common_frames].reset_index()
        df1 = df1_all.loc[common_frames].reset_index()
        frames = common_frames.astype(int)

        required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        if any((c not in df0.columns) or (c not in df1.columns) for c in required_cols):
            miss = [c for c in required_cols if (c not in df0.columns) or (c not in df1.columns)]
            print(f"  [SKIP] missing columns {miss}: {csv_path.name}")
            continue

        # tailbeat
        df0[THEME] = compute_tailbeat_from_df(df0)
        df1[THEME] = compute_tailbeat_from_df(df1)
        x_raw = df0[THEME].to_numpy(dtype=float)
        y_raw = df1[THEME].to_numpy(dtype=float)

        # heading angle difference (frame-wise)
        h0 = compute_heading_series(df0)
        h1 = compute_heading_series(df1)
        angle_frame = compute_heading_angle_series(h0, h1)

        # low-pass
        x_lp = lowpass(x_raw, LP_CUTOFF_HZ, FPS)
        y_lp = lowpass(y_raw, LP_CUTOFF_HZ, FPS)

        # window corr
        corr_raw, starts_idx = crosscorr_no_lag(x_lp, y_lp, WIN, STEP)
        if len(corr_raw) == 0:
            print(f"  [SKIP] no valid windows: {csv_path.name}")
            continue

        starts_idx = np.asarray(starts_idx, dtype=int)
        win_angle = np.zeros(len(starts_idx), dtype=float)
        for i, s_idx in enumerate(starts_idx):
            win_angle[i] = np.nanmean(angle_frame[s_idx:s_idx+WIN])

        states = classify_sync_state(corr_raw, POS_THR, NEG_THR)

        # window mean distance (kp3)
        x0 = df0[KP3_X_COL].to_numpy(dtype=float)
        y0 = df0[KP3_Y_COL].to_numpy(dtype=float)
        x1 = df1[KP3_X_COL].to_numpy(dtype=float)
        y1 = df1[KP3_Y_COL].to_numpy(dtype=float)
        mean_dists, _ = compute_window_mean_distances(x0, y0, x1, y1, WIN, STEP)

        win_speed10_disp, _ = compute_window_mean_speed_kp3(x0, y0, x1, y1, WIN, STEP, interval=10)
        win_speed10_mean, _ = compute_window_mean_pair_speed_kp3(x0, y0, x1, y1, WIN, STEP, interval=10)

        # align lengths
        L = min(len(corr_raw), len(mean_dists), len(win_angle), len(win_speed10_disp), len(win_speed10_mean))
        corr_raw = corr_raw[:L]
        states = states[:L]
        mean_dists = mean_dists[:L]
        win_angle = win_angle[:L]
        win_speed10_disp = win_speed10_disp[:L]
        win_speed10_mean = win_speed10_mean[:L]

        stem = csv_path.stem
        dataset_name = extract_dataset_name(stem)
        group = detect_group_from_name(stem) or "Unknown"

        records.append({
            "dataset": dataset_name,
            "group": group,
            "corr_raw": corr_raw,
            "states": states,
            "mean_dists": mean_dists,
            "angle_deg": win_angle,
            "speed10_disp": win_speed10_disp,
            "speed10_mean": win_speed10_mean,
            "tb0_raw": x_raw,
            "tb1_raw": y_raw,
            "tb0_lp": x_lp,
            "tb1_lp": y_lp,
            "frames": frames,
        })

        all_dists.extend(mean_dists.tolist())
        all_angles.extend(win_angle.tolist())
        all_speeds_disp.extend(win_speed10_disp.tolist())
        all_speeds_mean.extend(win_speed10_mean.tolist())

    if not records:
        print("[WARN] No valid datasets.")
        return

    # ---------- Global hist helper ----------
    def plot_global_hist(values, xlabel, filename):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            print(f"[WARN] {xlabel}: no valid values.")
            return
        vmin, vmax = float(v.min()), float(v.max())
        if vmin == vmax:
            print(f"[WARN] {xlabel}: min==max skip.")
            return
        bins = np.linspace(vmin, vmax, 101)
        hist, edges = np.histogram(v, bins=bins)
        total = hist.sum()
        if total == 0:
            print(f"[WARN] {xlabel}: all bins zero.")
            return
        frac = hist / total
        centers = (edges[:-1] + edges[1:]) / 2.0
        plt.figure(figsize=(8, 5))
        plt.bar(centers, frac, width=(edges[1]-edges[0]), align="center")
        plt.xlabel(xlabel)
        plt.ylabel("Fraction of windows")
        plt.title(f"Distribution of {xlabel} (all windows, all datasets)")
        plt.tight_layout()
        out_path = output_dir / filename
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    plot_global_hist(all_dists, "Mean distance of kp3 (pixels)", "global_hist_distance_allwindows.png")
    plot_global_hist(all_angles, "Mean heading difference (deg)", "global_hist_angle_allwindows.png")
    plot_global_hist(all_speeds_disp, "Mean dispersion of 10-frame kp3 speed (pixels^2)", "global_hist_speed10disp_allwindows.png")
    plot_global_hist(all_speeds_mean, "Mean 10-frame pair speed of kp3 (pixels per 10 frames)", "global_hist_speed10mean_allwindows.png")

    # ---------- Decide thr (label-only) ----------
    all_dists_arr = np.asarray(all_dists, dtype=float)
    all_dists_arr = all_dists_arr[np.isfinite(all_dists_arr)]
    q95, q975, q99 = np.percentile(all_dists_arr, [95, 97.5, 99])

    if OUTLIER_MODE == "percentile":
        thr = float(np.percentile(all_dists_arr, DIST_OUTLIER_PERCENTILE))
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
    print(f"[INFO] threshold mode (labels only): {thr_mode_str}")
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
        f.write("NOTE: threshold used ONLY for labeling under/over; no window exclusion.\n")
    print(f"[INFO] saved: {threshold_txt}")

    dataset_to_record = {rec["dataset"]: rec for rec in records}

    corr_dict = {}
    dataset_info = {}

    group_dists = {"B": [], "R": [], "W": [], "ALL": []}
    group_angles2 = {"B": [], "R": [], "W": [], "ALL": []}
    group_speed_mean = {"B": [], "R": [], "W": [], "ALL": []}

    labels_all = ["B_u", "B_o", "R_u", "R_o", "W_u", "W_o"]
    corr_groups = {k: [] for k in labels_all}
    angle_groups = {k: [] for k in labels_all}
    group_windows = {k: [] for k in labels_all}

    runlengths_by_group_state = {
        "B": {state: [] for state in STATE_LABELS},
        "R": {state: [] for state in STATE_LABELS},
        "W": {state: [] for state in STATE_LABELS},
    }

    # ---------- Pass 2 ----------
    for rec in records:
        dataset_name = rec["dataset"]
        group = rec["group"]

        corr_raw = np.asarray(rec["corr_raw"], dtype=float)
        states = np.asarray(rec["states"])
        mean_dists = np.asarray(rec["mean_dists"], dtype=float)
        angles = np.asarray(rec["angle_deg"], dtype=float)
        speed_mean = np.asarray(rec["speed10_mean"], dtype=float)

        allfinite_mask = np.isfinite(mean_dists)
        dists_allfinite = mean_dists[allfinite_mask]
        angles_allfinite = angles[allfinite_mask]
        speeds_allfinite = speed_mean[np.isfinite(speed_mean)]

        if group in group_dists:
            group_dists[group].extend(dists_allfinite.tolist())
            group_angles2[group].extend(angles_allfinite.tolist())
            group_speed_mean[group].extend(speeds_allfinite.tolist())

        group_dists["ALL"].extend(dists_allfinite.tolist())
        group_angles2["ALL"].extend(angles_allfinite.tolist())
        group_speed_mean["ALL"].extend(speeds_allfinite.tolist())

        under_mask = allfinite_mask & (mean_dists <= thr)
        over_mask  = allfinite_mask & (mean_dists >  thr)

        states_under = states[under_mask]
        states_over  = states[over_mask]
        corr_under   = corr_raw[under_mask]

        n_win_under = len(states_under)
        n_in_under = int(np.sum(states_under == "In"))
        n_anti_under = int(np.sum(states_under == "Anti"))
        n_non_under = int(np.sum(states_under == "Non-corr"))
        if n_win_under > 0:
            in_pct_under = n_in_under / n_win_under * 100.0
            anti_pct_under = n_anti_under / n_win_under * 100.0
            non_pct_under = n_non_under / n_win_under * 100.0
        else:
            in_pct_under = anti_pct_under = non_pct_under = np.nan

        n_win_over = len(states_over)
        n_in_over = int(np.sum(states_over == "In"))
        n_anti_over = int(np.sum(states_over == "Anti"))
        n_non_over = int(np.sum(states_over == "Non-corr"))
        if n_win_over > 0:
            in_pct_over = n_in_over / n_win_over * 100.0
            anti_pct_over = n_anti_over / n_win_over * 100.0
            non_pct_over = n_non_over / n_win_over * 100.0
        else:
            in_pct_over = anti_pct_over = non_pct_over = np.nan

        if n_win_under > 0:
            corr_dict[dataset_name] = corr_under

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

        # under/over grouping for corr/angle + representative window selection
        if group in ["B", "R", "W"]:
            for idx, d in enumerate(mean_dists):
                if not np.isfinite(d):
                    continue
                suffix = "u" if d <= thr else "o"
                group_label = f"{group}_{suffix}"
                if group_label not in corr_groups:
                    continue
                corr_raw_val = float(corr_raw[idx])
                corr_abs_val = abs(corr_raw_val)
                angle_val = float(angles[idx])
                corr_groups[group_label].append(corr_raw_val)
                angle_groups[group_label].append(angle_val)
                group_windows[group_label].append({
                    "corr_raw": corr_raw_val,
                    "corr_abs": corr_abs_val,
                    "dataset": dataset_name,
                    "win_idx": idx,
                })

            # run-lengths (min_run=RUN_MIN_LEN)
            for st in STATE_LABELS:
                rl = compute_run_lengths_for_state(
                    states, under_mask, st,
                    mode=RUN_EPISODE_MODE,
                    min_run=RUN_MIN_LEN,
                )
                runlengths_by_group_state[group][st].extend(rl)

    # ---------- Run-length CCDF figures ----------
    plot_runlength_ccdf_figures(runlengths_by_group_state, output_dir, thr)

    # ---------- corr_windows_wide (under only) ----------
    if corr_dict:
        max_len = max(len(v) for v in corr_dict.values())
        df_corr = pd.DataFrame(index=range(max_len))
        for dataset_name, corr_vals in corr_dict.items():
            df_corr[dataset_name] = pd.Series(corr_vals, index=range(len(corr_vals)), dtype=float)
        df_corr.index.name = "window_index"
        out_corr_csv = output_dir / "corr_windows_wide_filtered_signed.csv"
        df_corr.to_csv(out_corr_csv, float_format="%.6f")
        print(f"[INFO] saved: {out_corr_csv}")

    # ---------- dataset counts ----------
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

    # ---------- group counts ----------
    group_rows = []
    for g in ["B", "R", "W"]:
        mask = df_state_dataset["group"] == g
        if not mask.any():
            continue
        sub = df_state_dataset[mask]

        n_in = int(sub["In_count"].sum())
        n_anti = int(sub["Anti_count"].sum())
        n_non = int(sub["Noncorr_count"].sum())
        n_win = int(sub["n_windows"].sum())
        in_pct = n_in / n_win * 100.0 if n_win > 0 else np.nan
        anti_pct = n_anti / n_win * 100.0 if n_win > 0 else np.nan
        non_pct = n_non / n_win * 100.0 if n_win > 0 else np.nan

        out_n_in = int(sub["Out_In_count"].sum())
        out_n_anti = int(sub["Out_Anti_count"].sum())
        out_n_non = int(sub["Out_Noncorr_count"].sum())
        out_n_win = int(sub["Out_n_windows"].sum())
        out_in_pct = out_n_in / out_n_win * 100.0 if out_n_win > 0 else np.nan
        out_anti_pct = out_n_anti / out_n_win * 100.0 if out_n_win > 0 else np.nan
        out_non_pct = out_n_non / out_n_win * 100.0 if out_n_win > 0 else np.nan

        group_rows.append({
            "group": g,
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

    # ---------- Distance histograms ----------
    if group_dists["ALL"]:
        global_max = max(np.max(v) for v in group_dists.values() if len(v) > 0)
        bins = np.linspace(0, global_max, 101)
        centers = (bins[:-1] + bins[1:]) / 2.0

        def plot_hist_bar(vals, title, out_path, xlabel):
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return
            hist, _ = np.histogram(vals, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.figure(figsize=(8, 5))
            plt.bar(centers, ratios, width=(bins[1]-bins[0]), align="center")
            plt.xlabel(xlabel)
            plt.ylabel("Fraction of windows")
            plt.title(title)
            plt.tight_layout()
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if group_dists[g]:
                plot_hist_bar(
                    group_dists[g],
                    f"Distance distribution (group={g})",
                    output_dir / f"dist_hist_{g}.png",
                    "Mean distance of kp3 (pixels)"
                )

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if not group_dists[g]:
                continue
            vals = np.asarray(group_dists[g], dtype=float)
            vals = vals[np.isfinite(vals)]
            hist, _ = np.histogram(vals, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.plot(centers, ratios, linewidth=2, label=g, color=colors.get(g, None))
        plt.xlabel("Mean distance of kp3 (pixels)")
        plt.ylabel("Fraction of windows")
        plt.title("Distance distribution by group (B/R/W)")
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "dist_hist_groups_overlay.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")
    else:
        print("[WARN] No distance data.")

    # ---------- Angle histograms ----------
    if group_angles2["ALL"]:
        global_max_angle = max(np.max(v) for v in group_angles2.values() if len(v) > 0)
        upper = max(180.0, float(global_max_angle))
        bins = np.linspace(0.0, upper, 101)
        centers = (bins[:-1] + bins[1:]) / 2.0

        def plot_angle_bar(vals, title, out_path):
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return
            hist, _ = np.histogram(vals, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.figure(figsize=(8, 5))
            plt.bar(centers, ratios, width=(bins[1]-bins[0]), align="center")
            plt.xlabel("Mean heading difference (deg)")
            plt.ylabel("Fraction of windows")
            plt.title(title)
            plt.tight_layout()
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if group_angles2[g]:
                plot_angle_bar(group_angles2[g], f"Heading diff distribution (group={g})", output_dir / f"angle_hist_{g}.png")

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if not group_angles2[g]:
                continue
            vals = np.asarray(group_angles2[g], dtype=float)
            vals = vals[np.isfinite(vals)]
            hist, _ = np.histogram(vals, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.plot(centers, ratios, linewidth=2, label=g, color=colors.get(g, None))
        plt.xlabel("Mean heading difference (deg)")
        plt.ylabel("Fraction of windows")
        plt.title("Heading diff distribution by group (B/R/W)")
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "angle_hist_groups_overlay.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")
    else:
        print("[WARN] No angle data.")

    # ---------- Mean speed (pair) histograms ----------
    if group_speed_mean["ALL"]:
        global_max_speed = max(np.max(v) for v in group_speed_mean.values() if len(v) > 0)
        bins = np.linspace(0.0, global_max_speed, 101)
        centers = (bins[:-1] + bins[1:]) / 2.0

        def plot_speed_bar(vals, title, out_path):
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return
            hist, _ = np.histogram(vals, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.figure(figsize=(8, 5))
            plt.bar(centers, ratios, width=(bins[1]-bins[0]), align="center")
            plt.xlabel("Mean 10-frame pair speed of kp3 (pixels per 10 frames)")
            plt.ylabel("Fraction of windows")
            plt.title(title)
            plt.tight_layout()
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"[INFO] saved: {out_path}")

        for g in ["B", "R", "W", "ALL"]:
            if group_speed_mean[g]:
                plot_speed_bar(group_speed_mean[g], f"Mean speed distribution (group={g})", output_dir / f"speed_mean_hist_{g}.png")

        plt.figure(figsize=(8, 5))
        colors = {"B": "blue", "R": "red", "W": "gray"}
        for g in ["B", "R", "W"]:
            if not group_speed_mean[g]:
                continue
            vals = np.asarray(group_speed_mean[g], dtype=float)
            vals = vals[np.isfinite(vals)]
            hist, _ = np.histogram(vals, bins=bins)
            ratios = hist / hist.sum() if hist.sum() > 0 else np.zeros_like(hist)
            plt.plot(centers, ratios, linewidth=2, label=g, color=colors.get(g, None))
        plt.xlabel("Mean 10-frame pair speed of kp3 (pixels per 10 frames)")
        plt.ylabel("Fraction of windows")
        plt.title("Mean 10-frame pair speed distribution by group (B/R/W)")
        plt.legend()
        plt.tight_layout()
        out_overlay = output_dir / "speed_mean_hist_groups_overlay.png"
        plt.savefig(out_overlay, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_overlay}")
    else:
        print("[WARN] No speed(mean) data.")

    # ---------- tailbeat corr hist / violin ----------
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
        return hist / total

    for lbl in labels_all:
        frac = compute_corr_hist(corr_groups[lbl])
        if frac is None:
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(corr_centers, frac, linewidth=2)
        plt.xlabel("Tailbeat correlation r")
        plt.ylabel("Fraction of windows")
        plt.title(f"Distribution of tailbeat correlation (group={lbl})")
        plt.tight_layout()
        out_path = output_dir / f"corr_hist_{lbl}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_path}")

    # violin (all 6)
    plot_labels = [lbl for lbl in labels_all if len(corr_groups[lbl]) > 0]
    if plot_labels:
        data = [np.asarray(corr_groups[lbl], dtype=float) for lbl in plot_labels]
        positions = np.arange(1, len(plot_labels)+1)
        plt.figure(figsize=(8, 5))
        plt.violinplot(data, positions=positions, showmeans=False, showmedians=True, showextrema=False)
        rng = np.random.default_rng(0)
        for pos, vals in zip(positions, data):
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            x = np.full_like(vals, pos, dtype=float) + (rng.random(len(vals)) - 0.5) * 0.1
            plt.scatter(x, vals, s=6, alpha=0.6)
        plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plt.xticks(positions, plot_labels)
        plt.ylabel("Correlation coefficient r")
        plt.ylim(-1.0, 1.0)
        plt.title("Tailbeat correlation r by distance group (u: under, o: over)")
        plt.tight_layout()
        out_violin = output_dir / "corr_violin_under_over_groups_signed.png"
        plt.savefig(out_violin, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_violin}")

        max_len = max(len(corr_groups[lbl]) for lbl in labels_all)
        df_corr_groups = pd.DataFrame(index=range(max_len))
        for lbl in labels_all:
            df_corr_groups[lbl] = pd.Series(np.asarray(corr_groups[lbl], dtype=float), index=range(len(corr_groups[lbl])))
        out_csv = output_dir / "corr_values_by_group_under_over_signed.csv"
        df_corr_groups.to_csv(out_csv, float_format="%.6f", index_label="index")
        print(f"[INFO] saved: {out_csv}")

    # ---------- angle vs corr scatter ----------
    summary_rows = []
    for group_label in labels_all:
        ang = np.asarray(angle_groups[group_label], dtype=float)
        cor = np.asarray(corr_groups[group_label], dtype=float)
        mask = np.isfinite(ang) & np.isfinite(cor)
        ang = ang[mask]
        cor = cor[mask]
        if len(ang) < 2:
            continue
        slope, intercept = np.polyfit(ang, cor, 1)
        r_lin = np.corrcoef(ang, cor)[0, 1]
        x_line = np.linspace(0, 180, 200)
        y_line = slope * x_line + intercept
        plt.figure(figsize=(6, 5))
        plt.scatter(ang, cor, s=12, alpha=0.5)
        plt.plot(x_line, y_line, linewidth=2)
        plt.xlabel("Mean heading difference in window [deg]")
        plt.ylabel("Tailbeat correlation r (lag 0, low-pass)")
        plt.xlim(0, 180)
        plt.ylim(-1.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.title(
            f"Heading diff vs tailbeat corr ({group_label})\n"
            f"fit: r = {slope:.3f}x + {intercept:.3f}, Pearson r={r_lin:.3f}, n={len(ang)}"
        )
        plt.tight_layout()
        out_scatter = output_dir / f"theta_diff_vs_corr_{group_label}.png"
        plt.savefig(out_scatter, dpi=300)
        plt.close()
        print(f"[INFO] saved: {out_scatter}")
        summary_rows.append({
            "group_label": group_label,
            "n_windows": len(ang),
            "slope": slope,
            "intercept": intercept,
            "pearson_r_angle_vs_corr": r_lin,
        })
    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        out_summary = output_dir / "theta_diff_vs_corr_linear_fit_summary_signed.csv"
        df_summary.to_csv(out_summary, index=False, float_format="%.6f")
        print(f"[INFO] saved: {out_summary}")

    # ---------- overview timeseries per dataset ----------
    for rec in records:
        dataset_name = rec["dataset"]
        frames = rec["frames"]
        corr_raw = np.asarray(rec["corr_raw"], dtype=float)
        mean_dists = np.asarray(rec["mean_dists"], dtype=float)
        angles = np.asarray(rec["angle_deg"], dtype=float)
        speed10_disp = np.asarray(rec["speed10_disp"], dtype=float)

        N_frames = len(frames)
        starts = np.arange(0, N_frames - WIN + 1, STEP)
        if len(starts) == 0 or len(corr_raw) == 0:
            continue

        L = min(len(starts), len(corr_raw), len(mean_dists), len(angles), len(speed10_disp))
        starts = starts[:L]
        corr_raw = corr_raw[:L]
        mean_dists = mean_dists[:L]
        angles = angles[:L]
        speed10_disp = speed10_disp[:L]

        corr_sm = smooth3(corr_raw, win=SMOOTH_WIN)
        dist_sm = smooth3(mean_dists, win=SMOOTH_WIN)
        ang_sm = smooth3(angles, win=SMOOTH_WIN)
        spd_sm = smooth3(speed10_disp, win=SMOOTH_WIN)

        centers = []
        for s in starts:
            c_idx = s + WIN // 2
            centers.append(frames[-1] if c_idx >= len(frames) else frames[c_idx])
        centers = np.asarray(centers, dtype=int)

        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))

        ax1 = axes[0]
        ax1.plot(centers, corr_sm, linewidth=1.0)
        ax1.set_ylabel("r (tailbeat)")
        ax1.set_ylim(-1.0, 1.0)
        ax1.grid(True, alpha=0.3)
        ax1r = ax1.twinx()
        ax1r.plot(centers, dist_sm, linewidth=1.0, alpha=0.7)
        ax1r.set_ylabel("distance (pixels)")
        ax1.set_title(f"Window-wise indicators (dataset={dataset_name})")

        ax2 = axes[1]
        ax2.plot(centers, corr_sm, linewidth=1.0)
        ax2.set_ylabel("r (tailbeat)")
        ax2.set_ylim(-1.0, 1.0)
        ax2.grid(True, alpha=0.3)
        ax2r = ax2.twinx()
        ax2r.plot(centers, ang_sm, linewidth=1.0, alpha=0.7)
        ax2r.set_ylabel("heading diff (deg)")

        ax3 = axes[2]
        ax3.plot(centers, corr_sm, linewidth=1.0)
        ax3.set_ylabel("r (tailbeat)")
        ax3.set_ylim(-1.0, 1.0)
        ax3.grid(True, alpha=0.3)
        ax3r = ax3.twinx()
        ax3r.plot(centers, spd_sm, linewidth=1.0, alpha=0.7)
        ax3r.set_ylabel("10-frame speed dispersion (px^2)")
        ax3.set_xlabel("frame (center of window)")

        fig.tight_layout()
        out_ts = output_dir / f"overview_timeseries_{dataset_name}.png"
        fig.savefig(out_ts, dpi=300)
        plt.close(fig)
        print(f"[INFO] saved: {out_ts}")

    # ---------- representative window tailbeat waveforms ----------
    categories = ["high", "normal", "minus"]
    for group_label in labels_all:
        wins = group_windows[group_label]
        if not wins:
            continue

        high_candidates = [w for w in wins if w["corr_raw"] >= POS_THR]
        high_win = max(high_candidates, key=lambda w: w["corr_raw"]) if high_candidates else None

        normal_candidates = [w for w in wins if (w["corr_raw"] > NEG_THR) and (w["corr_raw"] < POS_THR)]
        normal_win = min(normal_candidates, key=lambda w: abs(w["corr_raw"])) if normal_candidates else None

        minus_candidates = [w for w in wins if w["corr_raw"] <= NEG_THR]
        minus_win = min(minus_candidates, key=lambda w: w["corr_raw"]) if minus_candidates else None

        rep = {"high": high_win, "normal": normal_win, "minus": minus_win}

        for cat in categories:
            winfo = rep[cat]
            if winfo is None:
                continue

            ds = winfo["dataset"]
            win_idx = winfo["win_idx"]
            corr_val = winfo["corr_raw"]
            corr_abs = winfo["corr_abs"]

            if ds not in dataset_to_record:
                continue
            rec_ds = dataset_to_record[ds]
            tb0_raw = rec_ds["tb0_raw"]
            tb1_raw = rec_ds["tb1_raw"]
            tb0_lp  = rec_ds["tb0_lp"]
            tb1_lp  = rec_ds["tb1_lp"]
            frames  = rec_ds["frames"]

            N = len(tb0_raw)
            starts = np.arange(0, N - WIN + 1, STEP)
            if win_idx >= len(starts):
                continue
            s_idx = int(starts[win_idx])
            e_idx = s_idx + WIN

            seg0_raw = tb0_raw[s_idx:e_idx]
            seg1_raw = tb1_raw[s_idx:e_idx]
            seg0_lp  = tb0_lp[s_idx:e_idx]
            seg1_lp  = tb1_lp[s_idx:e_idx]

            frame_start = int(frames[s_idx])
            frame_end   = int(frames[e_idx-1])

            x = np.arange(WIN)
            fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
            title = (
                f"{group_label} | {cat} | r={corr_val:.3f}, |r|={corr_abs:.3f} "
                f"(dataset={ds}, window_index={win_idx}, frames={frame_start}-{frame_end})"
            )

            ax1.plot(x, seg0_raw, label="track_id=0 (raw)")
            ax1.plot(x, seg1_raw, label="track_id=1 (raw)")
            ax1.set_ylabel("Tailbeat (raw)")
            ax1.set_title(title)
            ax1.legend()

            ax2.plot(x, seg0_lp, label=f"track_id=0 (low-pass <= {LP_CUTOFF_HZ:.1f} Hz)")
            ax2.plot(x, seg1_lp, label=f"track_id=1 (low-pass <= {LP_CUTOFF_HZ:.1f} Hz)")
            ax2.set_xlabel(f"Window sample (0–{WIN-1})")
            ax2.set_ylabel("Tailbeat (low-pass)")
            ax2.legend()

            fig.tight_layout()
            out_example = output_dir / f"tailbeat_example_{group_label}_{cat}.png"
            fig.savefig(out_example, dpi=300)
            plt.close(fig)
            print(f"[INFO] saved: {out_example}")


if __name__ == "__main__":
    main()
