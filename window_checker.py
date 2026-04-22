#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
WIN sweep for state probabilities (In / Anti / Non-corr) with significance tests

This script is a lightweight "window-size sweep" tool to help decide an appropriate
window length WIN for tailbeat synchronization analysis.

For each WIN in WIN_LIST, it:
  1) Reads all fixed-id CSVs in INPUT_DIR (track_id 0/1)
  2) Computes tailbeat (signed distance from body-axis line to kp5)
  3) Low-pass filters tailbeat
  4) Computes windowed correlation (lag 0) -> state labels (In/Anti/Non-corr)
  5) Computes window mean distance (kp3-kp3)
  6) Applies distance threshold thr only for labeling under/out (no exclusion)
  7) Aggregates per-dataset state counts and percentages (under and out)
  8) Performs paired global test (Friedman) + posthoc (Wilcoxon+Holm)
     separately for:
       - base: In_pct / Anti_pct / Noncorr_pct (under)
       - out : Out_In_pct / Out_Anti_pct / Out_Noncorr_pct (over)

Outputs (under OUTPUT_DIR / win_XX/):
  - state_counts_per_dataset_winXX.csv
  - tests_base_winXX.csv
  - tests_out_winXX.csv

Also outputs across-window summaries (OUTPUT_DIR):
  - summary_across_windows_base.csv
  - summary_across_windows_out.csv
  - (optional) plot_mean_probs_vs_win_base.png, plot_pvalues_vs_win_base.png
  - (optional) plot_mean_probs_vs_win_out.png,  plot_pvalues_vs_win_out.png
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt
from scipy.stats import friedmanchisquare, wilcoxon


# =========================
# User settings
# =========================
INPUT_DIR  = r"data_fixed_id"           # folder containing *_all_fixedid.csv
OUTPUT_DIR = r"win_sweep_out"           # output folder

# window sweep
WIN_LIST = [10, 20, 30, 40, 50, 60, 70, 80, 90]         # frames (FPS=30 => 0.5s,1s,1.5s,2s,3s)
STEP_MODE = "equal"                     # "equal" => STEP = WIN, "half" => STEP = WIN//2

FPS = 30.0
LP_CUTOFF_HZ = 8.0

POS_THR = 0.25
NEG_THR = -0.25

# distance threshold mode for under/out labeling
OUTLIER_MODE = "manual"                 # "manual" or "percentile"
MANUAL_DIST_THRESHOLD_PIXELS = 400.0
DIST_OUTLIER_PERCENTILE = 60.0          # used only when OUTLIER_MODE=="percentile"

# columns
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

SAVE_DPI = 250
MAKE_PLOTS = True                       # make across-WIN summary plots


# =========================
# Core helpers
# =========================
def normalize_frame_column(df: pd.DataFrame) -> np.ndarray:
    """Return integer frame index array. Robust to string-like frames."""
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


def lowpass(x: np.ndarray, cutoff_hz: float, fs: float, order: int = 3) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size < 5:
        return x.copy()
    nyq = fs / 2.0
    hi = cutoff_hz / nyq
    hi = min(max(hi, 1e-6), 0.999)
    b, a = butter(order, hi, btype="low")
    return filtfilt(b, a, x)


def compute_tailbeat_from_df(df: pd.DataFrame) -> np.ndarray:
    """
    Body axis: line through kp3 -> kp0.
    Tailbeat: signed perpendicular distance of kp5 from that line:
      b = kp0 - kp3
      t = kp5 - kp3
      cross = b_x * t_y - b_y * t_x
      tailbeat = cross / ||b||   (signed)
    """
    x0 = df[KP0_X_COL].to_numpy(float)
    y0 = df[KP0_Y_COL].to_numpy(float)
    x3 = df[KP3_X_COL].to_numpy(float)
    y3 = df[KP3_Y_COL].to_numpy(float)
    x5 = df[KP5_X_COL].to_numpy(float)
    y5 = df[KP5_Y_COL].to_numpy(float)

    bx = x0 - x3
    by = y0 - y3
    tx = x5 - x3
    ty = y5 - y3

    cross = bx * ty - by * tx
    norm_b = np.sqrt(bx**2 + by**2)

    tb = np.zeros_like(cross, dtype=float)
    m = norm_b > 1e-6
    tb[m] = cross[m] / norm_b[m]
    return tb


def crosscorr_no_lag(x: np.ndarray, y: np.ndarray, win: int, step: int) -> Tuple[np.ndarray, np.ndarray]:
    """Windowed Pearson correlation at lag 0."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    N = min(len(x), len(y))
    if N < win:
        return np.array([]), np.array([])
    starts = np.arange(0, N - win + 1, step, dtype=int)
    corr = np.zeros(len(starts), dtype=float)
    for i, s in enumerate(starts):
        xs = x[s:s+win]
        ys = y[s:s+win]
        if xs.size < 2 or np.std(xs) == 0 or np.std(ys) == 0:
            corr[i] = 0.0
        else:
            c = np.corrcoef(xs, ys)[0, 1]
            corr[i] = 0.0 if np.isnan(c) else float(c)
    return corr, starts


def classify_sync_state(corr: np.ndarray, pos: float, neg: float) -> np.ndarray:
    out = []
    for c in np.asarray(corr, float):
        if c > pos:
            out.append("In")
        elif c < neg:
            out.append("Anti")
        else:
            out.append("Non-corr")
    return np.asarray(out)


def compute_window_mean_distances_kp3(df0: pd.DataFrame, df1: pd.DataFrame, win: int, step: int) -> np.ndarray:
    x0 = df0[KP3_X_COL].to_numpy(float)
    y0 = df0[KP3_Y_COL].to_numpy(float)
    x1 = df1[KP3_X_COL].to_numpy(float)
    y1 = df1[KP3_Y_COL].to_numpy(float)
    N = min(len(x0), len(x1))
    if N < win:
        return np.array([])
    starts = np.arange(0, N - win + 1, step, dtype=int)
    md = np.zeros(len(starts), dtype=float)
    for i, s in enumerate(starts):
        dx = x0[s:s+win] - x1[s:s+win]
        dy = y0[s:s+win] - y1[s:s+win]
        d = np.sqrt(dx**2 + dy**2)
        md[i] = float(np.nanmean(d))
    return md


def detect_group_from_name(name: str) -> str:
    if "B-" in name:
        return "B"
    if "R-" in name:
        return "R"
    if "W-" in name:
        return "W"
    return "Unknown"


def extract_dataset_name(stem: str) -> str:
    m = re.search(r"yolo_pose_track_(.+?)_all_fixedid", stem)
    if m:
        return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_", stem)
    if m:
        return m.group(1)
    return stem


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment (returns adjusted p-values in original order)."""
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    p_adj = np.empty(m, float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min((m - rank) * pvals[idx], 1.0)
        running_max = max(running_max, adj)
        p_adj[idx] = running_max
    return p_adj


def friedman_and_posthoc(p_in: np.ndarray, p_anti: np.ndarray, p_non: np.ndarray) -> pd.DataFrame:
    """Paired Friedman + paired Wilcoxon posthoc with Holm correction."""
    p_in = np.asarray(p_in, float)
    p_anti = np.asarray(p_anti, float)
    p_non = np.asarray(p_non, float)

    # keep only complete rows
    m = np.isfinite(p_in) & np.isfinite(p_anti) & np.isfinite(p_non)
    p_in, p_anti, p_non = p_in[m], p_anti[m], p_non[m]

    if len(p_in) < 2:
        return pd.DataFrame([{
            "test": "Friedman (paired, 3 states)",
            "comparison": "In vs Anti vs Non",
            "statistic": np.nan,
            "df": 2,
            "p_value": np.nan,
            "effect_size": np.nan,
            "effect_size_name": "Kendall's W",
            "n": len(p_in),
        }])

    fried = friedmanchisquare(p_in, p_anti, p_non)
    n = len(p_in)
    k = 3
    kendall_W = float(fried.statistic) / float(n * (k - 1))

    rows = [{
        "test": "Friedman (paired, 3 states)",
        "comparison": "In vs Anti vs Non",
        "statistic": float(fried.statistic),
        "df": 2,
        "p_value": float(fried.pvalue),
        "effect_size": kendall_W,
        "effect_size_name": "Kendall's W",
        "n": n,
    }]

    pairs = [
        ("In", "Anti", p_in, p_anti),
        ("In", "Non",  p_in, p_non),
        ("Anti", "Non", p_anti, p_non),
    ]
    post = []
    for a, b, x, y in pairs:
        try:
            w = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
            pv = float(w.pvalue)
            stat = float(w.statistic)
        except Exception:
            pv = np.nan
            stat = np.nan
        diff = x - y
        post.append({
            "test": "Wilcoxon signed-rank (paired)",
            "comparison": f"{a} vs {b}",
            "statistic": stat,
            "p_value_raw": pv,
            "median_diff_pp": float(np.nanmedian(diff)),
            "mean_diff_pp": float(np.nanmean(diff)),
            "n": n,
        })
    post_df = pd.DataFrame(post)
    if post_df["p_value_raw"].notna().any():
        post_df["p_value_holm"] = holm_adjust(post_df["p_value_raw"].to_numpy(float))
    else:
        post_df["p_value_holm"] = np.nan

    return pd.concat([pd.DataFrame(rows), post_df], ignore_index=True)


# =========================
# Per-WIN computation
# =========================
def compute_state_tables_for_win(csv_files: List[Path], win: int, step: int) -> Tuple[pd.DataFrame, float]:
    """
    Returns:
      df_state_dataset: per-dataset state counts & percentages (under and out)
      thr: distance threshold used for under/out labeling
    """
    # gather per-dataset arrays
    per_ds: List[Dict] = []
    all_mean_dists: List[float] = []

    required_cols = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if "track_id" not in df.columns:
            continue

        # quick column check
        if any(c not in df.columns for c in required_cols):
            continue

        df = df.copy()
        df["frame_num"] = normalize_frame_column(df)

        df0_all = df[df["track_id"] == 0].sort_values("frame_num").set_index("frame_num")
        df1_all = df[df["track_id"] == 1].sort_values("frame_num").set_index("frame_num")
        if len(df0_all) == 0 or len(df1_all) == 0:
            continue

        common = np.intersect1d(df0_all.index.values, df1_all.index.values)
        if len(common) < win:
            continue

        df0 = df0_all.loc[common].reset_index(drop=True)
        df1 = df1_all.loc[common].reset_index(drop=True)

        tb0 = compute_tailbeat_from_df(df0)
        tb1 = compute_tailbeat_from_df(df1)

        tb0_lp = lowpass(tb0, LP_CUTOFF_HZ, FPS)
        tb1_lp = lowpass(tb1, LP_CUTOFF_HZ, FPS)

        corr, starts = crosscorr_no_lag(tb0_lp, tb1_lp, win=win, step=step)
        if corr.size == 0:
            continue

        states = classify_sync_state(corr, POS_THR, NEG_THR)
        mean_dists = compute_window_mean_distances_kp3(df0, df1, win=win, step=step)

        L = min(len(states), len(mean_dists))
        if L <= 0:
            continue

        states = states[:L]
        mean_dists = mean_dists[:L]

        stem = csv_path.stem
        dataset = extract_dataset_name(stem)
        group = detect_group_from_name(stem)

        per_ds.append({
            "dataset": dataset,
            "group": group,
            "states": states,
            "mean_dists": mean_dists,
        })
        all_mean_dists.extend(mean_dists[np.isfinite(mean_dists)].tolist())

    if len(per_ds) == 0:
        return pd.DataFrame(), np.nan

    all_d = np.asarray(all_mean_dists, float)
    all_d = all_d[np.isfinite(all_d)]

    # threshold
    if OUTLIER_MODE == "manual":
        thr = float(MANUAL_DIST_THRESHOLD_PIXELS)
    elif OUTLIER_MODE == "percentile":
        thr = float(np.percentile(all_d, DIST_OUTLIER_PERCENTILE)) if all_d.size else np.nan
    else:
        raise ValueError(f"Unknown OUTLIER_MODE: {OUTLIER_MODE}")

    # per-dataset table
    rows = []
    for rec in per_ds:
        states = rec["states"]
        d = rec["mean_dists"]
        m = np.isfinite(d)

        under = m & (d <= thr)
        over  = m & (d > thr)

        # under
        st_u = states[under]
        n_u = int(st_u.size)
        n_in_u = int(np.sum(st_u == "In"))
        n_anti_u = int(np.sum(st_u == "Anti"))
        n_non_u = int(np.sum(st_u == "Non-corr"))
        if n_u > 0:
            in_pct_u = n_in_u / n_u * 100.0
            anti_pct_u = n_anti_u / n_u * 100.0
            non_pct_u = n_non_u / n_u * 100.0
        else:
            in_pct_u = anti_pct_u = non_pct_u = np.nan

        # over
        st_o = states[over]
        n_o = int(st_o.size)
        n_in_o = int(np.sum(st_o == "In"))
        n_anti_o = int(np.sum(st_o == "Anti"))
        n_non_o = int(np.sum(st_o == "Non-corr"))
        if n_o > 0:
            in_pct_o = n_in_o / n_o * 100.0
            anti_pct_o = n_anti_o / n_o * 100.0
            non_pct_o = n_non_o / n_o * 100.0
        else:
            in_pct_o = anti_pct_o = non_pct_o = np.nan

        rows.append({
            "dataset": rec["dataset"],
            "group": rec["group"],
            "n_windows": n_u,
            "In_count": n_in_u,
            "Anti_count": n_anti_u,
            "Noncorr_count": n_non_u,
            "In_pct": in_pct_u,
            "Anti_pct": anti_pct_u,
            "Noncorr_pct": non_pct_u,
            "Out_n_windows": n_o,
            "Out_In_count": n_in_o,
            "Out_Anti_count": n_anti_o,
            "Out_Noncorr_count": n_non_o,
            "Out_In_pct": in_pct_o,
            "Out_Anti_pct": anti_pct_o,
            "Out_Noncorr_pct": non_pct_o,
        })

    df_state = pd.DataFrame(rows).sort_values(["group", "dataset"]).reset_index(drop=True)
    return df_state, thr


# =========================
# Plot helpers (across WIN)
# =========================
def plot_mean_probs_vs_win(df_sum: pd.DataFrame, out_png: Path, title: str):
    """
    df_sum must have columns:
      win, mean_in, mean_anti, mean_non
    """
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(df_sum["win"], df_sum["mean_in"], marker="o", label="In-phase")
    ax.plot(df_sum["win"], df_sum["mean_anti"], marker="o", label="Anti-phase")
    ax.plot(df_sum["win"], df_sum["mean_non"], marker="o", label="Non-corr")

    ax.set_xlabel("Window length WIN [frames]", fontsize=14)
    ax.set_ylabel("Mean probability [%]", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12)

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


def plot_pvalues_vs_win(df_sum: pd.DataFrame, out_png: Path, title: str):
    """
    df_sum must have columns:
      win, p_global, p_in_anti, p_in_non, p_anti_non
    """
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(df_sum["win"], df_sum["p_global"], marker="o", label="Friedman p")
    ax.plot(df_sum["win"], df_sum["p_in_anti"], marker="o", label="In vs Anti (Holm)")
    ax.plot(df_sum["win"], df_sum["p_in_non"], marker="o", label="In vs Non (Holm)")
    ax.plot(df_sum["win"], df_sum["p_anti_non"], marker="o", label="Anti vs Non (Holm)")

    ax.axhline(0.05, linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("Window length WIN [frames]", fontsize=14)
    ax.set_ylabel("p-value (log scale)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=11)

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    plt.close(fig)


# =========================
# Main
# =========================
def main():
    input_dir = Path(INPUT_DIR)
    out_root = Path(OUTPUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"[WARN] No CSV found in: {input_dir}")
        return

    if STEP_MODE == "equal":
        step_func = lambda w: int(w)
    elif STEP_MODE == "half":
        step_func = lambda w: max(1, int(w // 2))
    else:
        raise ValueError("STEP_MODE must be 'equal' or 'half'")

    summary_base_rows = []
    summary_out_rows = []

    for win in WIN_LIST:
        step = step_func(win)
        outdir = out_root / f"win_{win:03d}"
        outdir.mkdir(parents=True, exist_ok=True)

        print(f"\n[INFO] ===== WIN={win}, STEP={step} =====")
        df_state, thr = compute_state_tables_for_win(csv_files, win=win, step=step)

        if df_state.empty:
            print(f"[WARN] No valid datasets for WIN={win}")
            continue

        # save per-dataset
        out_state_csv = outdir / f"state_counts_per_dataset_win{win:03d}.csv"
        df_state.to_csv(out_state_csv, index=False, float_format="%.6f")
        print(f"[OK] saved: {out_state_csv} (thr={thr:.3f})")

        # -------- base (under) tests --------
        base_mask = df_state["n_windows"] > 0
        df_base = df_state.loc[base_mask].copy()

        tests_base = friedman_and_posthoc(
            df_base["In_pct"].to_numpy(float),
            df_base["Anti_pct"].to_numpy(float),
            df_base["Noncorr_pct"].to_numpy(float),
        )
        tests_base.insert(0, "WIN", win)
        tests_base.insert(1, "STEP", step)
        tests_base.insert(2, "thr", thr)
        out_tests_base = outdir / f"tests_base_win{win:03d}.csv"
        tests_base.to_csv(out_tests_base, index=False, float_format="%.8g")
        print(f"[OK] saved: {out_tests_base}")

        # pack summary
        mean_in = float(np.nanmean(df_base["In_pct"])) if len(df_base) else np.nan
        mean_anti = float(np.nanmean(df_base["Anti_pct"])) if len(df_base) else np.nan
        mean_non = float(np.nanmean(df_base["Noncorr_pct"])) if len(df_base) else np.nan

        p_global = float(tests_base.loc[0, "p_value"]) if len(tests_base) else np.nan
        # posthoc rows may be missing if n<2
        p_in_anti = float(tests_base.loc[tests_base["comparison"] == "In vs Anti", "p_value_holm"].iloc[0]) \
            if (tests_base["comparison"] == "In vs Anti").any() else np.nan
        p_in_non = float(tests_base.loc[tests_base["comparison"] == "In vs Non", "p_value_holm"].iloc[0]) \
            if (tests_base["comparison"] == "In vs Non").any() else np.nan
        p_anti_non = float(tests_base.loc[tests_base["comparison"] == "Anti vs Non", "p_value_holm"].iloc[0]) \
            if (tests_base["comparison"] == "Anti vs Non").any() else np.nan

        summary_base_rows.append({
            "win": win,
            "step": step,
            "thr": thr,
            "n_datasets": int(len(df_base)),
            "mean_in": mean_in,
            "mean_anti": mean_anti,
            "mean_non": mean_non,
            "p_global": p_global,
            "p_in_anti": p_in_anti,
            "p_in_non": p_in_non,
            "p_anti_non": p_anti_non,
        })

        # -------- out (over) tests --------
        out_mask = df_state["Out_n_windows"] > 0
        df_out = df_state.loc[out_mask].copy()

        tests_out = friedman_and_posthoc(
            df_out["Out_In_pct"].to_numpy(float),
            df_out["Out_Anti_pct"].to_numpy(float),
            df_out["Out_Noncorr_pct"].to_numpy(float),
        )
        tests_out.insert(0, "WIN", win)
        tests_out.insert(1, "STEP", step)
        tests_out.insert(2, "thr", thr)
        out_tests_out = outdir / f"tests_out_win{win:03d}.csv"
        tests_out.to_csv(out_tests_out, index=False, float_format="%.8g")
        print(f"[OK] saved: {out_tests_out}")

        mean_in_o = float(np.nanmean(df_out["Out_In_pct"])) if len(df_out) else np.nan
        mean_anti_o = float(np.nanmean(df_out["Out_Anti_pct"])) if len(df_out) else np.nan
        mean_non_o = float(np.nanmean(df_out["Out_Noncorr_pct"])) if len(df_out) else np.nan

        p_global_o = float(tests_out.loc[0, "p_value"]) if len(tests_out) else np.nan
        p_in_anti_o = float(tests_out.loc[tests_out["comparison"] == "In vs Anti", "p_value_holm"].iloc[0]) \
            if (tests_out["comparison"] == "In vs Anti").any() else np.nan
        p_in_non_o = float(tests_out.loc[tests_out["comparison"] == "In vs Non", "p_value_holm"].iloc[0]) \
            if (tests_out["comparison"] == "In vs Non").any() else np.nan
        p_anti_non_o = float(tests_out.loc[tests_out["comparison"] == "Anti vs Non", "p_value_holm"].iloc[0]) \
            if (tests_out["comparison"] == "Anti vs Non").any() else np.nan

        summary_out_rows.append({
            "win": win,
            "step": step,
            "thr": thr,
            "n_datasets": int(len(df_out)),
            "mean_in": mean_in_o,
            "mean_anti": mean_anti_o,
            "mean_non": mean_non_o,
            "p_global": p_global_o,
            "p_in_anti": p_in_anti_o,
            "p_in_non": p_in_non_o,
            "p_anti_non": p_anti_non_o,
        })

    # ----- save across-WIN summaries -----
    if summary_base_rows:
        df_sum_base = pd.DataFrame(summary_base_rows).sort_values("win").reset_index(drop=True)
        out_sum_base = out_root / "summary_across_windows_base.csv"
        df_sum_base.to_csv(out_sum_base, index=False, float_format="%.8g")
        print(f"\n[OK] saved: {out_sum_base}")

        if MAKE_PLOTS:
            plot_mean_probs_vs_win(df_sum_base, out_root / "plot_mean_probs_vs_win_base.png",
                                   title="Mean state probabilities vs WIN [base/under]")
            plot_pvalues_vs_win(df_sum_base, out_root / "plot_pvalues_vs_win_base.png",
                                title="Significance (Friedman + posthoc Holm) vs WIN [base/under]")
            print(f"[OK] saved plots (base) into: {out_root}")

    if summary_out_rows:
        df_sum_out = pd.DataFrame(summary_out_rows).sort_values("win").reset_index(drop=True)
        out_sum_out = out_root / "summary_across_windows_out.csv"
        df_sum_out.to_csv(out_sum_out, index=False, float_format="%.8g")
        print(f"[OK] saved: {out_sum_out}")

        if MAKE_PLOTS:
            plot_mean_probs_vs_win(df_sum_out, out_root / "plot_mean_probs_vs_win_out.png",
                                   title="Mean state probabilities vs WIN [out/over]")
            plot_pvalues_vs_win(df_sum_out, out_root / "plot_pvalues_vs_win_out.png",
                                title="Significance (Friedman + posthoc Holm) vs WIN [out/over]")
            print(f"[OK] saved plots (out) into: {out_root}")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
