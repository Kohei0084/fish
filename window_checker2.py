#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sweep window size (WIN=10..90 step 5) and visualize
p = In/(In+Anti) as box+dot plots:

1) ALL: win10, win15, ... left-to-right in ONE figure
2) BY_GROUP: B_win10..B_win90, R_win10.., W_win10.. in ONE figure

Notes:
- This reproduces your current logic:
  - tailbeat = signed distance of kp5 from body axis (kp3->kp0 line)
  - low-pass filter then windowed corr (lag 0)
  - classify by corr threshold: In if r>POS_THR, Anti if r<NEG_THR else Non-corr
  - (optional) use distance threshold (kp3-kp3 mean) to select "under" windows only
  - per-dataset counts -> p = In/(In+Anti) -> sign test vs median 0.5

Minimal outputs only:
- fig_p_in_given_sync_all_by_window.pdf/.png
- fig_p_in_given_sync_by_group_by_window.pdf/.png
- table_p_in_given_sync_by_window_long.csv
- table_sign_tests_by_window.csv
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.stats import binomtest


# =========================
# User settings
# =========================
INPUT_DIR  = Path("data_fixed_id")          # folder containing yolo_pose_track_*_all_fixedid.csv
OUTPUT_DIR = Path("in_vs_anti_sweep_win")   # output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# window sweep
WIN_LIST = list(range(10, 91, 5))

# fps & filter
FPS = 30.0
LP_CUTOFF_HZ = 8.0

# thresholds for corr classification
POS_THR = 0.25
NEG_THR = -0.25

# distance threshold handling (to mimic your current "filtered/under" pipeline)
USE_UNDER_ONLY = True
MANUAL_DIST_THRESHOLD_PIXELS = 400.0  # keep constant across window sizes for fair comparison

# step (recommend: non-overlap => STEP=WIN)
STEP_MODE = "same_as_win"  # "same_as_win" or "fixed"
FIXED_STEP = 30            # used only if STEP_MODE=="fixed"

# plot styling
DPI_PNG = 600
FS_AX = 10.0
FS_TICK = 7.0
FS_ANN = 7.0

JITTER = 0.18
POINT_SIZE = 14
POINT_ALPHA = 0.85
POINT_EDGE_LW = 0.5

BOX_WIDTH_ALL = 0.45
BOX_WIDTH_GROUP = 0.35  # narrower (many boxes)

LW_AX = 0.9
LW_REF = 1.0

DOT_COLORS = {"B": "blue", "R": "red", "W": "gray", "Unknown": "black"}


# =========================
# Helpers: parsing / geometry
# =========================
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"


def lowpass(x, cutoff_hz, fs, order=3):
    nyq = fs / 2.0
    hi = cutoff_hz / nyq
    hi = min(max(hi, 1e-6), 0.999)
    b, a = butter(order, hi, btype="low")
    return filtfilt(b, a, x)


def normalize_frame_column(df):
    if "frame" not in df.columns:
        return np.arange(len(df), dtype=int)
    s = df["frame"]
    if np.issubdtype(s.dtype, np.number):
        return s.to_numpy(dtype=int)
    s_num = pd.to_numeric(s, errors="coerce")
    if s_num.notna().all():
        return s_num.to_numpy(dtype=int)
    s_str = s.astype(str)
    s_digits = s_str.str.extract(r"(\d+)")[0]
    s_num2 = pd.to_numeric(s_digits, errors="coerce")
    if s_num2.notna().all():
        return s_num2.to_numpy(dtype=int)
    return np.arange(len(df), dtype=int)


def detect_group_from_name(name: str):
    if "B-" in name:
        return "B"
    if "R-" in name:
        return "R"
    if "W-" in name:
        return "W"
    return "Unknown"


def extract_dataset_name(stem: str):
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
    tailbeat: signed distance of kp5 from this line:
      tailbeat = cross(b, t) / ||b||
      b = kp0 - kp3
      t = kp5 - kp3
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
    mask = norm_b > 1e-6
    tb[mask] = cross[mask] / norm_b[mask]
    return tb


def window_corr_no_lag(x, y, win, step):
    N = len(x)
    if N < win:
        return np.array([]), np.array([])
    starts = np.arange(0, N - win + 1, step)
    out = np.empty(len(starts), float)
    for i, s in enumerate(starts):
        xs = x[s:s+win]
        ys = y[s:s+win]
        if np.std(xs) == 0 or np.std(ys) == 0:
            out[i] = 0.0
        else:
            c = np.corrcoef(xs, ys)[0, 1]
            out[i] = 0.0 if np.isnan(c) else c
    return out, starts


def classify_state(corr):
    st = np.empty(len(corr), dtype=object)
    st[corr > POS_THR] = "In"
    st[corr < NEG_THR] = "Anti"
    mid = (corr <= POS_THR) & (corr >= NEG_THR)
    st[mid] = "Non-corr"
    return st


def window_mean_distance_kp3(df0, df1, win, step):
    x0 = df0[KP3_X_COL].to_numpy(float)
    y0 = df0[KP3_Y_COL].to_numpy(float)
    x1 = df1[KP3_X_COL].to_numpy(float)
    y1 = df1[KP3_Y_COL].to_numpy(float)

    N = len(x0)
    if N < win:
        return np.array([])
    starts = np.arange(0, N - win + 1, step)
    md = np.empty(len(starts), float)
    for i, s in enumerate(starts):
        dx = x0[s:s+win] - x1[s:s+win]
        dy = y0[s:s+win] - y1[s:s+win]
        md[i] = np.sqrt(dx*dx + dy*dy).mean()
    return md


# =========================
# Stats & plotting
# =========================
def sign_test_vs_median(p, median0=0.5, alternative="two-sided"):
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    gt = int(np.sum(p > median0))
    lt = int(np.sum(p < median0))
    n = gt + lt
    if n == 0:
        return np.nan, gt, lt, n
    return binomtest(k=gt, n=n, p=0.5, alternative=alternative).pvalue, gt, lt, n


def p_to_stars(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def format_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.3g}"


def set_rc():
    plt.rcParams.update({
        "font.size": FS_AX,
        "axes.linewidth": LW_AX,
        "xtick.major.width": LW_AX,
        "ytick.major.width": LW_AX,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "figure.dpi": 120,
        "savefig.dpi": DPI_PNG,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_box_with_points(ax, x, y, rng, box_width, point_color="black"):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y)

    if n >= 2:
        bp = ax.boxplot(
            [y],
            positions=[x],
            widths=box_width,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor="white", edgecolor="black", linewidth=LW_AX),
            medianprops=dict(color="black", linewidth=LW_AX),
            whiskerprops=dict(color="black", linewidth=LW_AX),
            capprops=dict(color="black", linewidth=LW_AX),
        )
        for element in ["boxes", "medians", "whiskers", "caps"]:
            for artist in bp[element]:
                artist.set_zorder(1)
    elif n == 1:
        ax.plot([x], [y[0]], marker="o", markersize=4.0, color=point_color, zorder=3)
    else:
        # no data
        return

    jitter = rng.uniform(-JITTER, JITTER, size=n)
    xs = np.full(n, x, dtype=float) + jitter
    ax.scatter(
        xs, y,
        s=POINT_SIZE,
        alpha=POINT_ALPHA,
        zorder=3,
        c=point_color,
        edgecolors="white",
        linewidths=POINT_EDGE_LW,
    )


# =========================
# Core: compute per-dataset p for each WIN
# =========================
def compute_p_table_for_win(win: int) -> pd.DataFrame:
    step = win if STEP_MODE == "same_as_win" else int(FIXED_STEP)

    csv_files = sorted(INPUT_DIR.glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in: {INPUT_DIR.resolve()}")

    rows = []
    thr = float(MANUAL_DIST_THRESHOLD_PIXELS)

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if "track_id" not in df.columns:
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

        df0 = df0_all.loc[common].reset_index(drop=False)
        df1 = df1_all.loc[common].reset_index(drop=False)

        need = [KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
        if any(c not in df0.columns or c not in df1.columns for c in need):
            continue

        tb0 = compute_tailbeat_from_df(df0)
        tb1 = compute_tailbeat_from_df(df1)
        tb0_lp = lowpass(tb0, LP_CUTOFF_HZ, FPS)
        tb1_lp = lowpass(tb1, LP_CUTOFF_HZ, FPS)

        corr, _ = window_corr_no_lag(tb0_lp, tb1_lp, win=win, step=step)
        if corr.size == 0:
            continue

        states = classify_state(corr)

        mean_d = window_mean_distance_kp3(df0, df1, win=win, step=step)
        L = min(len(states), len(mean_d))
        states = states[:L]
        mean_d = mean_d[:L]

        if USE_UNDER_ONLY:
            mask = np.isfinite(mean_d) & (mean_d <= thr)
        else:
            mask = np.isfinite(mean_d)

        st = states[mask]
        in_ct = int(np.sum(st == "In"))
        an_ct = int(np.sum(st == "Anti"))
        non_ct = int(np.sum(st == "Non-corr"))
        n_win = int(len(st))

        dataset = extract_dataset_name(csv_path.stem)
        group = detect_group_from_name(csv_path.stem)

        n_sync = in_ct + an_ct
        p_in = (in_ct / n_sync) if n_sync > 0 else np.nan

        rows.append({
            "dataset": dataset,
            "group": group,
            "win": int(win),
            "step": int(step),
            "n_windows_used": n_win,
            "In_count": in_ct,
            "Anti_count": an_ct,
            "Noncorr_count": non_ct,
            "n_sync": int(n_sync),
            "p_in_given_sync": float(p_in) if np.isfinite(p_in) else np.nan,
        })

    out = pd.DataFrame(rows)
    return out


def main():
    set_rc()

    # ---- compute long table (dataset x win) ----
    all_tables = []
    sign_rows = []

    for win in WIN_LIST:
        dfw = compute_p_table_for_win(win)
        all_tables.append(dfw)

        # overall sign test for this win
        p_all = dfw["p_in_given_sync"].to_numpy(float)
        p_all = p_all[np.isfinite(p_all)]
        pv, gt, lt, n = sign_test_vs_median(p_all, median0=0.5, alternative="two-sided")
        sign_rows.append({
            "win": win,
            "N_datasets_with_p": int(len(p_all)),
            "pvalue_sign": float(pv) if np.isfinite(pv) else np.nan,
            "n_gt_0p5": int(gt),
            "n_lt_0p5": int(lt),
            "n_non_ties": int(n),
            "median_p": float(np.median(p_all)) if len(p_all) else np.nan,
            "mean_p": float(np.mean(p_all)) if len(p_all) else np.nan,
        })

    df_long = pd.concat(all_tables, ignore_index=True)
    df_long.to_csv(OUTPUT_DIR / "table_p_in_given_sync_by_window_long.csv", index=False)

    df_sign = pd.DataFrame(sign_rows)
    df_sign.to_csv(OUTPUT_DIR / "table_sign_tests_by_window.csv", index=False)

    # ---- Figure 1: ALL windows in one plot ----
    rng = np.random.default_rng(0)

    wins = WIN_LIST
    x_positions = np.arange(1, len(wins) + 1)

    # dynamic figure width
    fig_w = max(8.0, 0.45 * len(wins) + 2.0)
    fig_h = 3.4

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(top=0.86, bottom=0.26)

    ax.axhline(0.5, linestyle="--", linewidth=LW_REF, color="black", zorder=0)

    for x, w in zip(x_positions, wins):
        p = df_long.loc[df_long["win"] == w, "p_in_given_sync"].to_numpy(float)
        p = p[np.isfinite(p)]
        draw_box_with_points(ax, x=x, y=p, rng=rng, box_width=BOX_WIDTH_ALL, point_color="black")

    ax.set_xlim(0.4, len(wins) + 0.6)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"win{w}" for w in wins], fontsize=FS_TICK, rotation=90)
    ax.set_ylabel(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$", fontsize=FS_AX)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_title("p=In/(In+Anti) by window size (All datasets)", fontsize=FS_AX, pad=10)

    fig.savefig(OUTPUT_DIR / "fig_p_in_given_sync_all_by_window.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig_p_in_given_sync_all_by_window.png", bbox_inches="tight", dpi=DPI_PNG)
    plt.close(fig)

    # ---- Figure 2: BY_GROUP windows (B then R then W) in one plot ----
    rng = np.random.default_rng(1)
    groups_order = ["B", "R", "W"]

    labels = []
    data_list = []
    color_list = []

    for g in groups_order:
        for w in wins:
            labels.append(f"{g}_win{w}")
            p = df_long.loc[(df_long["group"] == g) & (df_long["win"] == w), "p_in_given_sync"].to_numpy(float)
            p = p[np.isfinite(p)]
            data_list.append(p)
            color_list.append(DOT_COLORS.get(g, "black"))

    x2 = np.arange(1, len(labels) + 1)

    fig_w2 = max(14.0, 0.32 * len(labels) + 2.0)  # 51 boxes => ~18in
    fig_h2 = 3.6

    fig = plt.figure(figsize=(fig_w2, fig_h2))
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(top=0.86, bottom=0.34)

    ax.axhline(0.5, linestyle="--", linewidth=LW_REF, color="black", zorder=0)

    for x, p, col in zip(x2, data_list, color_list):
        draw_box_with_points(ax, x=x, y=p, rng=rng, box_width=BOX_WIDTH_GROUP, point_color=col)

    # separators between groups
    n_per_group = len(wins)
    for k in range(1, len(groups_order)):
        boundary = k * n_per_group + 0.5
        ax.axvline(boundary, color="black", linewidth=0.6, linestyle=":", alpha=0.7)

    ax.set_xlim(0.4, len(labels) + 0.6)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=FS_TICK, rotation=90)

    ax.set_ylabel(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$", fontsize=FS_AX)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_title("p=In/(In+Anti) by window size (B then R then W)", fontsize=FS_AX, pad=10)

    fig.savefig(OUTPUT_DIR / "fig_p_in_given_sync_by_group_by_window.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig_p_in_given_sync_by_group_by_window.png", bbox_inches="tight", dpi=DPI_PNG)
    plt.close(fig)

    print(f"[OK] Saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
