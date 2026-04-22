#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
WIN sweep (10..90 step 5) for p = In/(In+Anti) and box+dot plots with sign-test p-values.

- Reads YOLO pose CSVs (*_all_fixedid.csv etc.) containing track_id 0/1 and keypoints.
- Computes tailbeat (signed distance of kp5 from body-axis line kp3->kp0) for each track.
- Low-pass filters tailbeat.
- Computes windowed correlation (lag=0) and classifies:
    In   if corr > POS_THR
    Anti if corr < NEG_THR
    Non  otherwise
- For each dataset & WIN:
    p = In_count / (In_count + Anti_count)  (ONLY windows where state is In or Anti)
    (If In+Anti==0 => p=NaN for that dataset/WIN)

Figures:
  1) All datasets: one box+dot per WIN (win10, win15, ..., win90)
  2) By group: B_win10..B_win90, then R_..., then W_... on ONE wide figure
     (boxes colored by group)
  -> For each box, we run a two-sided sign test vs median 0.5 and annotate
     INSIDE the plot frame (not above the axes/title).

Outputs in OUTPUT_DIR:
  - p_in_given_sync_long.csv        (dataset, group, win, p, n_sync, In, Anti, Non)
  - fig_p_in_given_sync_all_by_window.png/.pdf
  - fig_p_in_given_sync_by_group_by_window.png/.pdf
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.stats import binomtest


# =========================
# User settings
# =========================
INPUT_DIR  = r"data_fixed_id"                 # folder of CSVs
OUTPUT_DIR = r"in_vs_anti_sweep_win/p_in_given_sync_win_sweep"     # output folder

# window sweep
WIN_START = 10
WIN_END   = 90
WIN_STEP  = 5

# window stepping: "equal" => step=win (non-overlap), "half" => step=win//2
STEP_MODE = "equal"

# signal processing
FPS = 30.0
LP_CUTOFF_HZ = 8.0
LP_ORDER = 3

# state thresholds
POS_THR = 0.25
NEG_THR = -0.25

# keypoint columns
KP0_X_COL = "kp0_x"
KP0_Y_COL = "kp0_y"
KP3_X_COL = "kp3_x"
KP3_Y_COL = "kp3_y"
KP5_X_COL = "kp5_x"
KP5_Y_COL = "kp5_y"

# plotting controls
SAVE_DPI = 300

FIGSIZE_ALL   = (16, 5)    # width, height
FIGSIZE_GROUP = (28, 6)    # wide figure
FONTSIZE      = 14
TICK_FONTSIZE = 12
TITLE_FONTSIZE = 16

BOX_WIDTH_ALL   = 0.55
BOX_WIDTH_GROUP = 0.38

DOT_SIZE = 45
DOT_ALPHA = 0.9
JITTER_SD = 0.08

# where to place p-value annotation INSIDE axes
# (we expand ylim slightly above 1.0 and place text there)
YMAX_PAD = 0.12           # ylim becomes [0, 1+YMAX_PAD]
Y_ANN_FRAC = 0.98         # fraction of (0..1+pad) to place annotation (close to top)

# annotation style
ANN_ROT = 90
ANN_FONTSIZE = 10
ANN_BBOX = dict(facecolor="white", alpha=0.75, edgecolor="none", boxstyle="round,pad=0.15")

# group styling
GROUP_ORDER = ["B", "R", "W"]
GROUP_COLORS = {"B": "blue", "R": "red", "W": "gray"}


# =========================
# Helpers (I/O + compute)
# =========================
def infer_group_from_name(name: str) -> str:
    # robust: find "-B-" or "2-B" etc.
    if "2-B" in name or "-B-" in name:
        return "B"
    if "2-R" in name or "-R-" in name:
        return "R"
    if "2-W" in name or "-W-" in name:
        return "W"
    m = re.search(r"2-([BRW])", name)
    return m.group(1) if m else "Unknown"


def extract_dataset_name(stem: str) -> str:
    # keeps your previous convention if present
    m = re.search(r"yolo_pose_track_(.+?)_all_fixedid", stem)
    if m:
        return m.group(1)
    m = re.search(r"yolo_pose_track_(.+?)_", stem)
    if m:
        return m.group(1)
    return stem


def normalize_frame_column(df: pd.DataFrame) -> np.ndarray:
    """Return int frame array; robust to 'frame_123' strings."""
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
    wn = min(max(cutoff_hz / nyq, 1e-6), 0.999)
    b, a = butter(order, wn, btype="low")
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
    norm_b = np.sqrt(bx * bx + by * by)

    tb = np.full_like(cross, np.nan, dtype=float)
    m = np.isfinite(norm_b) & (norm_b > 1e-6)
    tb[m] = cross[m] / norm_b[m]
    # replace remaining NaNs with 0 to keep correlation stable (or keep NaN and handle)
    tb = np.nan_to_num(tb, nan=0.0)
    return tb


def window_corr_no_lag(x: np.ndarray, y: np.ndarray, win: int, step: int) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    N = min(len(x), len(y))
    if N < win:
        return np.array([]), np.array([])
    starts = np.arange(0, N - win + 1, step, dtype=int)
    corr = np.zeros(len(starts), dtype=float)

    for i, s in enumerate(starts):
        xs = x[s:s + win]
        ys = y[s:s + win]
        if xs.size < 2 or np.std(xs) == 0 or np.std(ys) == 0:
            corr[i] = 0.0
        else:
            c = np.corrcoef(xs, ys)[0, 1]
            corr[i] = 0.0 if np.isnan(c) else float(c)
    return corr, starts


def classify_states(corr: np.ndarray, pos_thr: float, neg_thr: float) -> np.ndarray:
    out = []
    for c in np.asarray(corr, float):
        if c > pos_thr:
            out.append("In")
        elif c < neg_thr:
            out.append("Anti")
        else:
            out.append("Non")
    return np.asarray(out, dtype=object)


def compute_p_for_dataset_one_win(csv_path: Path, win: int, step: int) -> Dict:
    df = pd.read_csv(csv_path)

    required = ["track_id", KP0_X_COL, KP0_Y_COL, KP3_X_COL, KP3_Y_COL, KP5_X_COL, KP5_Y_COL]
    if any(c not in df.columns for c in required):
        return {}

    df = df.copy()
    df["frame_num"] = normalize_frame_column(df)

    # split
    df0_all = df[df["track_id"] == 0].sort_values("frame_num").set_index("frame_num")
    df1_all = df[df["track_id"] == 1].sort_values("frame_num").set_index("frame_num")
    if len(df0_all) == 0 or len(df1_all) == 0:
        return {}

    common = np.intersect1d(df0_all.index.values, df1_all.index.values)
    if len(common) < win:
        return {}

    df0 = df0_all.loc[common].reset_index(drop=True)
    df1 = df1_all.loc[common].reset_index(drop=True)

    tb0 = compute_tailbeat_from_df(df0)
    tb1 = compute_tailbeat_from_df(df1)

    tb0_lp = lowpass(tb0, LP_CUTOFF_HZ, FPS, order=LP_ORDER)
    tb1_lp = lowpass(tb1, LP_CUTOFF_HZ, FPS, order=LP_ORDER)

    corr, _ = window_corr_no_lag(tb0_lp, tb1_lp, win=win, step=step)
    if corr.size == 0:
        return {}

    states = classify_states(corr, POS_THR, NEG_THR)
    n_in = int(np.sum(states == "In"))
    n_anti = int(np.sum(states == "Anti"))
    n_non = int(np.sum(states == "Non"))
    n_sync = n_in + n_anti

    p = (n_in / n_sync) if n_sync > 0 else np.nan

    stem = csv_path.stem
    dataset = extract_dataset_name(stem)
    group = infer_group_from_name(stem)

    return dict(
        dataset=dataset,
        group=group,
        win=win,
        p=p,
        n_sync=n_sync,
        In=n_in,
        Anti=n_anti,
        Non=n_non,
    )


# =========================
# Sign test annotation
# =========================
def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n.a."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "nan"
    if p < 1e-4:
        return "<1e-4"
    # match your style like 0.00391
    return f"{p:.4g}"


def sign_test_vs_0p5(vals: np.ndarray, eps_tie: float = 1e-12) -> Tuple[float, int]:
    """
    Two-sided sign test vs 0.5:
      - remove ties (|x-0.5|<=eps_tie)
      - count k = #vals > 0.5 among remaining n
      - p = BinomTest(k, n, 0.5, two-sided)
    """
    x = np.asarray(vals, float)
    x = x[np.isfinite(x)]
    x = x[np.abs(x - 0.5) > eps_tie]
    n = int(x.size)
    if n == 0:
        return np.nan, 0
    k = int(np.sum(x > 0.5))
    p = float(binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    return p, n


# =========================
# Plotting
# =========================
def _set_rcparams():
    plt.rcParams.update({
        "font.size": FONTSIZE,
        "axes.titlesize": TITLE_FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": TICK_FONTSIZE,
        "ytick.labelsize": TICK_FONTSIZE,
        "legend.fontsize": TICK_FONTSIZE,
    })


def _apply_box_style(bp, facecolor=None, alpha=0.0):
    # classic white boxes with black edges (like your current figure)
    for box in bp["boxes"]:
        if facecolor is not None:
            box.set_facecolor(facecolor)
            box.set_alpha(alpha)
        box.set_linewidth(2.0)
        box.set_edgecolor("black")

    for k in ["whiskers", "caps", "medians"]:
        for line in bp[k]:
            line.set_color("black")
            line.set_linewidth(2.0)


def plot_all_by_window(df_long: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    wins = sorted(df_long["win"].unique())
    labels = [f"win{w}" for w in wins]
    data = [df_long.loc[df_long["win"] == w, "p"].to_numpy(float) for w in wins]

    _set_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE_ALL)

    pos = np.arange(len(wins), dtype=float)

    bp = ax.boxplot(
        data,
        positions=pos,
        widths=BOX_WIDTH_ALL,
        patch_artist=True,
        showfliers=False,
    )
    _apply_box_style(bp, facecolor="white", alpha=1.0)

    # dots
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        xj = rng.normal(loc=pos[i], scale=JITTER_SD, size=vals.size)
        ax.scatter(
            xj, vals,
            s=DOT_SIZE,
            color="black",
            edgecolor="white",
            linewidth=0.8,
            alpha=DOT_ALPHA,
            zorder=3,
        )

    # reference line
    ax.axhline(0.5, linestyle="--", color="black", linewidth=2.0, alpha=0.9)

    # y-limits: keep ticks 0..1 but give space for annotation inside frame
    ax.set_ylim(0.0, 1.0 + YMAX_PAD)
    ax.set_yticks(np.linspace(0, 1.0, 6))

    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$")
    ax.set_title(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$ by window size (All datasets)", pad=18)

    # annotate sign-test INSIDE axes near top
    y_annot = (1.0 + YMAX_PAD) * Y_ANN_FRAC
    for i, vals in enumerate(data):
        pval, n = sign_test_vs_0p5(vals)
        stars = p_to_stars(pval)
        txt = f"{stars}\np={format_p(pval)}\nN={n}"
        ax.text(
            pos[i], y_annot, txt,
            ha="center", va="top",
            rotation=ANN_ROT,
            fontsize=ANN_FONTSIZE,
            bbox=ANN_BBOX,
            clip_on=True,
            zorder=5,
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_by_group_by_window(df_long: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    _set_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE_GROUP)

    wins = sorted(df_long["win"].unique())
    pos = []
    labels = []
    datas = []
    colors = []

    # build sequence: B_win10.., R_win10.., W_win10..
    x = 0.0
    for g in GROUP_ORDER:
        for w in wins:
            sub = df_long[(df_long["group"] == g) & (df_long["win"] == w)]
            vals = sub["p"].to_numpy(float)
            datas.append(vals)
            pos.append(x)
            labels.append(f"{g}_win{w}")
            colors.append(GROUP_COLORS.get(g, "gray"))
            x += 1.0
        # small gap between groups
        x += 0.8

    pos = np.array(pos, float)

    bp = ax.boxplot(
        datas,
        positions=pos,
        widths=BOX_WIDTH_GROUP,
        patch_artist=True,
        showfliers=False,
    )

    # style boxes per group color (light fill)
    # matplotlib returns boxes in order of datas
    for box, c in zip(bp["boxes"], colors):
        box.set_facecolor(c)
        box.set_alpha(0.18)
        box.set_edgecolor("black")
        box.set_linewidth(2.0)
    for k in ["whiskers", "caps", "medians"]:
        for line in bp[k]:
            line.set_color("black")
            line.set_linewidth(2.0)

    # dots
    rng = np.random.default_rng(0)
    for i, vals in enumerate(datas):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        xj = rng.normal(loc=pos[i], scale=JITTER_SD * 0.85, size=vals.size)
        # dot color matches group
        ax.scatter(
            xj, vals,
            s=DOT_SIZE * 0.85,
            color=colors[i],
            edgecolor="white",
            linewidth=0.7,
            alpha=DOT_ALPHA,
            zorder=3,
        )

    # reference line
    ax.axhline(0.5, linestyle="--", color="black", linewidth=2.0, alpha=0.9)

    # y-limits: keep ticks 0..1 but give space for annotation inside frame
    ax.set_ylim(0.0, 1.0 + YMAX_PAD)
    ax.set_yticks(np.linspace(0, 1.0, 6))

    ax.set_ylabel(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$")
    ax.set_title(r"$p = \mathrm{In}/(\mathrm{In}+\mathrm{Anti})$ by window size (B then R then W)", pad=18)

    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=90)

    # vertical separators between groups
    # find last position of each group block
    # We inserted a +0.8 gap; separators can be mid-gap.
    n_w = len(wins)
    # positions are contiguous per group with the gaps
    # B block: indices [0..n_w-1], R block starts at n_w + gap offset
    # We'll compute approximate separators using the pos values
    if len(pos) > 0:
        # separator after B block
        idx_B_last = n_w - 1
        idx_R_first = n_w
        if idx_R_first < len(pos):
            sep1 = 0.5 * (pos[idx_B_last] + pos[idx_R_first])
            ax.axvline(sep1, color="black", linestyle=":", linewidth=1.2, alpha=0.6)
        # separator after R block
        idx_R_last = (2 * n_w) - 1
        idx_W_first = (2 * n_w)
        if idx_W_first < len(pos):
            sep2 = 0.5 * (pos[idx_R_last] + pos[idx_W_first])
            ax.axvline(sep2, color="black", linestyle=":", linewidth=1.2, alpha=0.6)

    # annotate sign-test INSIDE axes near top
    y_annot = (1.0 + YMAX_PAD) * Y_ANN_FRAC
    for i, vals in enumerate(datas):
        pval, n = sign_test_vs_0p5(vals)
        stars = p_to_stars(pval)
        txt = f"{stars}\np={format_p(pval)}\nN={n}"
        ax.text(
            pos[i], y_annot, txt,
            ha="center", va="top",
            rotation=ANN_ROT,
            fontsize=ANN_FONTSIZE,
            bbox=ANN_BBOX,
            clip_on=True,
            zorder=5,
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=SAVE_DPI)
    fig.savefig(out_pdf)
    plt.close(fig)


# =========================
# Main
# =========================
def main() -> None:
    in_dir = Path(INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # find csvs
    csv_files = sorted(in_dir.glob("yolo_pose_track_*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(in_dir.glob("*_all_fixedid.csv"))
    if not csv_files:
        csv_files = sorted(in_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {in_dir}")

    # windows
    win_list = list(range(WIN_START, WIN_END + 1, WIN_STEP))
    if STEP_MODE == "equal":
        step_func = lambda w: int(w)
    elif STEP_MODE == "half":
        step_func = lambda w: max(1, int(w // 2))
    else:
        raise ValueError("STEP_MODE must be 'equal' or 'half'")

    rows: List[Dict] = []

    for win in win_list:
        step = step_func(win)
        print(f"[INFO] WIN={win}, STEP={step}")
        for p in csv_files:
            rec = compute_p_for_dataset_one_win(p, win=win, step=step)
            if not rec:
                continue
            rows.append(rec)

    if not rows:
        raise RuntimeError("No valid results produced. Check CSV columns and track_id availability.")

    df = pd.DataFrame(rows)

    # Save long table
    out_csv = out_dir / "p_in_given_sync_long.csv"
    df.to_csv(out_csv, index=False, float_format="%.6g")
    print(f"[OK] saved: {out_csv}")

    # All plot
    out_png1 = out_dir / "fig_p_in_given_sync_all_by_window.png"
    out_pdf1 = out_dir / "fig_p_in_given_sync_all_by_window.pdf"
    plot_all_by_window(df, out_png1, out_pdf1)
    print(f"[OK] saved: {out_png1}")

    # By group plot (only B/R/W, skip Unknown if present)
    df2 = df[df["group"].isin(GROUP_ORDER)].copy()
    out_png2 = out_dir / "fig_p_in_given_sync_by_group_by_window.png"
    out_pdf2 = out_dir / "fig_p_in_given_sync_by_group_by_window.pdf"
    plot_by_group_by_window(df2, out_png2, out_pdf2)
    print(f"[OK] saved: {out_png2}")

    print("[DONE]")


if __name__ == "__main__":
    main()
