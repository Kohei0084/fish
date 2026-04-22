#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch kp3-kp3 distance (track_id 0 vs 1) from YOLO pose CSVs.

Adds in this version:
  1) Figure size / font size are configurable via USER SETTINGS.
  2) On the output distribution plots (PMF-like lines, 100 bins),
     draw vertical dashed lines at the specified percentiles
     (distance thresholds from the "closest side"), and annotate the
     corresponding percentage values.

Important note about "closest-side %":
  - Your quantiles are computed as q% of the distance distribution (lower tail),
    i.e., "the distance such that the closest q% frames are within it".
  - The plotted dashed lines use the same definition.

Outputs (written into OUTPUT_DIR):
  - Same as previous script + updated figures with percentile markers:
    * dist_pmf_groups_pixels.png
    * dist_pmf_groups_cm.png
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# User settings
# =========================
INPUT_DIR  = r"data_fixed_id"
OUTPUT_DIR = r"output_for_paper\distance"

PIX_PER_CM = 12.0
N_BINS     = 100

# Percentiles (closest-side %) to compute and also draw on plots
Q_LIST     = [50, 60, 70, 75, 80, 90, 95, 99]

# 30 frames = 1 second at 30 fps
BLOCK_FRAMES = 30

# ---- Figure appearance controls (NEW) ----
FIGSIZE_PMF = (10, 5)        # inches, e.g., (12, 6)
DPI         = 300
FONTSIZE    = 14             # base font size
LINEWIDTH   = 2.5
GRID_ALPHA  = 0.3

# Percentile marker style (NEW)
PCTL_LINESTYLE = "--"
PCTL_LINEWIDTH = 1.6
PCTL_ALPHA     = 0.9
PCTL_TEXT_FONTSIZE = 11
PCTL_TEXT_ROTATION = 90      # vertical label
PCTL_TEXT_Y_FRAC   = 0.92    # y position as a fraction of axis height
PCTL_LABEL_FMT     = "{q}%"  # label text, e.g. "75%"


# =========================
# Helpers
# =========================
def infer_group_from_name(name: str) -> str | None:
    if "2-B" in name:
        return "B"
    if "2-R" in name:
        return "R"
    if "2-W" in name:
        return "W"
    m = re.search(r"2-([BRW])", name)
    return m.group(1) if m else None


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def compute_kp3_distance_per_frame(csv_path: Path) -> pd.Series:
    """
    Returns: pd.Series indexed by frame (int), values=distance (pixels),
             frames with both track_id 0 and 1 only.
    """
    df = pd.read_csv(csv_path)

    required = {"frame", "track_id", "kp3_x", "kp3_y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {sorted(missing)}")

    df = _coerce_numeric(df, ["frame", "track_id", "kp3_x", "kp3_y"])
    df = df.dropna(subset=["frame", "track_id", "kp3_x", "kp3_y"])

    df["track_id"] = df["track_id"].astype(int)
    df["frame"] = df["frame"].astype(int)

    sub = df.loc[df["track_id"].isin([0, 1]), ["frame", "track_id", "kp3_x", "kp3_y"]].copy()
    if sub.empty:
        return pd.Series(dtype=float, name=csv_path.stem)

    sub = sub.sort_values(["frame", "track_id"]).drop_duplicates(["frame", "track_id"], keep="first")
    pv = sub.pivot(index="frame", columns="track_id", values=["kp3_x", "kp3_y"])

    dx = pv[("kp3_x", 0)] - pv[("kp3_x", 1)]
    dy = pv[("kp3_y", 0)] - pv[("kp3_y", 1)]
    dist = np.sqrt(dx * dx + dy * dy).dropna()

    dist.name = csv_path.stem
    dist.index = dist.index.astype(int)
    return dist


def quantile_table_from_column(d_long: pd.DataFrame, dist_col: str, q_list: list[int], unit_suffix: str) -> pd.DataFrame:
    """
    Rows: B, R, W, ALL
    Columns: q{p}_{unit_suffix} for p in q_list, plus n_samples.
    """
    rows = []
    dist_all = pd.to_numeric(d_long[dist_col], errors="coerce").to_numpy(dtype=float)

    for key in ["B", "R", "W", "ALL"]:
        if key == "ALL":
            arr = dist_all
        else:
            arr = pd.to_numeric(d_long.loc[d_long["group"] == key, dist_col], errors="coerce").to_numpy(dtype=float)

        arr = arr[np.isfinite(arr)]
        row = {"group": key, "n_samples": int(arr.size)}
        for q in q_list:
            row[f"q{q}_{unit_suffix}"] = float(np.quantile(arr, q / 100.0)) if arr.size else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def make_30f_block_means(d_long: pd.DataFrame, block_frames: int = 30) -> pd.DataFrame:
    """
    Output columns:
      dataset, group, block_index, frame_start, frame_end,
      dist_px_30fmean, dist_cm_30fmean, n_frames
    """
    if d_long.empty:
        return pd.DataFrame(
            columns=[
                "dataset", "group", "block_index", "frame_start", "frame_end",
                "dist_px_30fmean", "dist_cm_30fmean", "n_frames"
            ]
        )

    d = d_long.copy()
    d["frame"] = pd.to_numeric(d["frame"], errors="coerce")
    d = d.dropna(subset=["frame"])
    d["frame"] = d["frame"].astype(int)

    d["block_index"] = (d["frame"] // block_frames).astype(int)

    agg = (
        d.groupby(["dataset", "group", "block_index"], as_index=False)
         .agg(
             frame_start=("frame", "min"),
             frame_end=("frame", "max"),
             dist_px_30fmean=("dist_px", "mean"),
             dist_cm_30fmean=("dist_cm", "mean"),
             n_frames=("dist_cm", "size"),
         )
    )
    return agg


def _apply_matplotlib_style(fontsize: int) -> None:
    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize,
        "axes.labelsize": fontsize,
        "xtick.labelsize": max(8, fontsize - 2),
        "ytick.labelsize": max(8, fontsize - 2),
        "legend.fontsize": max(8, fontsize - 2),
    })


def plot_group_pmf_overlay_with_percentiles(
    d_long: pd.DataFrame,
    value_col: str,
    xlabel: str,
    out_path: Path,
    n_bins: int,
    figsize: tuple[float, float],
    dpi: int,
    fontsize: int,
    linewidth: float,
    q_list: list[int],
) -> None:
    """
    PMF-like line plot per group + vertical dashed percentile markers + labels.
    Percentile markers are computed from ALL frames (not per group) for this unit.
    """
    _apply_matplotlib_style(fontsize)

    # global bin edges across all groups
    vals = pd.to_numeric(d_long[value_col], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError(f"No finite values found in {value_col} for plotting.")

    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0

    edges = np.linspace(vmin, vmax, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    color_map = {"B": "blue", "R": "red", "W": "gray"}

    fig, ax = plt.subplots(figsize=figsize)

    # group lines
    for g in ["B", "R", "W"]:
        gvals = pd.to_numeric(d_long.loc[d_long["group"] == g, value_col], errors="coerce").to_numpy(dtype=float)
        gvals = gvals[np.isfinite(gvals)]
        if gvals.size == 0:
            continue
        counts, _ = np.histogram(gvals, bins=edges)
        frac = counts / counts.sum()
        ax.plot(centers, frac, linewidth=linewidth, label=g, color=color_map[g])

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of frames")
    ax.set_title("Distance distribution by group (B/R/W)\n(all frames; no distance outlier removal)")
    ax.grid(True, alpha=GRID_ALPHA)
    ax.legend()

    # percentile vertical lines (computed from ALL frames)
    q_vals = []
    for q in q_list:
        try:
            qv = float(np.quantile(vals, q / 100.0))
        except Exception:
            qv = np.nan
        q_vals.append((q, qv))

    # place labels at a fixed fraction of y-range
    y_top = ax.get_ylim()[1]
    y_text = y_top * PCTL_TEXT_Y_FRAC

    for q, qv in q_vals:
        if not np.isfinite(qv):
            continue
        ax.axvline(qv, linestyle=PCTL_LINESTYLE, linewidth=PCTL_LINEWIDTH, alpha=PCTL_ALPHA, color="black")
        ax.text(
            qv,
            y_text,
            PCTL_LABEL_FMT.format(q=q),
            rotation=PCTL_TEXT_ROTATION,
            ha="right",
            va="top",
            fontsize=PCTL_TEXT_FONTSIZE,
            color="black",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.7),
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# =========================
# Main
# =========================
def main() -> None:
    in_dir = Path(INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(in_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {in_dir}")

    wide_series = []
    long_rows = []

    for p in csv_files:
        group = infer_group_from_name(p.name)
        if group is None:
            print(f"[SKIP] cannot infer group from filename: {p.name}")
            continue

        dist_px = compute_kp3_distance_per_frame(p)
        if dist_px.empty:
            print(f"[SKIP] no valid frames with both track_id 0&1: {p.name}")
            continue

        dataset = p.stem
        wide_series.append(dist_px.rename(dataset))

        tmp = pd.DataFrame(
            {
                "dataset": dataset,
                "group": group,
                "frame": dist_px.index.astype(int),
                "dist_px": dist_px.to_numpy(dtype=float),
            }
        )
        tmp["dist_cm"] = tmp["dist_px"] / PIX_PER_CM
        long_rows.append(tmp)

        print(f"[OK] {p.name}: group={group}, n_frames={len(tmp)}")

    if not wide_series or not long_rows:
        raise RuntimeError("No usable CSVs were processed. Check filenames and columns.")

    # ---- per-frame long / wide ----
    d_long = pd.concat(long_rows, ignore_index=True)

    d_wide_px = pd.concat(wide_series, axis=1)
    d_wide_px.index = pd.to_numeric(d_wide_px.index, errors="coerce")
    d_wide_px = d_wide_px[~d_wide_px.index.isna()]
    d_wide_px.index = d_wide_px.index.astype(int)
    d_wide_px = d_wide_px.sort_index()

    d_wide_cm = d_wide_px / PIX_PER_CM

    wide_px_path = out_dir / "distance_kp3_wide_pixels.csv"
    wide_cm_path = out_dir / "distance_kp3_wide_cm.csv"
    d_wide_px.to_csv(wide_px_path, index=True)
    d_wide_cm.to_csv(wide_cm_path, index=True)

    long_path = out_dir / "distance_kp3_long.csv"
    d_long.to_csv(long_path, index=False)

    # ---- plots (per-frame distributions) with percentile markers ----
    plot_group_pmf_overlay_with_percentiles(
        d_long=d_long,
        value_col="dist_px",
        xlabel="Mean distance of kp3 (pixels)",
        out_path=out_dir / "dist_pmf_groups_pixels.png",
        n_bins=N_BINS,
        figsize=FIGSIZE_PMF,
        dpi=DPI,
        fontsize=FONTSIZE,
        linewidth=LINEWIDTH,
        q_list=Q_LIST,
    )
    plot_group_pmf_overlay_with_percentiles(
        d_long=d_long,
        value_col="dist_cm",
        xlabel="Mean distance of kp3 (cm)  [12 px = 1 cm]",
        out_path=out_dir / "dist_pmf_groups_cm.png",
        n_bins=N_BINS,
        figsize=FIGSIZE_PMF,
        dpi=DPI,
        fontsize=FONTSIZE,
        linewidth=LINEWIDTH,
        q_list=Q_LIST,
    )

    # ---- quantiles (per-frame) : pixels + cm ----
    q_px_df = quantile_table_from_column(d_long, dist_col="dist_px", q_list=Q_LIST, unit_suffix="px")
    q_px_path = out_dir / "distance_quantiles_pixels.csv"
    q_px_df.to_csv(q_px_path, index=False)

    q_cm_df = quantile_table_from_column(d_long, dist_col="dist_cm", q_list=Q_LIST, unit_suffix="cm")
    q_cm_path = out_dir / "distance_quantiles_cm.csv"
    q_cm_df.to_csv(q_cm_path, index=False)

    # ---- 30-frame block-mean distances ----
    d_long_30 = make_30f_block_means(d_long, block_frames=BLOCK_FRAMES)
    long_30_path = out_dir / "distance_kp3_long_30fmean.csv"
    d_long_30.to_csv(long_30_path, index=False)

    # ---- quantiles (30f mean) : pixels + cm ----
    q30_px_df = quantile_table_from_column(d_long_30, dist_col="dist_px_30fmean", q_list=Q_LIST, unit_suffix="px")
    q30_px_path = out_dir / "distance_quantiles_pixels_30fmean.csv"
    q30_px_df.to_csv(q30_px_path, index=False)

    q30_cm_df = quantile_table_from_column(d_long_30, dist_col="dist_cm_30fmean", q_list=Q_LIST, unit_suffix="cm")
    q30_cm_path = out_dir / "distance_quantiles_cm_30fmean.csv"
    q30_cm_df.to_csv(q30_cm_path, index=False)

    print("\n=== Saved ===")
    print(wide_px_path)
    print(wide_cm_path)
    print(long_path)
    print(out_dir / "dist_pmf_groups_pixels.png")
    print(out_dir / "dist_pmf_groups_cm.png")
    print(q_px_path)
    print(q_cm_path)
    print(long_30_path)
    print(q30_px_path)
    print(q30_cm_path)


if __name__ == "__main__":
    main()
