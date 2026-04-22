#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch polarity (P) from YOLO pose CSVs and plot group-wise PMF overlay.

This version:
  - Broken x-axis (left: [0, X_BREAK], right: [X_BREAK, 1])
  - NON-uniform bin widths:
      * Left side uses fewer (coarser) bins to suppress noise
      * Right side uses many (finer) bins to resolve peak near P=1
  - Y-axis is PMF (probability mass per bin): fraction of windows in each bin (within group)

Input:
  - INPUT_DIR contains *_all_fixedid.csv
  - CSV must include: frame, track_id, kp3_x, kp3_y
  - Group is inferred from filename containing "-B-" / "-R-" / "-W-"

Output:
  - polarity_windows_long.csv
  - polarity_pmf_overlay.png/.pdf
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ========= ユーザー設定 =========
INPUT_DIR = r"data_fixed_id"          # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"polarity_hist2"         # 出力フォルダ

WINDOW_SIZE_FRAMES = 30               # 30フレームごとに1ステップ（0->30, 30->60,...）
MIN_SPEED_EPS = 1e-6                  # ほぼ停止している個体を除外する閾値

# --- plot settings ---
FIG_W = 10.0                          # inches
FIG_H = 4.8                           # inches
DPI = 300
FONT_SIZE = 14

# --- broken x-axis settings ---
USE_BROKEN_X = True
X_BREAK = 0.95                        # x軸分割点

# --- NON-uniform bins (NEW) ---
# 左側(0..X_BREAK)は粗く：ビン数少なく = ビン幅大きく
N_BINS_LEFT = 50                      # 例: 0..0.8 を 20ビン (幅0.04)
# 右側(X_BREAK..1)は細かく：ビン数多く = ピークを潰さない
N_BINS_RIGHT = 50                    # 例: 0.8..1 を 100ビン (幅0.002)

# 表示上、右側を大きく
WIDTH_RATIOS = (1.0, 1.0)             # 左:右 の横幅比
BREAK_MARK_SIZE = 0.012               # 斜線マークの大きさ

# Colors
COLOR_MAP = {"B": "blue", "R": "red", "W": "gray"}
LABEL_MAP = {"B": "Blue", "R": "Red", "W": "White"}
# =================================


def parse_frame(v) -> int:
    s = str(v)
    if s.startswith("frame_"):
        return int(s.split("_")[-1])
    return int(float(s))  # float混入対策


def infer_group_from_name(fname: str) -> str:
    m = re.search(r"-([BRW])-", fname)
    return m.group(1) if m else "Unknown"


def compute_polarity_for_csv(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)

    required = ["frame", "track_id", "kp3_x", "kp3_y"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} に必要な列がありません: {missing}")

    # numeric coercion
    df["frame_idx"] = pd.to_numeric(df["frame"].map(parse_frame), errors="coerce")
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce")
    df["kp3_x"] = pd.to_numeric(df["kp3_x"], errors="coerce")
    df["kp3_y"] = pd.to_numeric(df["kp3_y"], errors="coerce")
    df = df.dropna(subset=["frame_idx", "track_id", "kp3_x", "kp3_y"])

    df["frame_idx"] = df["frame_idx"].astype(int)
    df["track_id"] = df["track_id"].astype(int)

    # frame x track_id の kp3 座標
    df_piv = df.pivot_table(
        index="frame_idx",
        columns="track_id",
        values=["kp3_x", "kp3_y"],
        aggfunc="mean",
    ).sort_index()

    frames = df_piv.index.to_numpy()
    if len(frames) < WINDOW_SIZE_FRAMES + 1:
        return []

    track_ids = df_piv.columns.levels[1].tolist()

    rows: list[dict] = []
    dataset = csv_path.stem
    group = infer_group_from_name(dataset)

    # 非重複ウィンドウ
    n_steps = (len(frames) - WINDOW_SIZE_FRAMES) // WINDOW_SIZE_FRAMES
    for k in range(n_steps):
        idx0 = k * WINDOW_SIZE_FRAMES
        idx1 = idx0 + WINDOW_SIZE_FRAMES
        f0 = int(frames[idx0])
        f1 = int(frames[idx1])

        vhat_list = []
        for tid in track_ids:
            x0 = df_piv.loc[f0, ("kp3_x", tid)]
            y0 = df_piv.loc[f0, ("kp3_y", tid)]
            x1 = df_piv.loc[f1, ("kp3_x", tid)]
            y1 = df_piv.loc[f1, ("kp3_y", tid)]

            if np.any(np.isnan([x0, y0, x1, y1])):
                continue

            vx = float(x1 - x0)
            vy = float(y1 - y0)
            speed = float(np.hypot(vx, vy))
            if speed < MIN_SPEED_EPS:
                continue

            vhat_list.append([vx / speed, vy / speed])

        if len(vhat_list) == 0:
            continue

        vhat_arr = np.asarray(vhat_list, dtype=float)
        mean_vec = vhat_arr.mean(axis=0)
        P = float(np.linalg.norm(mean_vec))  # 0..1

        rows.append(
            {
                "dataset": dataset,
                "group": group,
                "window_id": k,
                "frame_start": f0,
                "frame_end": f1,
                "n_tracks": len(vhat_list),
                "P": P,
            }
        )

    return rows


def _pmf_piecewise(vals: np.ndarray):
    """
    Piecewise PMF with NON-uniform bins.
    Returns:
      centers_left, prob_left, centers_right, prob_right
    """
    # 左側: [0, X_BREAK]
    edges_left = np.linspace(0.0, X_BREAK, N_BINS_LEFT + 1)
    centers_left = 0.5 * (edges_left[:-1] + edges_left[1:])
    counts_left, _ = np.histogram(vals, bins=edges_left)

    # 右側: [X_BREAK, 1]
    edges_right = np.linspace(X_BREAK, 1.0, N_BINS_RIGHT + 1)
    centers_right = 0.5 * (edges_right[:-1] + edges_right[1:])
    counts_right, _ = np.histogram(vals, bins=edges_right)

    total = counts_left.sum() + counts_right.sum()
    if total <= 0:
        return centers_left, None, centers_right, None

    prob_left = counts_left / total
    prob_right = counts_right / total
    return centers_left, prob_left, centers_right, prob_right


def plot_group_pmf_lines(dfP: pd.DataFrame, out_path_png: Path, out_path_pdf: Path) -> None:
    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": max(8, FONT_SIZE - 2),
        "ytick.labelsize": max(8, FONT_SIZE - 2),
        "legend.fontsize": max(8, FONT_SIZE - 2),
    })

    groups = [g for g in ["B", "R", "W"] if g in dfP["group"].unique()]
    if not groups:
        raise RuntimeError("group列にB/R/Wが見つかりませんでした。")

    if not USE_BROKEN_X:
        # 参考: 非broken版（ここでは右側の細かいedgesを全域に使う等に変えるのも可）
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        for g in groups:
            vals = pd.to_numeric(dfP.loc[dfP["group"] == g, "P"], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            # 全域一様ビン（任意）
            edges = np.linspace(0.0, 1.0, (N_BINS_LEFT + N_BINS_RIGHT) + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            counts, _ = np.histogram(vals, bins=edges)
            prob = counts / counts.sum()

            ax.plot(centers, prob, linewidth=2.5, color=COLOR_MAP.get(g, "black"),
                    label=LABEL_MAP.get(g, g))

        ax.set_xlabel("Polarity $P$")
        ax.set_ylabel("Probability (fraction of windows)")
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.set_title("Polarity distribution by light condition (PMF)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path_png, dpi=DPI)
        fig.savefig(out_path_pdf)
        plt.close(fig)
        return

    # --- Broken x-axis with NON-uniform bins ---
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gs = GridSpec(1, 2, width_ratios=WIDTH_RATIOS, wspace=0.05)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1], sharey=axL)

    for g in groups:
        vals = pd.to_numeric(dfP.loc[dfP["group"] == g, "P"], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        cL, pL, cR, pR = _pmf_piecewise(vals)
        if pL is None or pR is None:
            continue

        color = COLOR_MAP.get(g, "black")
        label = LABEL_MAP.get(g, g)
        axL.plot(cL, pL, linewidth=2.5, color=color, label=label)
        axR.plot(cR, pR, linewidth=2.5, color=color, label=label)

    # limits
    axL.set_xlim(0.0, X_BREAK)
    axR.set_xlim(X_BREAK, 1.0)

    # labels/grid
    axL.set_ylabel("Probability (fraction of windows)")
    axR.set_xlabel("Polarity $P$")
    axL.grid(True, alpha=0.3)
    axR.grid(True, alpha=0.3)

    # hide spines between axes
    axL.spines["right"].set_visible(False)
    axR.spines["left"].set_visible(False)
    axR.tick_params(labelleft=False)
    axL.tick_params(right=False)
    axR.tick_params(left=False)

    # diagonal break marks
    d = BREAK_MARK_SIZE
    kwargs = dict(transform=axL.transAxes, color="k", clip_on=False, linewidth=1.2)
    axL.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    axL.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

    kwargs = dict(transform=axR.transAxes, color="k", clip_on=False, linewidth=1.2)
    axR.plot((-d, +d), (-d, +d), **kwargs)
    axR.plot((-d, +d), (1 - d, 1 + d), **kwargs)

    # title + legend
    fig.suptitle(
        f"Polarity distribution by light condition (PMF; "
        f"left {N_BINS_LEFT} bins in [0,{X_BREAK}], right {N_BINS_RIGHT} bins in [{X_BREAK},1])",
        y=1.03
    )
    axR.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_path_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    in_dir = Path(INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted(in_dir.glob("*_all_fixedid.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"{in_dir} に *_all_fixedid.csv が見つかりません。")

    all_rows: list[dict] = []
    for path in csv_paths:
        print(f"[INFO] processing: {path.name}")
        rows = compute_polarity_for_csv(path)
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("有効な window が 1 つも計算できませんでした。")

    dfP = pd.DataFrame(all_rows)

    out_csv = out_dir / "polarity_windows_long.csv"
    dfP.to_csv(out_csv, index=False)
    print(f"[INFO] saved: {out_csv}")

    plot_group_pmf_lines(
        dfP,
        out_path_png=out_dir / "polarity_pmf_overlay.png",
        out_path_pdf=out_dir / "polarity_pmf_overlay.pdf",
    )
    print(f"[INFO] saved figures to: {out_dir}")


if __name__ == "__main__":
    main()
