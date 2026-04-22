#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch polarity (P) from YOLO pose CSVs and plot group-wise PMF (probability) overlay.

Changes from your original:
  - Y-axis is probability (fraction of windows within each group), NOT density.
  - 100 bins on x-axis in [0, 1].
  - Line plot (not filled histogram):
      B = blue, R = red, W = gray
  - Figure width/height and font size are configurable.

Input:
  - INPUT_DIR contains *_all_fixedid.csv
  - CSV must include: frame, track_id, kp3_x, kp3_y
  - Group is inferred from filename containing "-B-" / "-R-" / "-W-"

Output:
  - polarity_windows_long.csv  (window-level P)
  - polarity_pmf_overlay.png/.pdf  (group-wise probability per bin)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= ユーザー設定 =========
INPUT_DIR = r"data_fixed_id"          # *_all_fixedid.csv が入っているフォルダ
OUTPUT_DIR = r"polarity_hist"         # 出力フォルダ

WINDOW_SIZE_FRAMES = 30               # 30フレームごとに1ステップ（0->30, 30->60,...）
MIN_SPEED_EPS = 1e-6                  # ほぼ停止している個体を除外する閾値

# --- plot settings (NEW) ---
FIG_W = 8.0                           # inches
FIG_H = 4.5                           # inches
DPI = 300
FONT_SIZE = 14
N_BINS = 50                          # x-axis bins in [0,1]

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
    # filename stem like "...-B-..." "...-R-..." "...-W-..."
    m = re.search(r"-([BRW])-", fname)
    return m.group(1) if m else "Unknown"


def compute_polarity_for_csv(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)

    required = ["frame", "track_id", "kp3_x", "kp3_y"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} に必要な列がありません: {missing}")

    # numeric coercion（安全側）
    df["frame_idx"] = pd.to_numeric(df["frame"].map(parse_frame), errors="coerce")
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce")
    df["kp3_x"] = pd.to_numeric(df["kp3_x"], errors="coerce")
    df["kp3_y"] = pd.to_numeric(df["kp3_y"], errors="coerce")
    df = df.dropna(subset=["frame_idx", "track_id", "kp3_x", "kp3_y"])

    df["frame_idx"] = df["frame_idx"].astype(int)
    df["track_id"] = df["track_id"].astype(int)

    # frame x track_id の kp3 座標へ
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

    # 0->30, 30->60,... のように「非重複」で切る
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


def plot_group_pmf_lines(dfP: pd.DataFrame, out_path_png: Path, out_path_pdf: Path) -> None:
    """
    X: Polarity P in [0,1] divided into N_BINS bins
    Y: Probability (fraction of windows within each group in that bin)
    Line plot overlay by group.
    """
    # global bin edges fixed in [0,1]
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": max(8, FONT_SIZE - 2),
        "ytick.labelsize": max(8, FONT_SIZE - 2),
        "legend.fontsize": max(8, FONT_SIZE - 2),
    })

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    groups = [g for g in ["B", "R", "W"] if g in dfP["group"].unique()]
    for g in groups:
        vals = pd.to_numeric(dfP.loc[dfP["group"] == g, "P"], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        counts, _ = np.histogram(vals, bins=edges)
        prob = counts / counts.sum()  # ← probability within group

        ax.plot(
            centers,
            prob,
            linewidth=2.5,
            color=COLOR_MAP.get(g, "black"),
            label=LABEL_MAP.get(g, g),
        )

    ax.set_xlabel("Polarity $P$")
    ax.set_ylabel("Probability (fraction of windows)")
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.set_title("Polarity distribution by light condition (PMF, 100 bins)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path_png, dpi=DPI)
    fig.savefig(out_path_pdf)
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

    # Unknown group を除外したい場合は次行を有効化
    # dfP = dfP[dfP["group"].isin(["B", "R", "W"])].copy()

    out_csv = out_dir / "polarity_windows_long.csv"
    dfP.to_csv(out_csv, index=False)
    print(f"[INFO] saved: {out_csv}")

    # plot
    plot_group_pmf_lines(
        dfP,
        out_path_png=out_dir / "polarity_pmf_overlay.png",
        out_path_pdf=out_dir / "polarity_pmf_overlay.pdf",
    )
    print(f"[INFO] saved figures to: {out_dir}")


if __name__ == "__main__":
    main()
