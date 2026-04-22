#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


# =========================
# User settings
# =========================
CSV_PATH = r"data_fixed_id\yolo_pose_track_2-B-3_all_fixedid.csv"

FPS = 30.0

# ---- polarity表示区間（絶対フレーム番号）----
POLARITY_FRAME_START = 1
POLARITY_FRAME_END   = 300

# ---- tailbeat表示区間1（絶対フレーム番号）----
TAILBEAT1_FRAME_START = 13
TAILBEAT1_FRAME_END   = 43

# ---- tailbeat表示区間2（絶対フレーム番号）----
TAILBEAT2_FRAME_START = 50
TAILBEAT2_FRAME_END   = 80

# ローパス設定（元コード準拠）
LP_CUTOFF_HZ = 8.0
LP_ORDER = 3

# tailbeat figure settings
TAILBEAT_SHOW_RAW = True
FIGSIZE_POLARITY = (10, 4.5)
FIGSIZE_TAILBEAT = (10, 4.5)

# 表示設定
SHADE_COLOR = "lightgray"
SHADE_ALPHA = 0.28

TAIL_COLOR_0 = "red"
TAIL_COLOR_1 = "blue"

POLARITY_YMAX = 1.02
# =========================


def parse_frame(v):
    s = str(v)
    if s.startswith("frame_"):
        return int(s.split("_")[-1])
    return int(s)


def lowpass_filter(x, fs, cutoff_hz, order=3):
    x = np.asarray(x, dtype=float)

    if len(x) < max(8, order * 3):
        return x.copy()

    nyq = 0.5 * fs
    wn = cutoff_hz / nyq
    wn = min(max(wn, 1e-6), 0.999)

    b, a = butter(order, wn, btype="low")
    return filtfilt(b, a, x)


def compute_tailbeat_for_track(sub_df):
    """
    元コードと同じ考え方：
    body axis = kp3 -> kp0
    tail vector = kp3 -> kp5
    lateral displacement = cross(body_unit, tail_vector)
    """
    sub = sub_df.sort_values("frame_idx").copy()

    dx = sub["kp0_x"].to_numpy() - sub["kp3_x"].to_numpy()
    dy = sub["kp0_y"].to_numpy() - sub["kp3_y"].to_numpy()
    axis_len = np.hypot(dx, dy)
    axis_len[axis_len < 1e-6] = 1e-6

    ex = dx / axis_len
    ey = dy / axis_len

    tx = sub["kp5_x"].to_numpy() - sub["kp3_x"].to_numpy()
    ty = sub["kp5_y"].to_numpy() - sub["kp3_y"].to_numpy()

    lateral = ex * ty - ey * tx

    return pd.DataFrame({
        "frame_idx": sub["frame_idx"].to_numpy(),
        "tailbeat_raw": lateral
    })


def compute_heading_unit_vectors(sub_df):
    """
    heading = kp3 -> kp0
    """
    sub = sub_df.sort_values("frame_idx").copy()

    hx = sub["kp0_x"].to_numpy() - sub["kp3_x"].to_numpy()
    hy = sub["kp0_y"].to_numpy() - sub["kp3_y"].to_numpy()
    hlen = np.hypot(hx, hy)
    hlen[hlen < 1e-6] = 1e-6

    ux = hx / hlen
    uy = hy / hlen

    return pd.DataFrame({
        "frame_idx": sub["frame_idx"].to_numpy(),
        "ux": ux,
        "uy": uy
    })


def compute_polarity_two_fish(head0, head1):
    """
    2個体の polarity:
    P = ||(u0 + u1)/2||
    """
    merged = pd.merge(
        head0.rename(columns={"ux": "ux0", "uy": "uy0"}),
        head1.rename(columns={"ux": "ux1", "uy": "uy1"}),
        on="frame_idx",
        how="inner"
    ).sort_values("frame_idx").reset_index(drop=True)

    mean_x = (merged["ux0"].to_numpy() + merged["ux1"].to_numpy()) / 2.0
    mean_y = (merged["uy0"].to_numpy() + merged["uy1"].to_numpy()) / 2.0
    merged["polarity"] = np.hypot(mean_x, mean_y)
    return merged


def validate_subrange(name, sub_start, sub_end, main_start, main_end):
    if sub_start > sub_end:
        raise ValueError(f"{name}: 開始フレームが終了フレームを超えています。")
    if sub_start < main_start or sub_end > main_end:
        raise ValueError(f"{name}: polarity区間の内側にしてください。")


def make_tailbeat_figure(
    tb_zoom,
    tid0,
    tid1,
    frame_start,
    frame_end,
    polarity_frame_start,
    fig_title_suffix=""
):
    # polarity図と同じ基準で秒を作る
    time_zoom_sec = (tb_zoom["frame_idx"].to_numpy() - polarity_frame_start) / FPS

    fig, ax = plt.subplots(figsize=FIGSIZE_TAILBEAT)

    if TAILBEAT_SHOW_RAW:
        ax.plot(
            time_zoom_sec,
            tb_zoom[f"tailbeat_raw_{tid0}"].to_numpy(),
            "--",
            alpha=0.35,
            color=TAIL_COLOR_0
        )
        ax.plot(
            time_zoom_sec,
            tb_zoom[f"tailbeat_raw_{tid1}"].to_numpy(),
            "--",
            alpha=0.35,
            color=TAIL_COLOR_1
        )

    ax.plot(
        time_zoom_sec,
        tb_zoom[f"tailbeat_lp_{tid0}"].to_numpy(),
        lw=2,
        color=TAIL_COLOR_0
    )
    ax.plot(
        time_zoom_sec,
        tb_zoom[f"tailbeat_lp_{tid1}"].to_numpy(),
        lw=2,
        color=TAIL_COLOR_1
    )

    ax.set_xlabel("Time from polarity range start (s)")
    ax.set_ylabel("Tailbeat")
    ax.set_title(
        f"Tailbeat overlay {fig_title_suffix} (track {tid0} & {tid1})\n"
        f"frames {frame_start} - {frame_end}"
    )
    ax.grid(True)

    return fig, ax


def main():
    if POLARITY_FRAME_START > POLARITY_FRAME_END:
        raise ValueError("POLARITY_FRAME_START は POLARITY_FRAME_END 以下にしてください。")

    validate_subrange(
        "TAILBEAT1区間",
        TAILBEAT1_FRAME_START, TAILBEAT1_FRAME_END,
        POLARITY_FRAME_START, POLARITY_FRAME_END
    )
    validate_subrange(
        "TAILBEAT2区間",
        TAILBEAT2_FRAME_START, TAILBEAT2_FRAME_END,
        POLARITY_FRAME_START, POLARITY_FRAME_END
    )

    df = pd.read_csv(CSV_PATH)
    df["frame_idx"] = df["frame"].map(parse_frame)

    required_cols = [
        "frame_idx", "track_id",
        "kp0_x", "kp0_y",
        "kp3_x", "kp3_y",
        "kp5_x", "kp5_y",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV に必要な列がありません: {missing}")

    track_ids = sorted(df["track_id"].unique())
    if len(track_ids) < 2:
        raise ValueError("track_id が2種類以上必要です。")
    tid0, tid1 = track_ids[:2]

    df0 = df[df["track_id"] == tid0].copy().sort_values("frame_idx")
    df1 = df[df["track_id"] == tid1].copy().sort_values("frame_idx")

    # ---- polarity ----
    head0 = compute_heading_unit_vectors(df0)
    head1 = compute_heading_unit_vectors(df1)
    pol = compute_polarity_two_fish(head0, head1)

    pol = pol[
        (pol["frame_idx"] >= POLARITY_FRAME_START) &
        (pol["frame_idx"] <= POLARITY_FRAME_END)
    ].copy()

    if pol.empty:
        raise ValueError("指定した polarity 区間に共通フレームがありません。")

    pol_time_sec = (pol["frame_idx"].to_numpy() - POLARITY_FRAME_START) / FPS
    pol_values = pol["polarity"].to_numpy()

    pol_ymin = np.nanmin(pol_values) - 0.1
    pol_ymax = POLARITY_YMAX

    # ---- tailbeat ----
    tb0 = compute_tailbeat_for_track(df0).rename(columns={"tailbeat_raw": f"tailbeat_raw_{tid0}"})
    tb1 = compute_tailbeat_for_track(df1).rename(columns={"tailbeat_raw": f"tailbeat_raw_{tid1}"})

    tb = pd.merge(tb0, tb1, on="frame_idx", how="inner").sort_values("frame_idx").reset_index(drop=True)

    tb[f"tailbeat_lp_{tid0}"] = lowpass_filter(
        tb[f"tailbeat_raw_{tid0}"].to_numpy(), FPS, LP_CUTOFF_HZ, LP_ORDER
    )
    tb[f"tailbeat_lp_{tid1}"] = lowpass_filter(
        tb[f"tailbeat_raw_{tid1}"].to_numpy(), FPS, LP_CUTOFF_HZ, LP_ORDER
    )

    tb_zoom1 = tb[
        (tb["frame_idx"] >= TAILBEAT1_FRAME_START) &
        (tb["frame_idx"] <= TAILBEAT1_FRAME_END)
    ].copy()

    tb_zoom2 = tb[
        (tb["frame_idx"] >= TAILBEAT2_FRAME_START) &
        (tb["frame_idx"] <= TAILBEAT2_FRAME_END)
    ].copy()

    if tb_zoom1.empty:
        raise ValueError("TAILBEAT1区間に共通フレームがありません。")
    if tb_zoom2.empty:
        raise ValueError("TAILBEAT2区間に共通フレームがありません。")

    # =========================
    # Figure 1: polarity
    # =========================
    fig1, ax1 = plt.subplots(figsize=FIGSIZE_POLARITY)
    ax1.plot(pol_time_sec, pol_values, lw=2, color="black", label="polarity")

    zoom1_start_sec_on_pol = (TAILBEAT1_FRAME_START - POLARITY_FRAME_START) / FPS
    zoom1_end_sec_on_pol   = (TAILBEAT1_FRAME_END   - POLARITY_FRAME_START) / FPS
    ax1.axvspan(
        zoom1_start_sec_on_pol,
        zoom1_end_sec_on_pol,
        color=SHADE_COLOR,
        alpha=SHADE_ALPHA,
        label="tailbeat window 1"
    )

    zoom2_start_sec_on_pol = (TAILBEAT2_FRAME_START - POLARITY_FRAME_START) / FPS
    zoom2_end_sec_on_pol   = (TAILBEAT2_FRAME_END   - POLARITY_FRAME_START) / FPS
    ax1.axvspan(
        zoom2_start_sec_on_pol,
        zoom2_end_sec_on_pol,
        color=SHADE_COLOR,
        alpha=SHADE_ALPHA,
        label="tailbeat window 2"
    )

    ax1.set_xlabel("Time from selected range start (s)")
    ax1.set_ylabel("Polarity")
    ax1.set_title(
        f"Polarity of two fish (track {tid0} & {tid1})\n"
        f"frames {POLARITY_FRAME_START} - {POLARITY_FRAME_END}"
    )
    ax1.set_ylim(pol_ymin, pol_ymax)
    ax1.grid(True)
    ax1.legend()

    # =========================
    # Figure 2: tailbeat window 1
    # =========================
    make_tailbeat_figure(
        tb_zoom1, tid0, tid1,
        TAILBEAT1_FRAME_START, TAILBEAT1_FRAME_END,
        POLARITY_FRAME_START,
        fig_title_suffix="[window 1]"
    )

    # =========================
    # Figure 3: tailbeat window 2
    # =========================
    make_tailbeat_figure(
        tb_zoom2, tid0, tid1,
        TAILBEAT2_FRAME_START, TAILBEAT2_FRAME_END,
        POLARITY_FRAME_START,
        fig_title_suffix="[window 2]"
    )

    plt.show()


if __name__ == "__main__":
    main()