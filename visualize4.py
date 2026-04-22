#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
論文用ビジュアライズ（ウィンドウ単位・画像2段 + プロット）

改善点（今回の要望）:
- track0画像段とtrack1画像段の隙間を最小化
- track1画像段とプロット段の隙間を最小化
- プロット高さを「画像2段分」と同じに（= 画像段1:1:プロット2 の比）
- x軸は画像列中心(0,1,2,...)に合わせ、frameラベルも画像と揃える
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from PIL import Image
import cv2

# ========= ユーザー設定 =========
CSV_PATH   = r"data_fixed_id\yolo_pose_track_2-B-4_all_fixedid.csv"
FRAMES_DIR = r"E:\Ohashi\image_data\2-B-4"

WINDOW_SIZE = 30
FPS = 30.0

BP_LO_HZ = 0.3
BP_HI_HZ = 6.0

SNAP_STEP = 3

PATCH_W = 240
PATCH_H = 200

SCALE = 2.0

# kp0固定（右端寄り、1.0は欠けやすいので0.9台推奨）
KP0_ANCHOR_X_FRAC = 0.92
KP0_ANCHOR_Y_FRAC = 0.50

# 図サイズ（横は列数に比例）
FIG_W_PER_COL = 2.0
FIG_H = 7.2  # 全体高さ（レイアウト比でプロット高さは自動的に決まる）
# ================================


def parse_frame(v):
    s = str(v)
    if s.startswith("frame_"):
        return int(s.split("_")[-1])
    return int(s)


def bandpass_filter(x, fs, lo, hi, order=3):
    nyq = 0.5 * fs
    low = lo / nyq
    high = hi / nyq
    if low <= 0:
        low = 1e-6
    if high >= 1:
        high = 0.999
    if not (0 < low < high < 1):
        raise ValueError(f"Bandpass invalid: low={low}, high={high}. Check FPS/lo/hi.")
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, x)


class TailbeatPaperViewer:
    def __init__(self, csv_path, frames_dir,
                 window_size=30, fps=30.0,
                 bp_lo=0.3, bp_hi=6.0,
                 snap_step=3,
                 patch_w=240, patch_h=200,
                 scale=2.0):

        self.csv_path = csv_path
        self.frames_dir = frames_dir
        self.window_size = int(window_size)
        self.fps = float(fps)
        self.bp_lo = float(bp_lo)
        self.bp_hi = float(bp_hi)
        self.snap_step = int(snap_step)
        self.patch_w = int(patch_w)
        self.patch_h = int(patch_h)
        self.scale = float(scale)

        self._load_data()
        self._compute_tailbeat()

        self.current_window = 0

        self._init_figure()
        self._update_all()

        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)

    # ---------- データ処理 ----------

    def _load_data(self):
        df = pd.read_csv(self.csv_path)
        df["frame_idx"] = df["frame"].map(parse_frame)

        cols = [
            "frame_idx", "track_id",
            "kp0_x", "kp0_y",
            "kp1_x", "kp1_y",
            "kp2_x", "kp2_y",
            "kp3_x", "kp3_y",
            "kp4_x", "kp4_y",
            "kp5_x", "kp5_y",
        ]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"CSV に必要な列がありません: {missing}")

        self.df = df[cols].copy()

        tids = sorted(self.df["track_id"].unique())
        if len(tids) < 2:
            raise ValueError("track_id が 2種類以上必要です。")
        self.track_ids = tids[:2]

    def _compute_tailbeat_for_track(self, track_id):
        sub = self.df[self.df["track_id"] == track_id].copy()
        sub = sub.sort_values("frame_idx")

        dx = sub["kp0_x"].values - sub["kp3_x"].values
        dy = sub["kp0_y"].values - sub["kp3_y"].values
        axis_len = np.hypot(dx, dy)
        axis_len[axis_len < 1e-6] = 1e-6

        ex = dx / axis_len
        ey = dy / axis_len

        tx = sub["kp5_x"].values - sub["kp3_x"].values
        ty = sub["kp5_y"].values - sub["kp3_y"].values

        lateral = ex * ty - ey * tx
        return pd.DataFrame({
            "frame_idx": sub["frame_idx"].values,
            f"tailbeat_raw_{track_id}": lateral
        })

    def _compute_tailbeat(self):
        tb0 = self._compute_tailbeat_for_track(self.track_ids[0])
        tb1 = self._compute_tailbeat_for_track(self.track_ids[1])

        tb = pd.merge(tb0, tb1, on="frame_idx", how="inner").sort_values("frame_idx").reset_index(drop=True)

        self.frames = tb["frame_idx"].values.astype(int)
        self.n_frames = len(self.frames)
        self.n_windows = int(np.ceil(self.n_frames / self.window_size))

        self.tail0_raw = tb[f"tailbeat_raw_{self.track_ids[0]}"].values
        self.tail1_raw = tb[f"tailbeat_raw_{self.track_ids[1]}"].values

        self.tail0 = bandpass_filter(self.tail0_raw, self.fps, self.bp_lo, self.bp_hi)
        self.tail1 = bandpass_filter(self.tail1_raw, self.fps, self.bp_lo, self.bp_hi)

    def _window_slice(self, w):
        start = w * self.window_size
        end = min(start + self.window_size, self.n_frames)
        return slice(start, end)

    def _get_tailbeat_vals(self, frame_idx, track_id):
        idx_arr = np.where(self.frames == frame_idx)[0]
        if len(idx_arr) == 0:
            return None, None
        idx = int(idx_arr[0])
        if track_id == self.track_ids[0]:
            return float(self.tail0_raw[idx]), float(self.tail0[idx])
        else:
            return float(self.tail1_raw[idx]), float(self.tail1[idx])

    # ---------- 画像 ----------

    def _load_frame_image(self, frame_idx):
        fname = f"frame_{frame_idx:06d}.bmp"
        path = os.path.join(self.frames_dir, fname)
        if not os.path.exists(path):
            return np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)
        img = Image.open(path).convert("RGB")
        return np.array(img)

    def _get_patch_and_segments(self, img, frame_idx, track_id):
        sub = self.df[(self.df["frame_idx"] == frame_idx) & (self.df["track_id"] == track_id)]
        if sub.empty:
            patch = np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)
            empty = ([], [])
            segs = {k: empty for k in ["axis","k0k1","k0k2","k0k3","k3k4","k4k5_orig","k5orig_k5bp","k4k5_bp"]}
            return patch, segs

        r = sub.iloc[0]
        p0 = np.array([r["kp0_x"], r["kp0_y"]], dtype=np.float32)
        p1 = np.array([r["kp1_x"], r["kp1_y"]], dtype=np.float32)
        p2 = np.array([r["kp2_x"], r["kp2_y"]], dtype=np.float32)
        p3 = np.array([r["kp3_x"], r["kp3_y"]], dtype=np.float32)
        p4 = np.array([r["kp4_x"], r["kp4_y"]], dtype=np.float32)
        p5 = np.array([r["kp5_x"], r["kp5_y"]], dtype=np.float32)

        # 右向き固定（kp3->kp0 が +x）
        b = p0 - p3
        L = float(np.hypot(b[0], b[1]))
        if L < 1e-6:
            R = np.eye(2, dtype=np.float32)
        else:
            cos = b[0] / L
            sin = b[1] / L
            R = np.array([[cos,  sin],
                          [-sin, cos]], dtype=np.float32)

        A = (self.scale * R).astype(np.float32)

        anchor = np.array(
            [self.patch_w * KP0_ANCHOR_X_FRAC, self.patch_h * KP0_ANCHOR_Y_FRAC],
            dtype=np.float32
        )
        t = anchor - (A @ p0)

        M = np.array([[A[0, 0], A[0, 1], t[0]],
                      [A[1, 0], A[1, 1], t[1]]], dtype=np.float32)

        patch = cv2.warpAffine(
            img, M, (self.patch_w, self.patch_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        def tf(pt):
            out = (A @ pt) + t
            return float(out[0]), float(out[1])

        k0x, k0y = tf(p0)
        k1x, k1y = tf(p1)
        k2x, k2y = tf(p2)
        k3x, k3y = tf(p3)
        k4x, k4y = tf(p4)
        k5x, k5y = tf(p5)

        axis = ([k3x, k0x], [k3y, k0y])
        k0k1 = ([k0x, k1x], [k0y, k1y])
        k0k2 = ([k0x, k2x], [k0y, k2y])
        k0k3 = ([k0x, k3x], [k0y, k3y])
        k3k4 = ([k3x, k4x], [k3y, k4y])
        k4k5_orig = ([k4x, k5x], [k4y, k5y])

        raw_val, bp_val = self._get_tailbeat_vals(frame_idx, track_id)
        k5orig_k5bp = ([], [])
        k4k5_bp = ([], [])

        if raw_val is not None and np.isfinite(raw_val) and np.isfinite(bp_val):
            axis_y = 0.5 * (k0y + k3y)
            lat_orig_pix = k5y - axis_y

            if abs(raw_val) < 1e-6:
                sign = np.sign(lat_orig_pix) if abs(lat_orig_pix) > 1e-3 else 1.0
                scale_pix = sign
            else:
                scale_pix = lat_orig_pix / raw_val

            y_bp = axis_y + scale_pix * bp_val

            L45 = float(np.hypot(k5x - k4x, k5y - k4y))
            dy = y_bp - k4y

            if L45 < 1e-6:
                k5bp_x, k5bp_y = k5x, k5y
            else:
                max_dy = L45 * 0.999
                if abs(dy) > max_dy:
                    dy = np.sign(dy) * max_dy

                sq = L45**2 - dy**2
                dx = float(np.sqrt(max(sq, 0.0)))

                x_bp = (k4x + dx) if (k5x >= k4x) else (k4x - dx)
                k5bp_x, k5bp_y = x_bp, k4y + dy

            k5orig_k5bp = ([k5x, k5bp_x], [k5y, k5bp_y])
            k4k5_bp = ([k4x, k5bp_x], [k4y, k5bp_y])

        segs = {
            "axis": axis,
            "k0k1": k0k1,
            "k0k2": k0k2,
            "k0k3": k0k3,
            "k3k4": k3k4,
            "k4k5_orig": k4k5_orig,
            "k5orig_k5bp": k5orig_k5bp,
            "k4k5_bp": k4k5_bp,
        }
        return patch, segs

    # ---------- x軸揃え ----------

    def _get_snapshot_frames_in_window(self):
        sl = self._window_slice(self.current_window)
        x = self.frames[sl]
        if len(x) == 0:
            return []
        return list(x[::self.snap_step])

    def _map_frames_to_colpos(self, frames_in_window, snap_frames):
        ncols = len(snap_frames)
        if ncols <= 1 or len(frames_in_window) <= 1:
            return np.zeros_like(frames_in_window, dtype=np.float32)
        f0 = float(frames_in_window[0])
        f1 = float(frames_in_window[-1])
        denom = (f1 - f0) if (f1 - f0) != 0 else 1.0
        return (frames_in_window.astype(np.float32) - f0) / denom * float(ncols - 1)

    # ---------- Figure ----------

    def _init_figure(self):
        self.kmax = int(np.ceil(self.window_size / self.snap_step))
        fig_w = max(10.0, FIG_W_PER_COL * self.kmax)

        self.fig = plt.figure(figsize=(fig_w, FIG_H))

        # 3段構成：track0画像 / track1画像 / プロット
        outer = self.fig.add_gridspec(
            3, 1,
            height_ratios=[1.0, 1.0, 2.0],  # ← プロット高さ=画像2段分
            hspace=0.01                     # ← 段間の隙間を極小
        )

        # 画像段（各段1xkmax）
        top0 = outer[0, 0].subgridspec(1, self.kmax, wspace=0.02)
        top1 = outer[1, 0].subgridspec(1, self.kmax, wspace=0.02)

        self.ax_grid = [[None for _ in range(self.kmax)] for _ in range(2)]
        for cc in range(self.kmax):
            ax0 = self.fig.add_subplot(top0[0, cc])
            ax1 = self.fig.add_subplot(top1[0, cc])
            for ax in (ax0, ax1):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlim(0, self.patch_w)
                ax.set_ylim(self.patch_h, 0)
                ax.set_aspect("auto")  # ← 余白が出にくくなる
            self.ax_grid[0][cc] = ax0
            self.ax_grid[1][cc] = ax1

        # プロット段
        self.ax_ts = self.fig.add_subplot(outer[2, 0])
        self.ax_ts.grid(True)
        self.ax_ts.set_ylabel("tailbeat")

        # ライン（色取得用）
        self.line0, = self.ax_ts.plot([], [], label=f"track {self.track_ids[0]}")
        self.line1, = self.ax_ts.plot([], [], label=f"track {self.track_ids[1]}")
        c0 = self.line0.get_color()
        c1 = self.line1.get_color()
        self.track_colors = {self.track_ids[0]: c0, self.track_ids[1]: c1}

        self.line0_raw, = self.ax_ts.plot([], [], linestyle="--", alpha=0.35, color=c0, label="_nolegend_")
        self.line1_raw, = self.ax_ts.plot([], [], linestyle="--", alpha=0.35, color=c1, label="_nolegend_")

        self.text_info = self.ax_ts.text(
            0.01, 0.98, "", transform=self.ax_ts.transAxes,
            va="top", ha="left"
        )
        self.ax_ts.legend(loc="upper right")

        # 画像artist
        self.im = [[None for _ in range(self.kmax)] for _ in range(2)]
        self.seg_lines = [[None for _ in range(self.kmax)] for _ in range(2)]
        self.frame_text = [[None for _ in range(self.kmax)] for _ in range(2)]

        for row in range(2):
            tid = self.track_ids[row]
            color = self.track_colors[tid]
            for col in range(self.kmax):
                ax = self.ax_grid[row][col]
                dummy = np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)

                self.im[row][col] = ax.imshow(
                    dummy, origin="upper",
                    extent=(0, self.patch_w, self.patch_h, 0),
                    interpolation="none"
                )

                d = {}
                d["axis"], = ax.plot([], [], color=color, lw=2.2)
                d["k0k1"], = ax.plot([], [], color=color, lw=2.0)
                d["k0k2"], = ax.plot([], [], color=color, lw=2.0)
                d["k0k3"], = ax.plot([], [], color=color, lw=2.0)
                d["k3k4"], = ax.plot([], [], color=color, lw=2.0)
                d["k4k5_orig"], = ax.plot([], [], color=color, lw=2.0, linestyle="--")
                d["k5orig_k5bp"], = ax.plot([], [], color=color, lw=2.0, linestyle="--")
                d["k4k5_bp"], = ax.plot([], [], color=color, lw=2.0)
                self.seg_lines[row][col] = d

                # f= 表示（row0だけ）
                self.frame_text[row][col] = ax.text(
                    0.02, 0.96, "",
                    transform=ax.transAxes,
                    ha="left", va="top",
                    fontsize=10,
                    color="white",
                    bbox=dict(facecolor="black", alpha=0.35, pad=1, edgecolor="none")
                )

        # 余白をさらに詰める（ここが効く）
        self.fig.subplots_adjust(left=0.02, right=0.995, top=0.99, bottom=0.07, hspace=0.00)

    # ---------- 更新 ----------

    def _update_timeseries(self):
        sl = self._window_slice(self.current_window)
        frames_win = self.frames[sl]
        y0 = self.tail0[sl]
        y1 = self.tail1[sl]
        y0_raw = self.tail0_raw[sl]
        y1_raw = self.tail1_raw[sl]

        snap_frames = self._get_snapshot_frames_in_window()
        ncols = len(snap_frames)
        if ncols == 0:
            return

        x_pos = self._map_frames_to_colpos(frames_win, snap_frames)

        self.line0.set_data(x_pos, y0)
        self.line1.set_data(x_pos, y1)
        self.line0_raw.set_data(x_pos, y0_raw)
        self.line1_raw.set_data(x_pos, y1_raw)

        self.ax_ts.set_xlim(-0.5, ncols - 0.5)
        self.ax_ts.set_xticks(np.arange(ncols))
        self.ax_ts.set_xticklabels([str(int(f)) for f in snap_frames])
        self.ax_ts.tick_params(axis="x", labelsize=10, pad=2)

        ymin = min(np.nanmin(y0), np.nanmin(y1), np.nanmin(y0_raw), np.nanmin(y1_raw))
        ymax = max(np.nanmax(y0), np.nanmax(y1), np.nanmax(y0_raw), np.nanmax(y1_raw))
        margin = 0.12 * (ymax - ymin + 1e-6)
        self.ax_ts.set_ylim(ymin - margin, ymax + margin)

        if len(y0) >= 2 and np.any(np.isfinite(y0)) and np.any(np.isfinite(y1)):
            r = np.corrcoef(y0, y1)[0, 1]
        else:
            r = np.nan
        w_disp = self.current_window + 1
        self.text_info.set_text(f"window {w_disp}/{self.n_windows}   r = {r:.3f}")

        # 列境界の縦線
        for ln in getattr(self, "_col_vlines", []):
            try:
                ln.remove()
            except Exception:
                pass
        self._col_vlines = []
        for k in range(ncols):
            self._col_vlines.append(self.ax_ts.axvline(k, linestyle=":", alpha=0.18))

    def _update_grid(self):
        snap_frames = self._get_snapshot_frames_in_window()

        for col in range(self.kmax):
            active = (col < len(snap_frames))
            for row in range(2):
                if not active:
                    self.im[row][col].set_data(np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8))
                    for ln in self.seg_lines[row][col].values():
                        ln.set_data([], [])
                    self.frame_text[row][col].set_text("")
                    continue

                frame_idx = int(snap_frames[col])
                img = self._load_frame_image(frame_idx)
                tid = self.track_ids[row]

                patch, segs = self._get_patch_and_segments(img, frame_idx, tid)
                self.im[row][col].set_data(patch)

                for k in segs.keys():
                    self.seg_lines[row][col][k].set_data(*segs[k])

                if row == 0:
                    self.frame_text[row][col].set_text(f"f={frame_idx}")
                else:
                    self.frame_text[row][col].set_text("")

    def _update_all(self):
        self._update_timeseries()
        self._update_grid()
        self.fig.canvas.draw_idle()

    # ---------- イベント（上下のみ） ----------

    def on_key_press(self, event):
        if event.key in ("up", "w"):
            if self.current_window > 0:
                self.current_window -= 1
                self._update_all()
        elif event.key in ("down", "s"):
            if self.current_window < self.n_windows - 1:
                self.current_window += 1
                self._update_all()


def main():
    viewer = TailbeatPaperViewer(
        CSV_PATH,
        FRAMES_DIR,
        window_size=WINDOW_SIZE,
        fps=FPS,
        bp_lo=BP_LO_HZ,
        bp_hi=BP_HI_HZ,
        snap_step=SNAP_STEP,
        patch_w=PATCH_W,
        patch_h=PATCH_H,
        scale=SCALE,
    )
    plt.show()


if __name__ == "__main__":
    main()
