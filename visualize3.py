#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2匹分の体軸トラッキング CSV（*_all_fixedid.csv）から

  - 2個体の tailbeat 時系列（体軸に対する尾先の横変位）
  - バンドパス
  - window ごとの 2個体 tailbeat の相関 r

を計算し，インタラクティブに可視化するツール。

Figure 構成:
  上段:
    - 選択中 window の 2個体 tailbeat 時系列（バンドパス後: 実線）
    - その上に元の tailbeat（未フィルタ: 同色点線）をオーバーレイ
    - 現在フレーム位置に赤い縦線
    - テキストで window 番号と相関 r を表示

  下段:
    - 左: track_id 0 のパッチ（kp0→kp3 を縦軸にそろえて回転）
    - 右: track_id 1 のパッチ
    - 各 track について，上段の線色と揃えた線分を表示:
         * kp0–kp1, kp0–kp2, kp0–kp3, kp3–kp4 : 実線
         * kp4–kp5(元データ)                   : 点線
         * kp5_orig–kp5_bp                     : 点線
         * kp4–kp5_bp                          : 実線
      ここで kp5_bp は
         - 体軸からの横方向距離 = バンドパス tailbeat
         - |kp4-kp5_bp| = |kp4-kp5_orig|
      を満たす点（ただし |dx| > |kp4-kp5| のときは範囲内にクランプ）。
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from PIL import Image
import cv2


# ========= ユーザー設定 =========
CSV_PATH = r"data_fixed_id\yolo_pose_track_2-B-1_all_fixedid.csv"
FRAMES_DIR = r"E:\Ohashi\image_data\2-B-1"

WINDOW_SIZE = 30
FPS = 30.0

# 30 fps の場合 Nyquist = 15 Hz なので、BP_HI_HZ は 15 未満にする
BP_LO_HZ = 0.3
BP_HI_HZ = 6

PATCH_W = 100
PATCH_H = 130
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
    # butter の仕様: 0 < low < high < 1
    if low <= 0:
        low = 1e-6
    if high >= 1:
        high = 0.999
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, x)


class TailbeatViewer:
    def __init__(self, csv_path, frames_dir,
                 window_size=50, fps=60.0,
                 bp_lo=1.0, bp_hi=6.0,
                 patch_w=100, patch_h=200):
        self.csv_path = csv_path
        self.frames_dir = frames_dir
        self.window_size = int(window_size)
        self.fps = float(fps)
        self.bp_lo = float(bp_lo)
        self.bp_hi = float(bp_hi)
        self.patch_w = int(patch_w)
        self.patch_h = int(patch_h)

        self._load_data()
        self._compute_tailbeat()

        self.current_index = 0

        self._init_figure()
        self._update_plots()

        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)

    # ---------- データ処理部分 ----------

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

        tb = pd.merge(tb0, tb1, on="frame_idx", how="inner")
        tb = tb.sort_values("frame_idx").reset_index(drop=True)

        self.frames = tb["frame_idx"].values.astype(int)
        self.n_frames = len(self.frames)
        self.n_windows = int(np.ceil(self.n_frames / self.window_size))

        self.tail0_raw = tb[f"tailbeat_raw_{self.track_ids[0]}"].values
        self.tail1_raw = tb[f"tailbeat_raw_{self.track_ids[1]}"].values

        self.tail0 = bandpass_filter(
            self.tail0_raw, self.fps, self.bp_lo, self.bp_hi
        )
        self.tail1 = bandpass_filter(
            self.tail1_raw, self.fps, self.bp_lo, self.bp_hi
        )

        self.tailbeat_df = pd.DataFrame({
            "frame_idx": self.frames,
            f"tailbeat_raw_{self.track_ids[0]}": self.tail0_raw,
            f"tailbeat_raw_{self.track_ids[1]}": self.tail1_raw,
            f"tailbeat_bp_{self.track_ids[0]}": self.tail0,
            f"tailbeat_bp_{self.track_ids[1]}": self.tail1,
        })

    def _get_tailbeat_vals(self, frame_idx, track_id):
        """指定フレーム・track の tailbeat (raw, bp) を返す。"""
        idx_arr = np.where(self.frames == frame_idx)[0]
        if len(idx_arr) == 0:
            return None, None
        idx = int(idx_arr[0])
        if track_id == self.track_ids[0]:
            return float(self.tail0_raw[idx]), float(self.tail0[idx])
        else:
            return float(self.tail1_raw[idx]), float(self.tail1[idx])

    # ---------- Figure 初期化 ----------

    def _init_figure(self):
        self.fig = plt.figure(figsize=(12, 9))
        gs = self.fig.add_gridspec(2, 2, height_ratios=[1, 2])

        self.ax_ts = self.fig.add_subplot(gs[0, :])
        self.ax_img0 = self.fig.add_subplot(gs[1, 0])
        self.ax_img1 = self.fig.add_subplot(gs[1, 1])

        sl = self._window_slice_for_index(self.current_index)
        x = self.frames[sl]
        y0 = self.tail0[sl]
        y1 = self.tail1[sl]
        y0_raw = self.tail0_raw[sl]
        y1_raw = self.tail1_raw[sl]

        self.line0, = self.ax_ts.plot(
            x, y0, label=f"track {self.track_ids[0]}"
        )
        self.line1, = self.ax_ts.plot(
            x, y1, label=f"track {self.track_ids[1]}"
        )

        color0 = self.line0.get_color()
        color1 = self.line1.get_color()
        self.track_colors = {
            self.track_ids[0]: color0,
            self.track_ids[1]: color1,
        }

        self.line0_raw, = self.ax_ts.plot(
            x, y0_raw, linestyle="--", alpha=0.4,
            color=color0, label="_nolegend_"
        )
        self.line1_raw, = self.ax_ts.plot(
            x, y1_raw, linestyle="--", alpha=0.4,
            color=color1, label="_nolegend_"
        )

        self.vline = self.ax_ts.axvline(
            self.frames[self.current_index],
            color="red", linestyle="--"
        )
        self.text_r = self.ax_ts.text(
            0.02, 0.95, "",
            transform=self.ax_ts.transAxes,
            va="top", ha="left"
        )

        self.ax_ts.set_xlabel("frame")
        self.ax_ts.set_ylabel("tailbeat")
        self.ax_ts.legend()
        self.ax_ts.grid(True)

        self.ax_img0.set_title(f"track {self.track_ids[0]}")
        self.ax_img1.set_title(f"track {self.track_ids[1]}")

        for ax in (self.ax_img0, self.ax_img1):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, self.patch_w)
            ax.set_ylim(self.patch_h, 0)

        frame_idx = int(self.frames[self.current_index])
        img = self._load_frame_image(frame_idx)

        patch0, seg0 = self._get_patch_and_segments(
            img, frame_idx, self.track_ids[0]
        )
        patch1, seg1 = self._get_patch_and_segments(
            img, frame_idx, self.track_ids[1]
        )

        c0 = self.track_colors[self.track_ids[0]]
        c1 = self.track_colors[self.track_ids[1]]

        # track 0
        self.im0 = self.ax_img0.imshow(
            patch0, origin="upper",
            extent=(0, self.patch_w, self.patch_h, 0)
        )
        self.ax0_axis, = self.ax_img0.plot(*seg0["axis"], color=c0, lw=2)
        self.ax0_k0k1, = self.ax_img0.plot(*seg0["k0k1"], color=c0, lw=2)
        self.ax0_k0k2, = self.ax_img0.plot(*seg0["k0k2"], color=c0, lw=2)
        self.ax0_k0k3, = self.ax_img0.plot(*seg0["k0k3"], color=c0, lw=2)
        self.ax0_k3k4, = self.ax_img0.plot(*seg0["k3k4"], color=c0, lw=2)
        self.ax0_k4k5_orig, = self.ax_img0.plot(
            *seg0["k4k5_orig"], color=c0, lw=2, linestyle="--")
        self.ax0_k5orig_k5bp, = self.ax_img0.plot(
            *seg0["k5orig_k5bp"], color=c0, lw=2, linestyle="--")
        self.ax0_k4k5_bp, = self.ax_img0.plot(
            *seg0["k4k5_bp"], color=c0, lw=2)

        # track 1
        self.im1 = self.ax_img1.imshow(
            patch1, origin="upper",
            extent=(0, self.patch_w, self.patch_h, 0)
        )
        self.ax1_axis, = self.ax_img1.plot(*seg1["axis"], color=c1, lw=2)
        self.ax1_k0k1, = self.ax_img1.plot(*seg1["k0k1"], color=c1, lw=2)
        self.ax1_k0k2, = self.ax_img1.plot(*seg1["k0k2"], color=c1, lw=2)
        self.ax1_k0k3, = self.ax_img1.plot(*seg1["k0k3"], color=c1, lw=2)
        self.ax1_k3k4, = self.ax_img1.plot(*seg1["k3k4"], color=c1, lw=2)
        self.ax1_k4k5_orig, = self.ax_img1.plot(
            *seg1["k4k5_orig"], color=c1, lw=2, linestyle="--")
        self.ax1_k5orig_k5bp, = self.ax_img1.plot(
            *seg1["k5orig_k5bp"], color=c1, lw=2, linestyle="--")
        self.ax1_k4k5_bp, = self.ax_img1.plot(
            *seg1["k4k5_bp"], color=c1, lw=2)

    # ---------- 画像表示ユーティリティ ----------

    def _window_slice_for_index(self, idx):
        w = idx // self.window_size
        start = w * self.window_size
        end = min(start + self.window_size, self.n_frames)
        return slice(start, end)

    def _load_frame_image(self, frame_idx):
        fname = f"frame_{frame_idx:06d}.bmp"
        path = os.path.join(self.frames_dir, fname)
        if not os.path.exists(path):
            return np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)
        img = Image.open(path).convert("RGB")
        return np.array(img)

    def _get_patch_and_segments(self, img, frame_idx, track_id):
        """
        1個体分のパッチ画像と，各種線分の座標を返す。
        戻り値:
          patch, segs(dict)
        segs には
          axis, k0k1, k0k2, k0k3, k3k4,
          k4k5_orig, k5orig_k5bp, k4k5_bp
        が入る（いずれも (xs, ys)）。
        """

        sub = self.df[
            (self.df["frame_idx"] == frame_idx) &
            (self.df["track_id"] == track_id)
        ]
        if sub.empty:
            patch = np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)
            empty = ([], [])
            segs = {
                "axis": empty,
                "k0k1": empty, "k0k2": empty, "k0k3": empty, "k3k4": empty,
                "k4k5_orig": empty, "k5orig_k5bp": empty, "k4k5_bp": empty,
            }
            return patch, segs

        r = sub.iloc[0]

        # 元画像座標
        p0 = np.array([r["kp0_x"], r["kp0_y"]], dtype=np.float32)
        p1 = np.array([r["kp1_x"], r["kp1_y"]], dtype=np.float32)
        p2 = np.array([r["kp2_x"], r["kp2_y"]], dtype=np.float32)
        p3 = np.array([r["kp3_x"], r["kp3_y"]], dtype=np.float32)
        p4 = np.array([r["kp4_x"], r["kp4_y"]], dtype=np.float32)
        p5 = np.array([r["kp5_x"], r["kp5_y"]], dtype=np.float32)

        v = p3 - p0
        L = float(np.hypot(v[0], v[1]))
        if L < 1e-6:
            R = np.eye(2, dtype=np.float32)
        else:
            dx, dy = v[0], v[1]
            R = np.array(
                [[dy / L, -dx / L],
                 [dx / L,  dy / L]],
                dtype=np.float32
            )

        tx = - (R[0, 0] * p0[0] + R[0, 1] * p0[1]) + self.patch_w / 2.0
        ty = - (R[1, 0] * p0[0] + R[1, 1] * p0[1]) + 0.0
        M = np.array([[R[0, 0], R[0, 1], tx],
                      [R[1, 0], R[1, 1], ty]],
                     dtype=np.float32)

        patch = cv2.warpAffine(
            img, M, (self.patch_w, self.patch_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        def tf(pt):
            v_pt = pt.astype(np.float32)
            out = R @ (v_pt - p0) + np.array(
                [self.patch_w / 2.0, 0.0], dtype=np.float32
            )
            return float(out[0]), float(out[1])

        k0x, k0y = tf(p0)
        k1x, k1y = tf(p1)
        k2x, k2y = tf(p2)
        k3x, k3y = tf(p3)
        k4x, k4y = tf(p4)
        k5x, k5y = tf(p5)

        # axis & body
        axis = ([k3x, k0x], [k3y, k0y])
        k0k1 = ([k0x, k1x], [k0y, k1y])
        k0k2 = ([k0x, k2x], [k0y, k2y])
        k0k3 = ([k0x, k3x], [k0y, k3y])
        k3k4 = ([k3x, k4x], [k3y, k4y])

        # tail: 元データ kp4-kp5（点線）
        k4k5_orig = ([k4x, k5x], [k4y, k5y])

        # バンドパス後の kp5 を計算
        raw_val, bp_val = self._get_tailbeat_vals(frame_idx, track_id)
        k5orig_k5bp = ([], [])
        k4k5_bp = ([], [])

        if raw_val is not None and np.isfinite(raw_val) and np.isfinite(bp_val):
            # 体軸中心 x 座標
            axis_x = 0.5 * (k0x + k3x)

            # 元 tailbeat とパッチ上の横方向変位のスケールを合わせる
            lat_orig_pix = k5x - axis_x
            if abs(raw_val) < 1e-6:
                sign = np.sign(lat_orig_pix) if abs(lat_orig_pix) > 1e-3 else 1.0
                scale = sign
            else:
                scale = lat_orig_pix / raw_val  # [pixel / tailbeat-unit]

            x_bp = axis_x + scale * bp_val

            # |kp4-kp5| を維持したいが、|dx| > 長さ の場合はクランプして必ず解を作る
            L45 = float(np.hypot(k5x - k4x, k5y - k4y))
            dx = x_bp - k4x

            if L45 < 1e-6:
                # 尾びれ長がほぼゼロなら元の点を使用
                k5bp_x, k5bp_y = k5x, k5y
            else:
                max_dx = L45 * 0.999
                if abs(dx) > max_dx:
                    dx = np.sign(dx) * max_dx

                sq = L45**2 - dx**2
                dy = float(np.sqrt(max(sq, 0.0)))

                if k5y >= k4y:
                    y_bp = k4y + dy
                else:
                    y_bp = k4y - dy

                k5bp_x, k5bp_y = k4x + dx, y_bp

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

    # ---------- プロット更新 & イベント ----------

    def _update_plots(self):
        sl = self._window_slice_for_index(self.current_index)
        x = self.frames[sl]
        y0 = self.tail0[sl]
        y1 = self.tail1[sl]
        y0_raw = self.tail0_raw[sl]
        y1_raw = self.tail1_raw[sl]

        self.line0.set_data(x, y0)
        self.line1.set_data(x, y1)
        self.line0_raw.set_data(x, y0_raw)
        self.line1_raw.set_data(x, y1_raw)

        self.ax_ts.set_xlim(x[0], x[-1])
        ymin = min(y0.min(), y1.min(), y0_raw.min(), y1_raw.min())
        ymax = max(y0.max(), y1.max(), y0_raw.max(), y1_raw.max())
        margin = 0.1 * (ymax - ymin + 1e-6)
        self.ax_ts.set_ylim(ymin - margin, ymax + margin)

        if len(y0) >= 2 and np.any(np.isfinite(y0)) and np.any(np.isfinite(y1)):
            r = np.corrcoef(y0, y1)[0, 1]
        else:
            r = np.nan
        win = self.current_index // self.window_size + 1
        self.text_r.set_text(f"window {win}/{self.n_windows}  r = {r:.3f}")

        xcurr = self.frames[self.current_index]
        self.vline.set_xdata([xcurr, xcurr])

        frame_idx = int(xcurr)
        img = self._load_frame_image(frame_idx)

        patch0, seg0 = self._get_patch_and_segments(
            img, frame_idx, self.track_ids[0]
        )
        patch1, seg1 = self._get_patch_and_segments(
            img, frame_idx, self.track_ids[1]
        )

        # track 0
        self.im0.set_data(patch0)
        self.ax0_axis.set_data(*seg0["axis"])
        self.ax0_k0k1.set_data(*seg0["k0k1"])
        self.ax0_k0k2.set_data(*seg0["k0k2"])
        self.ax0_k0k3.set_data(*seg0["k0k3"])
        self.ax0_k3k4.set_data(*seg0["k3k4"])
        self.ax0_k4k5_orig.set_data(*seg0["k4k5_orig"])
        self.ax0_k5orig_k5bp.set_data(*seg0["k5orig_k5bp"])
        self.ax0_k4k5_bp.set_data(*seg0["k4k5_bp"])

        # track 1
        self.im1.set_data(patch1)
        self.ax1_axis.set_data(*seg1["axis"])
        self.ax1_k0k1.set_data(*seg1["k0k1"])
        self.ax1_k0k2.set_data(*seg1["k0k2"])
        self.ax1_k0k3.set_data(*seg1["k0k3"])
        self.ax1_k3k4.set_data(*seg1["k3k4"])
        self.ax1_k4k5_orig.set_data(*seg1["k4k5_orig"])
        self.ax1_k5orig_k5bp.set_data(*seg1["k5orig_k5bp"])
        self.ax1_k4k5_bp.set_data(*seg1["k4k5_bp"])

        self.fig.canvas.draw_idle()

    def on_key_press(self, event):
        if event.key in ("right", "d"):
            if self.current_index < self.n_frames - 1:
                self.current_index += 1
                self._update_plots()

        elif event.key in ("left", "a"):
            if self.current_index > 0:
                self.current_index -= 1
                self._update_plots()

        elif event.key in ("up", "w"):
            new_idx = max(0, self.current_index - self.window_size)
            if new_idx != self.current_index:
                self.current_index = new_idx
                self._update_plots()

        elif event.key in ("down", "s"):
            new_idx = min(self.n_frames - 1,
                          self.current_index + self.window_size)
            if new_idx != self.current_index:
                self.current_index = new_idx
                self._update_plots()


def main():
    viewer = TailbeatViewer(
        CSV_PATH,
        FRAMES_DIR,
        window_size=WINDOW_SIZE,
        fps=FPS,
        bp_lo=BP_LO_HZ,
        bp_hi=BP_HI_HZ,
        patch_w=PATCH_W,
        patch_h=PATCH_H,
    )
    plt.show()


if __name__ == "__main__":
    main()
