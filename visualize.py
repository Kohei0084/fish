#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2匹分の体軸トラッキング CSV（*_all_fixedid.csv）から

  - 2個体の tailbeat 時系列（体軸に対する尾先の横変位）
  - バンドパス (デフォルト 1–6 Hz)
  - window ごとの 2個体 tailbeat の相関 r

を計算し，インタラクティブに可視化するツール。

Figure 構成:
  上段:
    - 選択中 window の 2個体 tailbeat 時系列
    - 現在フレーム位置に赤い縦線
    - テキストで window 番号と相関 r を表示

  下段:
    - 左: track_id 0 の切り出し画像 + 体軸/尾の線
    - 右: track_id 1 の切り出し画像 + 体軸/尾の線

操作:
  → / d : 次のフレームへ
  ← / a : 前のフレームへ
  ↑ / w : 1 window 分 前へジャンプ
  ↓ / s : 1 window 分 次へジャンプ
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from PIL import Image


# ========= ユーザー設定 =========
# 処理したい CSV のパス
CSV_PATH = r"data_fixed_id\yolo_pose_track_2-B-1_all_fixedid.csv"

# 対応するフレーム画像が入っているフォルダ
# 画像ファイル名は frame_000000.bmp のような形式を想定
FRAMES_DIR = r"E:\Ohashi\image_data\2-B-0"

# tailbeat の window サイズ（frame）
WINDOW_SIZE = 50

# フレームレート [Hz]（必要に応じて変更）
FPS = 60.0

# バンドパスの設定 [Hz]
BP_LO_HZ = 1.0
BP_HI_HZ = 6.0

# 1個体あたりの表示パッチサイズ [pixel]
PATCH_W = 100
PATCH_H = 200
# ================================


def parse_frame(v):
    """frame 列が 'frame_000357' のような文字列でも int に直す。"""
    s = str(v)
    if s.startswith("frame_"):
        return int(s.split("_")[-1])
    return int(s)


def bandpass_filter(x, fs, lo, hi, order=3):
    """単純な Butterworth バンドパス + filtfilt。"""
    nyq = 0.5 * fs
    low = lo / nyq
    high = hi / nyq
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

        # データ読み込み & tailbeat 計算
        self._load_data()
        self._compute_tailbeat()

        # 現在のインデックス（0 = 全体の先頭フレーム）
        self.current_index = 0

        # Figure 構築
        self._init_figure()
        self._update_plots()

        # キーイベント登録
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)

    # ---------- データ処理部分 ----------

    def _load_data(self):
        df = pd.read_csv(self.csv_path)
        df["frame_idx"] = df["frame"].map(parse_frame)

        # 必要な列だけ残す
        cols = [
            "frame_idx", "track_id",
            "kp0_x", "kp0_y",
            "kp3_x", "kp3_y",
            "kp5_x", "kp5_y",
        ]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"CSV に必要な列がありません: {missing}")

        self.df = df[cols].copy()

        # track_id を確認（2個体前提）
        tids = sorted(self.df["track_id"].unique())
        if len(tids) < 2:
            raise ValueError("track_id が 2種類以上必要です。")
        # 最初の2つを使う（0,1 前提だが，他の ID でも OK）
        self.track_ids = tids[:2]

    def _compute_tailbeat_for_track(self, track_id):
        """
        1個体分について tailbeat (kp3→kp0 を体軸，kp3→kp5 の横ずれ) を算出。
        戻り値は frame_idx と tailbeat の DataFrame。
        """
        sub = self.df[self.df["track_id"] == track_id].copy()
        sub = sub.sort_values("frame_idx")

        # 体軸ベクトル kp3 -> kp0
        dx = sub["kp0_x"].values - sub["kp3_x"].values
        dy = sub["kp0_y"].values - sub["kp3_y"].values
        axis_len = np.hypot(dx, dy)
        axis_len[axis_len < 1e-6] = 1e-6  # ゼロ割防止

        ex = dx / axis_len
        ey = dy / axis_len

        # kp3 -> kp5 ベクトル
        tx = sub["kp5_x"].values - sub["kp3_x"].values
        ty = sub["kp5_y"].values - sub["kp3_y"].values

        # 体軸に対する垂直成分（2D クロスプロダクトの z 成分）
        lateral = ex * ty - ey * tx

        return pd.DataFrame({
            "frame_idx": sub["frame_idx"].values,
            f"tailbeat_raw_{track_id}": lateral
        })

    def _compute_tailbeat(self):
        """
        2個体分の tailbeat を計算してマージ，
        バンドパス後の時系列を self.tail0, self.tail1 に保存。
        """
        tb0 = self._compute_tailbeat_for_track(self.track_ids[0])
        tb1 = self._compute_tailbeat_for_track(self.track_ids[1])

        tb = pd.merge(tb0, tb1, on="frame_idx", how="inner")
        tb = tb.sort_values("frame_idx").reset_index(drop=True)

        self.frames = tb["frame_idx"].values.astype(int)
        self.n_frames = len(self.frames)
        self.n_windows = int(np.ceil(self.n_frames / self.window_size))

        # バンドパス
        self.tail0 = bandpass_filter(
            tb[f"tailbeat_raw_{self.track_ids[0]}"].values,
            self.fps, self.bp_lo, self.bp_hi
        )
        self.tail1 = bandpass_filter(
            tb[f"tailbeat_raw_{self.track_ids[1]}"].values,
            self.fps, self.bp_lo, self.bp_hi
        )

        # （必要なら外に出したいとき用）
        self.tailbeat_df = pd.DataFrame({
            "frame_idx": self.frames,
            f"tailbeat_{self.track_ids[0]}": self.tail0,
            f"tailbeat_{self.track_ids[1]}": self.tail1,
        })

    # ---------- Figure 初期化 ----------

    def _init_figure(self):
        self.fig = plt.figure(figsize=(10, 8))
        gs = self.fig.add_gridspec(2, 2, height_ratios=[1, 2])

        # 上段: tailbeat 時系列
        self.ax_ts = self.fig.add_subplot(gs[0, :])

        # 下段: 画像表示（左: track0 / 右: track1）
        self.ax_img0 = self.fig.add_subplot(gs[1, 0])
        self.ax_img1 = self.fig.add_subplot(gs[1, 1])

        # 最初の window
        sl = self._window_slice_for_index(self.current_index)
        x = self.frames[sl]
        y0 = self.tail0[sl]
        y1 = self.tail1[sl]

        self.line0, = self.ax_ts.plot(
            x, y0, label=f"track {self.track_ids[0]}"
        )
        self.line1, = self.ax_ts.plot(
            x, y1, label=f"track {self.track_ids[1]}"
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
        self.ax_ts.set_ylabel("tailbeat (band-pass)")
        self.ax_ts.legend()
        self.ax_ts.grid(True)

        # 下段の表示設定
        self.ax_img0.set_title(f"track {self.track_ids[0]}")
        self.ax_img1.set_title(f"track {self.track_ids[1]}")

        for ax in (self.ax_img0, self.ax_img1):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, self.patch_w)
            ax.set_ylim(self.patch_h, 0)  # 画像座標に合わせて上下反転

        # 最初のフレームの画像 & 体軸
        frame_idx = int(self.frames[self.current_index])
        img = self._load_frame_image(frame_idx)

        patch0, ax0_x, ax0_y, tail0_x, tail0_y = self._get_patch_and_axis(
            img, frame_idx, self.track_ids[0]
        )
        patch1, ax1_x, ax1_y, tail1_x, tail1_y = self._get_patch_and_axis(
            img, frame_idx, self.track_ids[1]
        )

        self.im0 = self.ax_img0.imshow(patch0, origin="upper")
        self.axis_line0, = self.ax_img0.plot(ax0_x, ax0_y, color="cyan", lw=2)
        self.tail_line0, = self.ax_img0.plot(tail0_x, tail0_y, color="yellow", lw=2)

        self.im1 = self.ax_img1.imshow(patch1, origin="upper")
        self.axis_line1, = self.ax_img1.plot(ax1_x, ax1_y, color="cyan", lw=2)
        self.tail_line1, = self.ax_img1.plot(tail1_x, tail1_y, color="yellow", lw=2)

    # ---------- 画像表示用ユーティリティ ----------

    def _window_slice_for_index(self, idx):
        """現在 index が属する window のスライスを返す。"""
        w = idx // self.window_size
        start = w * self.window_size
        end = min(start + self.window_size, self.n_frames)
        return slice(start, end)

    def _load_frame_image(self, frame_idx):
        """frame_idx に対応する BMP を読み込む（なければ真っ黒）。"""
        fname = f"frame_{frame_idx:06d}.bmp"
        path = os.path.join(self.frames_dir, fname)
        if not os.path.exists(path):
            # 画像が無い場合は黒画面
            return np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)
        img = Image.open(path).convert("RGB")
        return np.array(img)

    def _get_patch_and_axis(self, img, frame_idx, track_id):
        """
        1個体分のパッチ画像と，
        その中での kp3->kp0(体軸) / kp3->kp5(尾) の線分を返す。

        - kp0 をパッチ上端付近に置くイメージで切り出し
        - 横幅 100px, 縦 200px（PATCH_W, PATCH_H）
        """
        h, w = img.shape[:2]

        sub = self.df[
            (self.df["frame_idx"] == frame_idx) &
            (self.df["track_id"] == track_id)
        ]
        if sub.empty:
            patch = np.zeros((self.patch_h, self.patch_w, 3), dtype=np.uint8)
            return patch, [], [], [], []

        r = sub.iloc[0]
        cx = float(r["kp0_x"])
        cy = float(r["kp0_y"])

        # kp0 がパッチ中央の x，パッチ上端 y=0 付近に来るように切り出し
        x0 = int(round(cx - self.patch_w / 2))
        y0 = int(round(cy))  # kp0 がパッチの y=0 付近

        # 画像範囲内にクリップ
        x0 = max(0, min(x0, w - self.patch_w))
        y0 = max(0, min(y0, h - self.patch_h))

        patch = img[y0:y0 + self.patch_h, x0:x0 + self.patch_w].copy()

        # パッチ内座標に変換
        k0x = float(r["kp0_x"]) - x0
        k0y = float(r["kp0_y"]) - y0
        k3x = float(r["kp3_x"]) - x0
        k3y = float(r["kp3_y"]) - y0
        k5x = float(r["kp5_x"]) - x0
        k5y = float(r["kp5_y"]) - y0

        axis_x = [k3x, k0x]
        axis_y = [k3y, k0y]
        tail_x = [k3x, k5x]
        tail_y = [k3y, k5y]

        return patch, axis_x, axis_y, tail_x, tail_y

    # ---------- プロット更新 & イベント ----------

    def _update_plots(self):
        # 現在 index に対応する window を取得
        sl = self._window_slice_for_index(self.current_index)
        x = self.frames[sl]
        y0 = self.tail0[sl]
        y1 = self.tail1[sl]

        # 時系列線の更新
        self.line0.set_data(x, y0)
        self.line1.set_data(x, y1)

        self.ax_ts.set_xlim(x[0], x[-1])
        ymin = min(y0.min(), y1.min())
        ymax = max(y0.max(), y1.max())
        margin = 0.1 * (ymax - ymin + 1e-6)
        self.ax_ts.set_ylim(ymin - margin, ymax + margin)

        # window 内の相関 r
        if len(y0) >= 2 and np.any(np.isfinite(y0)) and np.any(np.isfinite(y1)):
            r = np.corrcoef(y0, y1)[0, 1]
        else:
            r = np.nan
        win = self.current_index // self.window_size + 1
        self.text_r.set_text(f"window {win}/{self.n_windows}  r = {r:.3f}")

        # 現在フレーム位置の赤線
        xcurr = self.frames[self.current_index]
        self.vline.set_xdata([xcurr, xcurr])

        # 下段画像の更新
        frame_idx = int(xcurr)
        img = self._load_frame_image(frame_idx)

        patch0, ax0_x, ax0_y, tail0_x, tail0_y = self._get_patch_and_axis(
            img, frame_idx, self.track_ids[0]
        )
        patch1, ax1_x, ax1_y, tail1_x, tail1_y = self._get_patch_and_axis(
            img, frame_idx, self.track_ids[1]
        )

        self.im0.set_data(patch0)
        self.axis_line0.set_data(ax0_x, ax0_y)
        self.tail_line0.set_data(tail0_x, tail0_y)

        self.im1.set_data(patch1)
        self.axis_line1.set_data(ax1_x, ax1_y)
        self.tail_line1.set_data(tail1_x, tail1_y)

        self.fig.canvas.draw_idle()

    def on_key_press(self, event):
        """キーボード操作でフレーム / window を移動。"""
        if event.key in ("right", "d"):
            # 次のフレームへ
            if self.current_index < self.n_frames - 1:
                self.current_index += 1
                self._update_plots()

        elif event.key in ("left", "a"):
            # 前のフレームへ
            if self.current_index > 0:
                self.current_index -= 1
                self._update_plots()

        elif event.key in ("up", "w"):
            # 1 window 分戻る
            new_idx = max(0, self.current_index - self.window_size)
            if new_idx != self.current_index:
                self.current_index = new_idx
                self._update_plots()

        elif event.key in ("down", "s"):
            # 1 window 分進む
            new_idx = min(self.n_frames - 1, self.current_index + self.window_size)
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
