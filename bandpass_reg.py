#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
指定フォルダ内の *_clean_all_fixedid.csv を走査して，tailbeat のパワースペクトルを調べるスクリプト。

・各 CSV, 各 track_id について tailbeat_raw を計算
・Welch 法でパワースペクトル密度 (PSD) を推定
・各シリーズごとの PSD 図を保存
・全シリーズの PSD の平均をとった図を保存
・平均 PSD から，累積パワー 5〜95% に入る周波数帯を「バンドパス候補」としてテキスト出力
    → あくまでノイズ除去の目安で，最終的なカットオフは図を見て判断すること

tailbeat の定義:
  - 体軸ベクトル:  kp3 -> kp0
  - 尾ベクトル  :  kp3 -> kp5
  - tailbeat_raw = 体軸に垂直な方向の kp5 の成分 (sign 付き)
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch


# ========= ユーザー設定 =========
# CSV が入っているフォルダ
INPUT_DIR = r"data_fixed_id"

# 出力フォルダ
OUTPUT_DIR = r"tailbeat_spectrum_check"

# 対象となる CSV ファイルのパターン
FILE_GLOB = "*_all_fixedid.csv"

# フレームレート [Hz]
FPS = 30.0

# Welch 法の窓長（長くしすぎると短いデータが無視される）
WELCH_NPERSEG = 1024   # 実際には min(WELCH_NPERSEG, len(series)) が使われる

# 「累積パワー何 % を落とすか」のしきい値（下位・上位）
LOW_CUM_FRAC = 0.01
HIGH_CUM_FRAC = 0.99
# ==============================


def parse_frame(v):
    """frame 列が 'frame_000357' のような文字列でも int に直す。"""
    s = str(v)
    if s.startswith("frame_"):
        return int(s.split("_")[-1])
    return int(s)


def compute_tailbeat(df_one_track: pd.DataFrame) -> np.ndarray:
    """
    1 track 分の DataFrame から tailbeat_raw の時系列を計算して返す。
    df_one_track は単一の track_id のみを含む前提。
    """
    df = df_one_track.sort_values("frame_idx").copy()

    dx = df["kp0_x"].values - df["kp3_x"].values
    dy = df["kp0_y"].values - df["kp3_y"].values
    axis_len = np.hypot(dx, dy)
    axis_len[axis_len < 1e-6] = 1e-6

    ex = dx / axis_len
    ey = dy / axis_len

    tx = df["kp5_x"].values - df["kp3_x"].values
    ty = df["kp5_y"].values - df["kp3_y"].values

    lateral = ex * ty - ey * tx   # 体軸に垂直な成分

    return lateral.astype(float)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    input_dir = Path(INPUT_DIR)
    csv_paths = sorted(input_dir.glob(FILE_GLOB))

    if not csv_paths:
        print(f"[WARN] CSV が見つかりません: {input_dir / FILE_GLOB}")
        return

    all_freq = None
    all_psd_list = []   # 後で平均をとる用

    summary_rows = []

    for csv_path in csv_paths:
        print(f"[INFO] processing: {csv_path.name}")
        df = pd.read_csv(csv_path)

        # frame_idx を整数化
        df["frame_idx"] = df["frame"].map(parse_frame)

        # 必要な列があるかチェック
        required_cols = [
            "frame_idx", "track_id",
            "kp0_x", "kp0_y",
            "kp3_x", "kp3_y",
            "kp5_x", "kp5_y",
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            print(f"  [SKIP] 必要な列が不足: {missing}")
            continue

        for tid in sorted(df["track_id"].unique()):
            sub = df[df["track_id"] == tid]
            if len(sub) < 10:
                print(f"  [SKIP] track_id {tid}: サンプル数が少なすぎます ({len(sub)})")
                continue

            tail = compute_tailbeat(sub)
            # NaN を除く（あれば）
            tail = tail[np.isfinite(tail)]
            if len(tail) < 10:
                print(f"  [SKIP] track_id {tid}: 有効サンプルが少なすぎます")
                continue

            # Welch の PSD
            nperseg = min(WELCH_NPERSEG, len(tail))
            if nperseg < 16:
                print(f"  [SKIP] track_id {tid}: nperseg が小さすぎます ({nperseg})")
                continue

            f, Pxx = welch(
                tail,
                fs=FPS,
                nperseg=nperseg,
                detrend="constant",
                scaling="density"
            )

            # 全体平均用に保存
            if all_freq is None:
                all_freq = f
            else:
                # 念のため 周波数軸が同じか確認（違えば補間が必要）
                if not np.allclose(all_freq, f):
                    # ここでは簡単に補間して all_freq に合わせる
                    Pxx = np.interp(all_freq, f, Pxx)
                    f = all_freq
            all_psd_list.append(Pxx)

            # 個別 PSD 図を保存
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(f, Pxx)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel("PSD")
            ax.set_title(f"{csv_path.name}  track_id={tid}")
            ax.set_xlim(0, FPS / 2.0)
            ax.grid(True)

            out_png = Path(OUTPUT_DIR) / f"psd_{csv_path.stem}_track{tid}.png"
            fig.tight_layout()
            fig.savefig(out_png, dpi=200)
            plt.close(fig)

            # 簡単な summary（ピーク周波数など）
            peak_idx = np.argmax(Pxx)
            peak_freq = f[peak_idx]
            summary_rows.append({
                "file": csv_path.name,
                "track_id": tid,
                "peak_freq_Hz": peak_freq,
            })

    if not all_psd_list:
        print("[ERROR] 有効な PSD が 1 つも得られませんでした")
        return

    # ========= 全シリーズ平均の PSD =========
    all_psd = np.vstack(all_psd_list)
    mean_psd = all_psd.mean(axis=0)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(all_freq, mean_psd)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Mean PSD")
    ax.set_title("Mean tailbeat PSD (all files & tracks)")
    ax.set_xlim(0, FPS / 2.0)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(Path(OUTPUT_DIR) / "psd_mean_all.png", dpi=250)
    plt.close(fig)

    # ========= 累積パワーから「候補バンド」を求める =========
    #   0 Hz からの累積和を取り，LOW_CUM_FRAC〜HIGH_CUM_FRAC に入る
    #   周波数帯を「信号が主に存在する帯域」とみなす
    power = mean_psd.copy()
    power[power < 0] = 0
    cumsum = np.cumsum(power)
    total = cumsum[-1]
    if total <= 0:
        print("[WARN] 平均 PSD の総パワーが 0 以下です。バンド提案は行いません。")
        return
    cdf = cumsum / total

    # 低周波側のカット候補
    f_lo = all_freq[np.searchsorted(cdf, LOW_CUM_FRAC)]
    # 高周波側のカット候補
    f_hi = all_freq[np.searchsorted(cdf, HIGH_CUM_FRAC)]

    # テキスト出力
    txt_path = Path(OUTPUT_DIR) / "bandpass_suggestion.txt"
    with open(txt_path, "w", encoding="utf-8") as ftxt:
        ftxt.write("=== tailbeat バンドパス候補 (ノイズ除去の目安) ===\n")
        ftxt.write(f"FPS = {FPS:.1f} Hz  → Nyquist = {FPS/2:.1f} Hz\n")
        ftxt.write(f"累積パワー {LOW_CUM_FRAC*100:.1f}% 以上 {HIGH_CUM_FRAC*100:.1f}% 以下に入る帯域:\n")
        ftxt.write(f"  推定下限周波数  f_lo ≈ {f_lo:.3f} Hz\n")
        ftxt.write(f"  推定上限周波数  f_hi ≈ {f_hi:.3f} Hz\n\n")
        ftxt.write("※あくまで平均 PSD に基づく自動推定です。\n")
        ftxt.write("  実際には psd_mean_all.png と各 PSD 図を目視し，\n")
        ftxt.write("  生理的にありえない高周波成分や明らかなトラッキングノイズ\n")
        ftxt.write("  の帯域をカットするよう最終的なバンドパスを決めてください。\n")

    # summary（ピーク周波数など）も CSV に出力
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(
            Path(OUTPUT_DIR) / "tailbeat_peak_freq_summary.csv",
            index=False
        )

    print("=== 処理完了 ===")
    print(f"平均 PSD 図: {Path(OUTPUT_DIR) / 'psd_mean_all.png'}")
    print(f"バンドパス候補: {txt_path}")


if __name__ == "__main__":
    main()
