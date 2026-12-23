#!/usr/bin/env python3
"""make_figures.py - draws the README figures from the CSV files in results/ into figures/."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b4b8c2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, ax, title, sub, name):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=26)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK2, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)


def pct(ax, axis="x"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def fig_models():
    s = pd.read_csv("results/summary.csv").head(5)
    names = ["MFCC (baseline)", "LFCC", "log-spectrogram", "wav2vec2-base", "WavLM-base-plus"]
    e = s.EER_all.values * 100
    ci = np.array([json.loads(c) for c in s.CI95_all]) * 100
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(names))[::-1]
    cols = [GREY] * 4 + [BLUE]
    ax.barh(y, e, color=cols, height=0.55)
    ax.errorbar(e, y, xerr=[e - ci[:, 0], ci[:, 1] - e], fmt="none", ecolor=INK, capsize=4, lw=1.2)
    for yi, v, hi in zip(y, e, ci[:, 1]):
        ax.text(hi + 0.6, yi, f"{v:.1f}%", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, names)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 36)
    pct(ax)
    finish(fig, ax, "WavLM cuts the error 4x vs. the MFCC baseline",
           "EER, lower is better · whiskers = 95% CI · speaker-disjoint 5-fold CV, 1,484 clips", "1_eer_by_model.png")


def fig_cross():
    c = pd.read_csv("results/cross_dataset.csv")
    order = ["mfcc", "lfcc", "logspec", "wav2vec2-base", "wavlm-base-plus"]
    names = ["MFCC", "LFCC", "log-spec", "wav2vec2", "WavLM"]
    a2c = [c[(c.features == f) & (c.train == "ASVspoof5")].EER_cross.iloc[0] * 100 for f in order]
    c2a = [c[(c.features == f) & (c.train == "CodecFake")].EER_cross.iloc[0] * 100 for f in order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x - 0.2, c2a, 0.38, color=BLUE, label="train CodecFake → test ASVspoof 5")
    b2 = ax.bar(x + 0.2, a2c, 0.38, color=ORANGE, label="train ASVspoof 5 → test CodecFake")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}", ha="center", fontsize=9, color=INK)
    ax.axhline(50, color=INK2, ls="--", lw=1)
    ax.text(4.62, 51, "chance", color=INK2, fontsize=9, ha="right")
    ax.set_xticks(x, names)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 68)
    pct(ax, "y")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.0), fontsize=9)
    finish(fig, ax, "Only the pretrained models transfer to the other dataset",
           "EER when trained on one source and tested on the other", "2_cross_dataset.png")


def fig_unseen():
    d = pd.read_csv("results/leave_one_system_out.csv")
    m = d[d.features == "mfcc"].set_index("system").EER_unseen * 100
    w = d[d.features == "wavlm-base-plus"].set_index("system").EER_unseen * 100
    short = {s: s.replace("funcodec-funcodec_", "FunCodec ").replace("descript-audio-codec-", "DAC ")
             .replace("academicodec_hifi_16k_", "AcademiCodec ").replace("_libritts-16k-", " ").replace("_general_16k_", " ")
             .replace("encodec_24khz", "EnCodec 24kHz") for s in m.index}
    order = list(m.index)
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    for yi, s in zip(y, order):
        ax.plot([w[s], m[s]], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(m[order], y, s=55, color=GREY, label="MFCC (baseline)", zorder=2, edgecolor="white", lw=1.5)
    ax.scatter(w[order], y, s=55, color=BLUE, label="WavLM", zorder=3, edgecolor="white", lw=1.5)
    ax.axvline(50, color=INK2, ls="--", lw=1)
    ax.set_yticks(y, [short[s] for s in order], fontsize=9)
    ax.axhspan(y[-1] - 0.5, y[8] + 0.5, color="#f4f6fa", zorder=0)
    ax.text(79, y[3], "ASVspoof 5\n(TTS / VC)", fontsize=9, color=INK2, ha="right", va="center")
    ax.text(79, y[12], "CodecFake\n(neural codecs)", fontsize=9, color=INK2, ha="right", va="center")
    ax.set_xlim(0, 80)
    ax.grid(axis="y", visible=False)
    pct(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.62, 1.0), fontsize=9, ncol=2)
    finish(fig, ax, "Spoofing systems never seen in training",
           "EER on each held-out system (leave-one-system-out) · DAC codecs stay hard", "3_unseen_systems.png")


def fig_robust():
    r = pd.read_csv("results/stage4_robustness.csv")
    conds = ["clean", "noise_20dB", "noise_10dB", "mp3_32k", "telephone"]
    labels = ["clean", "noise 20 dB", "noise 10 dB", "MP3 32 kb/s", "telephone"]
    series = [("lfcc", "LFCC", GREY), ("wavlm", "WavLM", BLUE), ("wavlm +aug", "WavLM + augmentation", AQUA)]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (m, name, col) in enumerate(series):
        v = [r[(r.model == m) & (r.condition == c)].EER.iloc[0] * 100 for c in conds]
        bars = ax.bar(x + (k - 1) * 0.27, v, 0.25, color=col, label=name)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 56)
    pct(ax, "y")
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
    finish(fig, ax, "Noise breaks the detectors; augmentation halves the damage",
           "EER on degraded test audio (stage 4) · training on degraded copies = augmentation", "4_robustness.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_models(); fig_cross(); fig_unseen(); fig_robust()
    print("figures written to", OUT)
