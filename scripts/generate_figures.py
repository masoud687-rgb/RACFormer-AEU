"""Generate manuscript figures from the tracked CSV tables.

Run from the repository root:
    python scripts/generate_figures.py

Requires matplotlib and pandas. Figures are written to results/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "paper_tables"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def accuracy_vs_snr() -> None:
    data = pd.read_csv(TABLES / "Table_2_Per_SNR_Accuracy.csv")
    x = data["SNR_dB"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.4, 4.9), constrained_layout=True)
    ax.plot(x, data["RACFormer_Accuracy_percent"], marker="o",
            linewidth=2.2, label="RACFormer")
    ax.plot(x, data["CNN_LSTM_Accuracy_percent"], marker="o",
            linewidth=2.2, label="CNN-LSTM")
    ax.set_xlabel("Test SNR (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy across unseen SNR levels")
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(OUT / "Figure_1_Accuracy_vs_SNR.png", dpi=300)
    plt.close(fig)


def confusion_matrices() -> None:
    class_names = [
        "8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK",
        "PAM4", "QAM16", "QAM64", "QPSK", "WBFM",
    ]
    files = [
        ("RACFormer", "racformer_Confusion_Matrix_RowNormalized.csv"),
        ("CNN-LSTM", "cnn_lstm_Confusion_Matrix_RowNormalized.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), constrained_layout=True)
    for ax, (title, filename) in zip(axes, files):
        matrix = pd.read_csv(TABLES / filename, index_col=0).to_numpy(dtype=float)
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                ax.text(j, i, f"{value:.0f}", ha="center", va="center",
                        fontsize=6.3,
                        color="white" if value > 50 else "black")
    fig.colorbar(image, ax=axes, shrink=0.82, label="Row-normalized count (%)")
    fig.savefig(OUT / "Figure_2_Confusion_Matrices.png", dpi=300)
    plt.close(fig)


def classwise_f1() -> None:
    data = pd.read_csv(TABLES / "Table_3_Per_Class_Metrics.csv")
    x = np.arange(len(data))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 5.0), constrained_layout=True)
    ax.bar(x - width / 2, data["RACFormer_F1_percent"], width, label="RACFormer")
    ax.bar(x + width / 2, data["CNN_LSTM_F1_percent"], width, label="CNN-LSTM")
    ax.set_xticks(x, data["Class"], rotation=35, ha="right")
    ax.set_ylabel("F1-score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Class-wise F1-score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(OUT / "Figure_3_Classwise_F1.png", dpi=300)
    plt.close(fig)


def main() -> None:
    accuracy_vs_snr()
    confusion_matrices()
    classwise_f1()
    print(f"Figures generated in: {OUT}")


if __name__ == "__main__":
    main()
