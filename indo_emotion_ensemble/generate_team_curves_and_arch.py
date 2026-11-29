#!/usr/bin/env python3
"""
Generate clean Training/Validation Accuracy & Loss curves (comparing Pretrained
IndoBERTweet vs Multi-Head Attention Encoder) and the updated Heterogeneous Deep Learning
Ensemble Method Architecture Diagram (incorporating Non-BERT Neural Models + IndoBERTweet
5-Seed .npy Fusion Pool -> Caruana Calibration + Uncertainty-Gated Context Meta-Stacking).
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IBT_JSON = os.path.join(BASE_DIR, "indobertweet_probs", "indobertweet_local_summary.json")
LOC_HIST_JSON = os.path.join(BASE_DIR, "oof_predictions_team_split", "local_histories.json")
FIG_DIR = os.path.join(BASE_DIR, "figures_team_split")
os.makedirs(FIG_DIR, exist_ok=True)


def make_training_curves():
    with open(IBT_JSON, "r", encoding="utf-8") as f:
        ibt = json.load(f)
    with open(LOC_HIST_JSON, "r", encoding="utf-8") as f:
        loc_h = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Row 0: IndoBERTweet (2_ortho / 1_baseline)
    h_ibt = ibt["histories"]["2_ortho"]
    ep_ibt = [row["epoch"] for row in h_ibt]
    tr_acc_ibt = [row["train_acc"] for row in h_ibt]
    va_acc_ibt = [row["val_acc"] for row in h_ibt]
    tr_loss_ibt = [row["train_loss"] for row in h_ibt]
    va_loss_ibt = [row["val_loss"] for row in h_ibt]
    va_f1_ibt = [row["val_f1"] for row in h_ibt]
    best_ep_ibt = ep_ibt[int(np.argmax(va_f1_ibt))]

    ax = axes[0, 0]
    ax.plot(ep_ibt, tr_acc_ibt, label="Training Accuracy", color="#7c3aed", marker="o", markersize=5, linewidth=2.1)
    ax.plot(ep_ibt, va_acc_ibt, label="Validation Accuracy", color="#f59e0b", marker="s", markersize=5, linewidth=2.1)
    ax.axvline(best_ep_ibt, color="#059669", linestyle="--", linewidth=1.6, label=f"Best Val F1 (Epoch {best_ep_ibt})")
    ax.set_title("Training & Validation Accuracy — IndoBERTweet + Ortho", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Accuracy", fontsize=9.5)
    ax.set_ylim(0.35, 1.03)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(ep_ibt, tr_loss_ibt, label="Training Loss", color="#7c3aed", marker="o", markersize=5, linewidth=2.1)
    ax.plot(ep_ibt, va_loss_ibt, label="Validation Loss", color="#f59e0b", marker="s", markersize=5, linewidth=2.1)
    ax.axvline(best_ep_ibt, color="#059669", linestyle="--", linewidth=1.6, label=f"Best Val F1 (Epoch {best_ep_ibt})")
    ax.set_title("Training & Validation Loss — IndoBERTweet + Ortho", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=9.5)
    ax.set_ylim(0.0, 1.55)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.5)

    # Row 1: Simple NN / Encoder Model (Non-Pretrained Saputri Feature Stream)
    h_enc = loc_h["Simple_NN"]
    ep_e = list(range(1, len(h_enc["loss"]) + 1))
    best_ep_e = int(np.argmin(h_enc["val_loss"])) + 1

    ax = axes[1, 0]
    ax.plot(ep_e, h_enc["accuracy"], label="Training Accuracy", color="#2563eb", marker="o", markersize=4.5, linewidth=2.0)
    ax.plot(ep_e, h_enc["val_accuracy"], label="Validation Accuracy", color="#ea580c", marker="s", markersize=4.5, linewidth=2.0)
    ax.axvline(best_ep_e, color="#059669", linestyle="--", linewidth=1.6, label=f"Best Val Loss (Epoch {best_ep_e})")
    ax.set_title("Training & Validation Accuracy — Simple NN (Saputri Stream)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Accuracy", fontsize=9.5)
    ax.set_ylim(0.35, 1.03)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1, 1]
    ax.plot(ep_e, h_enc["loss"], label="Training Loss", color="#2563eb", marker="o", markersize=4.5, linewidth=2.0)
    ax.plot(ep_e, h_enc["val_loss"], label="Validation Loss", color="#ea580c", marker="s", markersize=4.5, linewidth=2.0)
    ax.axvline(best_ep_e, color="#059669", linestyle="--", linewidth=1.6, label=f"Best Val Loss (Epoch {best_ep_e})")
    ax.set_title("Training & Validation Loss — Simple NN (Saputri Stream)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Label-Smoothed Loss", fontsize=9.5)
    ax.set_ylim(0.35, 1.65)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_training_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12.0, 5.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.09,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        if h >= 1.5:
            ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                    fontsize=9.1, fontweight="bold", color=tc)
            if body:
                ax.text(x + w / 2, y + h / 2 - 0.24, body, ha="center", va="center",
                        fontsize=7.8, color="#334155", linespacing=1.32)
        else:
            ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top",
                    fontsize=8.5, fontweight="bold", color=tc)
            if body:
                ax.text(x + 0.0 + w / 2, y + 0.25, body, ha="center", va="center",
                        fontsize=7.3, color="#334155", linespacing=1.18)

    ax.text(6.2, 5.92,
            "Arsitektur Heterogeneous Deep Learning Ensemble (IndoBERTweet + Multi-Stream Neural Meta-Stacking)",
            ha="center", va="center", fontsize=11.3, fontweight="bold", color="#0f172a")

    # Stage 1: Dual-Track Input & Features
    box(0.20, 1.00, 2.38, 4.35,
        "1. Dual-Track Input\n& Fitur Saputri (2018)",
        "• Split IndoNLU / Dataset.xlsx\n  (3521 Train / 440 Val / 440 Test)\n• Teks Mentah (Utuh Kapital)\n  -> Ortografi & Subword BERT\n• Basic: EW + BoW + FT/WV\n• Lexicon: InSet (9.071) + Vania\n• POS Tag + Token Seq (L=42)",
        "#f1f5f9", "#475569")

    # Stage 2: Heterogeneous Model Pool (5 Boxes representing 8 DL Models)
    base_specs = [
        (4.55, "Pool A1: IndoBERTweet Base & Ortho", "5-Seed .npy (79,70% & 80,18% F1)", "#f3e8ff", "#7c3aed"),
        (3.55, "Pool A2: IndoBERTweet Lex & Focal", "InSet + Focal 5-Seed .npy (78,5–78,9%)", "#ede9fe", "#6d28d9"),
        (2.55, "Pool B1: Simple NN & Deep ResNet", "Saputri Lexical MLP + Highway ResNet", "#dbeafe", "#2563eb"),
        (1.55, "Pool B2: Bi-LSTM Sequence DL", "Bidirectional LSTM + Dual Pooling", "#e0e7ff", "#4f46e5"),
        (0.55, "Pool B3: MH-Attention Encoder", "4-Head Self-Attn + Contextual Gate", "#e0f2fe", "#0284c7"),
    ]
    for y_b, t_b, b_b, fc_b, ec_b in base_specs:
        box(3.05, y_b, 3.05, 0.78, t_b, b_b, fc_b, ec_b)
        ax.annotate("", xy=(3.00, y_b + 0.39), xytext=(2.62, 3.18),
                    arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.2))

    # Stage 3: Calibration & Caruana Selection
    box(6.62, 1.00, 2.55, 4.35,
        "3. Kalibrasi Matriks .npy\n& Caruana Selection",
        "• Penyelarasan Kolom Kelas\n  Matriks .npy (440 × 5)\n• Temperature Scaling (T_m)\n  pada Validasi (Anti-Leakage)\n• Caruana Forward Selection\n  (Linear Prob + Brier/F1)\n• Cegah Weak-Model Dilution",
        "#fef3c7", "#d97706")

    for y_b, _, _, _, _ in base_specs:
        ax.annotate("", xy=(6.57, y_b + 0.39), xytext=(6.15, y_b + 0.39),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))

    # Stage 4: Uncertainty-Gated Context Meta-Stacking
    box(9.68, 1.25, 2.50, 3.85,
        "4. Context Meta-Stacking\n& Prediksi Final",
        "• Uncertainty Gate (Margin < 0,4)\n  Aktifkan Sinyal Saputri pada\n  Sampel Ambigu / Implisit\n• 5-Fold Valid CV Meta-LR\n• Output 5 Kelas Emosi:\n  Macro F1 = 80,29% (Stacking)\n  & 80,39% (4-Cfg BERT Vote)",
        "#d1fae5", "#059669")

    ax.annotate("", xy=(9.62, 3.18), xytext=(9.22, 3.18),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.9))

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_ensemble_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_training_curves()
    make_architecture_diagram()
    print("Generated updated training curves and ensemble architecture diagram in:", FIG_DIR)
