#!/usr/bin/env python3
"""
Generate clean Training/Validation Accuracy & Loss curves (from exact `team_split_results.json`)
and the Ensemble Method Architecture Diagram for Proposal & Final Results DOCX reports.
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_PATH = os.path.join(BASE_DIR, "outputs_team_split", "team_split_results.json")
FIG_DIR = os.path.join(BASE_DIR, "figures_team_split")
os.makedirs(FIG_DIR, exist_ok=True)


def make_training_curves(res):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=300)
    fig.patch.set_facecolor("white")

    specs = [
        (0, "Simple_NN", "Simple NN (Shallow MLP)"),
        (1, "Encoder_Model", "Multi-Head Attention Encoder"),
    ]
    for row_idx, m_key, m_title in specs:
        h = res["histories"][m_key]
        ep = range(1, len(h["loss"]) + 1)
        best_ep = int(np.argmin(h["val_loss"])) + 1

        # Accuracy
        ax_acc = axes[row_idx, 0]
        ax_acc.plot(ep, h["accuracy"], label="Training Accuracy", color="#1f77b4", marker="o", markersize=4.5, linewidth=2)
        ax_acc.plot(ep, h["val_accuracy"], label="Validation Accuracy", color="#ff7f0e", marker="o", markersize=4.5, linewidth=2)
        ax_acc.axvline(best_ep, color="green", linestyle="--", linewidth=1.5, label=f"Best Epoch ({best_ep})")
        ax_acc.set_title(f"Training & Validation Accuracy - {m_title}", fontsize=10.5, fontweight="bold")
        ax_acc.set_xlabel("Epoch", fontsize=9.5)
        ax_acc.set_ylabel("Accuracy", fontsize=9.5)
        ax_acc.set_ylim(0.35, 1.02)
        ax_acc.grid(True, linestyle="--", alpha=0.45)
        ax_acc.legend(loc="lower right", fontsize=8.5)

        # Loss
        ax_loss = axes[row_idx, 1]
        ax_loss.plot(ep, h["loss"], label="Training Loss", color="#1f77b4", marker="o", markersize=4.5, linewidth=2)
        ax_loss.plot(ep, h["val_loss"], label="Validation Loss", color="#ff7f0e", marker="o", markersize=4.5, linewidth=2)
        ax_loss.axvline(best_ep, color="green", linestyle="--", linewidth=1.5, label=f"Best Epoch ({best_ep})")
        ax_loss.set_title(f"Training & Validation Loss - {m_title}", fontsize=10.5, fontweight="bold")
        ax_loss.set_xlabel("Epoch", fontsize=9.5)
        ax_loss.set_ylabel("Loss", fontsize=9.5)
        ax_loss.set_ylim(0.3, 1.65)
        ax_loss.grid(True, linestyle="--", alpha=0.45)
        ax_loss.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_training_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc="#0f172a"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.15",
                           facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        if h >= 1.5:
            ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top",
                    fontsize=9.2, fontweight="bold", color=tc)
            if body:
                ax.text(x + w / 2, y + h / 2 - 0.25, body, ha="center", va="center",
                        fontsize=8.0, color="#334155", linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
                    fontsize=8.8, fontweight="bold", color=tc)
            if body:
                ax.text(x + w / 2, y + 0.26, body, ha="center", va="center",
                        fontsize=7.6, color="#334155", linespacing=1.22)

    ax.text(6.0, 5.75, "Arsitektur Deep Learning Ensemble Method (Context-Aware Meta-Stacking)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#0f172a")

    # Stage 1: Input & Features
    box(0.25, 1.15, 2.35, 3.85,
        "1. Input & Fitur\n(Setara Saputri 2018)",
        "• Dataset.xlsx (3521/440/440)\n• Basic: EW + BoW + FT/WV\n• Lex: InSet + Vania + Emot\n• Tambahan: Ort + POS\n• Sequence Token IDs (L=42)",
        "#f1f5f9", "#475569")

    # Stage 2: Diverse Base Models
    base_specs = [
        (4.20, "Base DL 1: Simple NN", "Shallow 1-Layer MLP (96, GELU)\nStrong Lexical Boundary", "#dbeafe", "#2563eb"),
        (3.05, "Base DL 2: Deep Residual NN", "3-Block ResNet + Highway\nClass-Weighted Training", "#dbeafe", "#2563eb"),
        (1.90, "Base DL 3: Bi-LSTM", "Bidirectional LSTM + Pool\nSequential Context", "#e0e7ff", "#4f46e5"),
        (0.75, "Base DL 4: Encoder Model", "4-Head Self-Attention +\nContextual Feature Gate", "#ede9fe", "#7c3aed"),
    ]
    for y_b, t_b, b_b, fc_b, ec_b in base_specs:
        box(3.15, y_b, 2.80, 0.92, t_b, b_b, fc_b, ec_b)
        ax.annotate("", xy=(3.10, y_b + 0.46), xytext=(2.65, 3.08),
                    arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.2))

    # Stage 3: OOF & Calibration
    box(6.50, 1.15, 2.40, 3.85,
        "3. Out-of-Fold (OOF)\n& Kalibrasi Probabilitas",
        "• 5-Fold OOF pada Train\n  (Anti-Data Leakage)\n• Temperature Scaling (T)\n• Uncertainty Features:\n  Entropy, Margin, Std-Dev\n• Simplex Weight Search",
        "#fef3c7", "#d97706")

    for y_b, _, _, _, _ in base_specs:
        ax.annotate("", xy=(6.45, y_b + 0.46), xytext=(6.00, y_b + 0.46),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))

    # Stage 4: Context-Aware Meta-Stacking
    box(9.45, 1.45, 2.30, 3.25,
        "4. Meta-Learner &\nPrediksi Final",
        "• Context-Aware Stacking\n  (OOF Log-Odds +\n   Sinyal Ortografi/InSet)\n• + Weighted Log-Odds\n• Output 5 Kelas Emosi:\n  cinta, takut, sedih,\n  senang, marah",
        "#d1fae5", "#059669")

    ax.annotate("", xy=(9.40, 3.08), xytext=(8.95, 3.08),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8))

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_ensemble_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    with open(RES_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    make_training_curves(res)
    make_architecture_diagram()
    print("Generated training curves and ensemble architecture diagram in:", FIG_DIR)
