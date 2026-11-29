#!/usr/bin/env python3
"""
Generates 6 Publication-Quality Diagnostic & Comparison Figures (300 DPI)
for the Indonesian Twitter Emotion Ensemble Model Experiment.
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
})


def plot_fig1_overall_progression(res):
    models_order = [
        ("0a_Random_Forest_Paper", "Random Forest\n(Paper Baseline)", "#94a3b8"),
        ("0b_Linear_SVM_Paper", "Linear SVM\n(Paper Baseline)", "#64748b"),
        ("Paper_Reference_Saputri2018_LR", "Logistic Reg.\n(Saputri 2018 Ref)", "#475569"),
        ("0c_Logistic_Regression_Paper", "Logistic Reg.\n(Our Repro)", "#334155"),
        ("1_Simple_NN", "Simple NN\n(Shallow MLP)", "#3b82f6"),
        ("2_Deep_NN", "Deep NN\n(Residual+Highway)", "#2563eb"),
        ("3_Encoder_Model", "Encoder Model\n(MH-Attn + Gate)", "#1d4ed8"),
        ("4a_Ensemble_Hard_Voting", "Ensemble:\nHard Voting", "#14b8a6"),
        ("4b_Ensemble_Soft_Voting_3DL", "Ensemble:\nSoft Voting (3 DL)", "#0d9488"),
        ("4e_Ensemble_Temp_Scaled_Voting", "Ensemble:\nTemp-Scaled Soft", "#0f766e"),
        ("4f_Ensemble_Weighted_Soft_Voting", "Ensemble:\nWeighted Soft", "#059669"),
        ("4g_Ensemble_Context_Stacking_Proposed", "Proposed Ensemble:\nContext Stacking", "#047857"),
    ]

    labels = [m[1] for m in models_order]
    f1s = [res["models"][m[0]]["macro_f1"] * 100 for m in models_order]
    accs = [res["models"][m[0]]["accuracy"] * 100 for m in models_order]
    colors_list = [m[2] for m in models_order]

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    x = np.arange(len(labels))
    w = 0.58
    bars = ax.bar(x, f1s, width=w, color=colors_list, edgecolor="none", alpha=0.93, label="10-Fold Macro F1-Score (%)")
    ax.plot(x, accs, color="#f59e0b", marker="o", linewidth=2.0, markersize=6, label="10-Fold Accuracy (%)")

    # Reference line for Saputri et al. (2018) paper best (69.73%)
    ax.axhline(69.73, color="#dc2626", linestyle="--", linewidth=1.3, label="Saputri et al. (2018) Best Baseline (69.73%)")

    for bar, val in zip(bars, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 0.45,
            f"{val:.2f}%", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#0f172a"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.3, fontweight="bold")
    ax.set_ylim(55, max(f1s) + 5.0)
    ax.set_ylabel("Skor Evaluasi 10-Fold CV (%)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_title(
        "Progresi Performa: Classical ML (Paper) → Base Deep Learning → Ensemble Models (10-Fold CV)",
        fontsize=11.5, fontweight="bold", color="#0f172a", pad=12
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_overall_model_progression.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_diversity_heatmaps(res):
    models = ["RF_Paper", "SVM_Paper", "LR_Paper", "Simple_NN", "Deep_NN", "Encoder_Model"]
    disp_names = ["Random Forest", "Linear SVM", "Logistic Reg", "Simple NN", "Deep NN", "Encoder Model"]

    dis_mat = np.array([[res["diversity_diagnostics"]["disagreement_matrix"][m1][m2] * 100 for m2 in models] for m1 in models])
    corr_mat = np.array([[res["diversity_diagnostics"]["error_correlation_matrix"][m1][m2] for m2 in models] for m1 in models])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    im0 = axes[0].imshow(dis_mat, cmap="YlGnBu", vmin=0, vmax=max(28.0, dis_mat.max()))
    axes[0].set_xticks(range(len(disp_names)))
    axes[0].set_yticks(range(len(disp_names)))
    axes[0].set_xticklabels(disp_names, rotation=30, ha="right", fontsize=8.5, fontweight="bold")
    axes[0].set_yticklabels(disp_names, fontsize=8.5, fontweight="bold")
    axes[0].set_title("A. Pairwise Prediction Disagreement (%)\n(Semakin Tinggi = Semakin Beragam)", fontsize=10, fontweight="bold", pad=10)
    for i in range(len(models)):
        for j in range(len(models)):
            val = dis_mat[i, j]
            c = "white" if val > 16 else "#0f172a"
            axes[0].text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold", color=c)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(corr_mat, cmap="coolwarm", vmin=0.4, vmax=1.0)
    axes[1].set_xticks(range(len(disp_names)))
    axes[1].set_yticks(range(len(disp_names)))
    axes[1].set_xticklabels(disp_names, rotation=30, ha="right", fontsize=8.5, fontweight="bold")
    axes[1].set_yticklabels(disp_names, fontsize=8.5, fontweight="bold")
    axes[1].set_title("B. Pairwise Error Correlation\n(Korelasi Error Rendah = Komplementer)", fontsize=10, fontweight="bold", pad=10)
    for i in range(len(models)):
        for j in range(len(models)):
            val = corr_mat[i, j]
            c = "white" if val > 0.82 or val < 0.55 else "#0f172a"
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color=c)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_model_diversity_and_correlation.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_per_class_f1(res):
    classes = ["anger", "fear", "joy", "love", "sadness"]
    model_specs = [
        ("Paper_Reference_Saputri2018_LR", "Paper Baseline (Saputri 2018)", "#94a3b8"),
        ("1_Simple_NN", "Simple NN (Shallow MLP)", "#60a5fa"),
        ("2_Deep_NN", "Deep NN (Residual+Highway)", "#3b82f6"),
        ("3_Encoder_Model", "Encoder Model (MH-Attention)", "#1d4ed8"),
        ("4g_Ensemble_Context_Stacking_Proposed", "Proposed Ensemble (Context Stacking)", "#059669"),
    ]

    x = np.arange(len(classes))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    for idx, (m_key, m_label, m_col) in enumerate(model_specs):
        vals = [res["models"][m_key]["per_class"][c]["f1"] * 100 for c in classes]
        offset = (idx - 2) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=m_col, alpha=0.92)
        if idx in (0, 4):
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.6,
                    f"{v:.1f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color="#0f172a"
                )

    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in classes], fontsize=9.5, fontweight="bold")
    ax.set_ylim(45, 92)
    ax.set_ylabel("F1-Score per Kelas Emosi (%)", fontsize=10, fontweight="bold")
    ax.set_title("Perbandingan F1-Score per Kelas Emosi: Peningkatan Drastis pada Kelas Minoritas 'Fear' & 'Love'", fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_per_class_f1_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig4_confusion_matrices(res):
    classes_disp = ["anger", "fear", "joy", "love", "sadness"]
    cm_single = np.array(res["models"]["1_Simple_NN"]["confusion_matrix"], dtype=np.float32)
    cm_ens = np.array(res["models"]["4g_Ensemble_Context_Stacking_Proposed"]["confusion_matrix"], dtype=np.float32)

    cm_single_norm = cm_single / cm_single.sum(axis=1, keepdims=True)
    cm_ens_norm = cm_ens / cm_ens.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, cm_n, cm_raw, title in [
        (axes[0], cm_single_norm, cm_single, f"A. Single Model (Simple NN)\nMacro F1 = {res['models']['1_Simple_NN']['macro_f1']*100:.2f}%"),
        (axes[1], cm_ens_norm, cm_ens, f"B. Proposed Context-Stacking Ensemble\nMacro F1 = {res['models']['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}%"),
    ]:
        im = ax.imshow(cm_n, cmap="Blues", vmin=0.0, vmax=0.85)
        ax.set_xticks(range(len(classes_disp)))
        ax.set_yticks(range(len(classes_disp)))
        ax.set_xticklabels(classes_disp, fontsize=9, fontweight="bold")
        ax.set_yticklabels(classes_disp, fontsize=9, fontweight="bold")
        ax.set_xlabel("Predicted Emotion Label", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("True Emotion Label", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        for i in range(len(classes_disp)):
            for j in range(len(classes_disp)):
                val = cm_n[i, j]
                cnt = int(cm_raw[i, j])
                col = "white" if val > 0.45 else "#0f172a"
                ax.text(j, i, f"{val*100:.1f}%\n({cnt})", ha="center", va="center", fontsize=7.6, fontweight="bold", color=col)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_confusion_matrix_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig5_ablation_and_weights(res):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: Subset & Leave-One-Out Ensemble Ablation
    sub_items = list(res["subset_ablation"].items())
    sub_names = [k for k, _ in sub_items]
    sub_f1s = [v["macro_f1"] * 100 for _, v in sub_items]

    y_pos = np.arange(len(sub_names))
    colors_sub = ["#60a5fa" if "Full" not in n else "#0d9488" for n in sub_names]
    colors_sub[-1] = "#047857"

    axes[0].set_facecolor("#f8fafc")
    bars = axes[0].barh(y_pos, sub_f1s, color=colors_sub, height=0.62, alpha=0.92)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sub_names, fontsize=8.3, fontweight="bold")
    axes[0].invert_yaxis()
    min_x = min(sub_f1s) - 1.2
    max_x = max(sub_f1s) + 0.8
    axes[0].set_xlim(min_x, max_x)
    axes[0].set_xlabel("10-Fold Macro F1-Score (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("A. Studi Ablasi Kombinasi Model (Leave-One-Out)", fontsize=10, fontweight="bold", pad=10)
    axes[0].grid(axis="x", linestyle="--", alpha=0.5, color="#cbd5e1")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for b, v in zip(bars, sub_f1s):
        axes[0].text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=8, fontweight="bold")

    # Right panel: Learned Ensemble Weights
    weights_dict = res["ensemble_details"]["mean_learned_weights"]
    w_names = ["LR (Paper)", "SVM (Paper)", "Simple NN", "Deep NN", "Encoder Model"]
    w_keys = ["LR_Paper", "SVM_Paper", "Simple_NN", "Deep_NN", "Encoder_Model"]
    w_vals = [weights_dict[k] * 100 for k in w_keys]

    axes[1].set_facecolor("#f8fafc")
    x_pos = np.arange(len(w_names))
    w_bars = axes[1].bar(x_pos, w_vals, color=["#64748b", "#94a3b8", "#3b82f6", "#2563eb", "#059669"], width=0.55, alpha=0.92)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(w_names, rotation=20, ha="right", fontsize=8.8, fontweight="bold")
    axes[1].set_ylim(0, max(w_vals) + 8)
    axes[1].set_ylabel("Bobot Kontribusi Optimal (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("B. Distribusi Bobot Optimal Weighted Ensemble (10-Fold Avg)", fontsize=10, fontweight="bold", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for b, v in zip(w_bars, w_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_ensemble_subset_ablation_and_weights.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig6_table1_replication(res):
    t1 = res["table1_feature_ablation"]
    fgs = list(t1.keys())
    short_fgs = [
        "EW\n(Baseline)", "BoW", "Word2Vec\nSubspace", "FastText\nSubword",
        "Basic\n(EW+BoW+FT)", "Lexicon\n(VSent+ISent+Emot)", "Ort + POS", "Full Combined\n(Basic+Lex+POS+Ort)"
    ]
    lr_vals = [t1[k]["LR"] * 100 for k in fgs]
    svm_vals = [t1[k]["SVM"] * 100 for k in fgs]
    rf_vals = [t1[k]["RF"] * 100 for k in fgs]

    x = np.arange(len(fgs))
    w = 0.25

    fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    b1 = ax.bar(x - w, lr_vals, w, label="Logistic Regression (LR)", color="#1e40af", alpha=0.92)
    b2 = ax.bar(x, svm_vals, w, label="Support Vector Machine (SVM)", color="#0d9488", alpha=0.92)
    b3 = ax.bar(x + w, rf_vals, w, label="Random Forest (RF - Homogeneous Ensemble)", color="#d97706", alpha=0.92)

    for b, v in zip(b1, lr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short_fgs, fontsize=8.3, fontweight="bold")
    ax.set_ylim(15, 82)
    ax.set_ylabel("10-Fold Macro F1-Score (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Replikasi Tabel I Saputri et al. (2018): Kontribusi Kelompok Fitur pada LR, SVM, dan Random Forest", fontsize=10.8, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_table1_feature_replication.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    with open(RES_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    plot_fig1_overall_progression(res)
    plot_fig2_diversity_heatmaps(res)
    plot_fig3_per_class_f1(res)
    plot_fig4_confusion_matrices(res)
    plot_fig5_ablation_and_weights(res)
    plot_fig6_table1_replication(res)
    print(f"All 6 figures generated in: {FIG_DIR}")


if __name__ == "__main__":
    main()
