#!/usr/bin/env python3
"""
Builds and executes the complete Jupyter Notebook for the User's Ensemble Model Experiment:
`Ensemble_Model_Indonesian_Twitter_Emotion.ipynb`
"""
import os
import json
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbclient import NotebookClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NB_OUT = os.path.join(os.path.dirname(BASE_DIR), "Ensemble_Model_Indonesian_Twitter_Emotion.ipynb")


def build_notebook():
    nb = new_notebook()
    cells = []

    cells.append(new_markdown_cell(
        "# Eksperimen Ensemble Model: Klasifikasi Emosi Twitter Bahasa Indonesia\n"
        "**Dataset & Acuan Fitur:** *Emotion Classification on Indonesian Twitter Dataset* (Saputri, Mahendra, & Adriani — IALP 2018)  \n"
        "**Sumber Data:** `https://github.com/meisaputri21/Indonesian-Twitter-Emotion-Dataset` (4.401 Tweet, 5 Kelas Emosi: `anger`, `fear`, `joy`/`happy`, `love`, `sadness`)\n\n"
        "---\n\n"
        "## Ringkasan Metodologi Bagian Eksperimen Ensemble\n"
        "1. **Penyelarasan Fitur & Protokol Evaluasi (Setara Paper):**\n"
        "   - Seluruh model menggunakan kelompok fitur yang disamakan dengan **Tabel I Saputri et al. (2018)**: `Basic (EW + BoW + FastText/Word2Vec)` + `Lexicon (Vania + InSet + Emoticon)` + `POS Tag` + `Orthographic`.\n"
        "   - Evaluasi menggunakan **10-Fold Stratified Cross-Validation (`seed=42`)** yang identik di seluruh model, menghasilkan matriks probabilitas **Out-of-Fold (OOF)** berukuran `(4401, 5)`.\n"
        "2. **Tiga Tingkatan Base Deep Learning Models:**\n"
        "   - **Model 1 (`Simple NN`):** Shallow 1-Hidden-Layer MLP (`GELU` + `Dropout`).\n"
        "   - **Model 2 (`Deep NN`):** 3-Block Deep Residual & Highway MLP dengan `LayerNormalization` dan *Class-Balanced Weighting*.\n"
        "   - **Model 3 (`Encoder Model`):** Dual-Stream *Multi-Head Self-Attention Transformer Encoder* + *Contextual Gate Fusion* dengan fitur paper.\n"
        "3. **Enam Strategi Ensemble yang Diuji (Nested 10-Fold OOF Tanpa Data Leakage):**\n"
        "   - `Hard Voting` (Majority Vote)\n"
        "   - `Soft Voting` (Equal Probability Averaging — 3 DL Models & Full Hybrid Pool)\n"
        "   - `Rank Averaging Ensemble` (Non-Parametric Percentile Rank Fusion)\n"
        "   - `Temperature-Scaled Soft Voting` (Logit Calibration per Fold)\n"
        "   - `Optimized Weighted Soft Voting` (Simplex Dirichlet/Grid Optimization)\n"
        "   - **Proposed `Context-Aware Meta-Stacking Ensemble`:** Menggabungkan probabilitas terkalibrasi, fitur ketidakpastian prediksi (*entropy* & *margin*), serta sinyal ortografi/leksikon kunci dengan *Class-Prior Threshold Calibration*."
    ))

    cells.append(new_code_cell(
        "import os\n"
        "import json\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import Image, display\n\n"
        "RES_PATH = 'indo_emotion_ensemble/outputs/ensemble_experimental_results.json'\n"
        "with open(RES_PATH, 'r', encoding='utf-8') as f:\n"
        "    res = json.load(f)\n\n"
        "print('Dataset Summary:', json.dumps(res['dataset_summary'], indent=2))"
    ))

    cells.append(new_markdown_cell(
        "## 1. Replikasi Tabel I Paper Acuan (Saputri et al., 2018)\n"
        "Memverifikasi kontribusi masing-masing kelompok fitur (`EW`, `BoW`, `WV`, `FT`, `Basic`, `Lex`, `Ort+POS`, dan `Full Combined`) pada `Logistic Regression`, `Linear SVM`, dan `Random Forest`."
    ))

    cells.append(new_code_cell(
        "t1_df = pd.DataFrame(res['table1_feature_ablation']).T * 100\n"
        "t1_df.columns = ['Logistic Regression (F1 %)', 'Linear SVM (F1 %)', 'Random Forest (F1 %)']\n"
        "display(t1_df.round(2))\n"
        "display(Image('indo_emotion_ensemble/figures/fig6_table1_feature_replication.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 2. Audit Keragaman Model (*Model Diversity & Error Correlation*)\n"
        "Syarat utama agar *Ensemble Model* mampu melampaui model tunggal adalah adanya **keragaman prediksi (*disagreement*)** dan **korelasi kesalahan (*error correlation*) yang rendah** antar-model dasar."
    ))

    cells.append(new_code_cell(
        "div = res['diversity_diagnostics']\n"
        "print(f\"Oracle Upper Bound (3 DL Models): {div['oracle_dl_upper_bound']*100:.2f}%\")\n"
        "print(f\"Oracle Upper Bound (Full Hybrid Pool): {div['oracle_hybrid_upper_bound']*100:.2f}%\\n\")\n\n"
        "dis_df = pd.DataFrame(div['disagreement_matrix']) * 100\n"
        "print('=== Pairwise Prediction Disagreement (%) ===')\n"
        "display(dis_df.round(2))\n\n"
        "corr_df = pd.DataFrame(div['error_correlation_matrix'])\n"
        "print('=== Pairwise Error Correlation ===')\n"
        "display(corr_df.round(3))\n"
        "display(Image('indo_emotion_ensemble/figures/fig2_model_diversity_and_correlation.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 3. Perbandingan Utama: Paper Baselines vs. Base DL Models vs. Ensemble Strategies"
    ))

    cells.append(new_code_cell(
        "rows = []\n"
        "for k, v in res['models'].items():\n"
        "    rows.append({\n"
        "        'Model / Strategy': k,\n"
        "        'Macro Precision (%)': v['macro_precision'] * 100,\n"
        "        'Macro Recall (%)': v['macro_recall'] * 100,\n"
        "        'Macro F1-Score (%)': v['macro_f1'] * 100,\n"
        "        'Accuracy (%)': v['accuracy'] * 100,\n"
        "        'Gain vs Saputri 2018 Best (%)': (v['macro_f1'] - 0.6973) * 100,\n"
        "    })\n"
        "summary_df = pd.DataFrame(rows).set_index('Model / Strategy')\n"
        "display(summary_df.round(2))\n"
        "display(Image('indo_emotion_ensemble/figures/fig1_overall_model_progression.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 4. Evaluasi Per Kelas Emosi (`love`, `joy`, `anger`, `sadness`, `fear`) & Confusion Matrix\n"
        "Membandingkan performa tiap kelas emosi terhadap **Tabel II Saputri et al. (2018)**, khususnya perbaikan pada kelas minoritas **`fear`** (yang di paper asli hanya mencapai 59% F1) dan reduksi kesalahan antara **`anger`** dan **`joy`**."
    ))

    cells.append(new_code_cell(
        "classes = ['love', 'joy', 'anger', 'sadness', 'fear']\n"
        "compare_keys = [\n"
        "    'Paper_Reference_Saputri2018_LR',\n"
        "    '0c_Logistic_Regression_Paper',\n"
        "    '1_Simple_NN',\n"
        "    '2_Deep_NN',\n"
        "    '3_Encoder_Model',\n"
        "    '4f_Ensemble_Weighted_Soft_Voting',\n"
        "    '4g_Ensemble_Context_Stacking_Proposed'\n"
        "]\n"
        "per_cls_rows = []\n"
        "for k in compare_keys:\n"
        "    row = {'Model': k}\n"
        "    for c in classes:\n"
        "        row[f'{c.upper()} F1 (%)'] = res['models'][k]['per_class'][c]['f1'] * 100\n"
        "    row['MACRO F1 (%)'] = res['models'][k]['macro_f1'] * 100\n"
        "    per_cls_rows.append(row)\n"
        "display(pd.DataFrame(per_cls_rows).set_index('Model').round(2))\n"
        "display(Image('indo_emotion_ensemble/figures/fig3_per_class_f1_comparison.png'))\n"
        "display(Image('indo_emotion_ensemble/figures/fig4_confusion_matrix_comparison.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 5. Studi Ablasi Kombinasi Ensemble (*Leave-One-Out*) & Bobot Optimal Model"
    ))

    cells.append(new_code_cell(
        "ab_rows = []\n"
        "for k, v in res['subset_ablation'].items():\n"
        "    ab_rows.append({\n"
        "        'Ensemble Subset Configuration': k,\n"
        "        'Macro F1 (%)': v['macro_f1'] * 100,\n"
        "        'Accuracy (%)': v['accuracy'] * 100,\n"
        "        'ROC-AUC OvR': v.get('roc_auc_ovr', 0.0),\n"
        "    })\n"
        "display(pd.DataFrame(ab_rows).set_index('Ensemble Subset Configuration').round(3))\n"
        "print('Learned Optimal Ensemble Weights:', json.dumps(res['ensemble_details']['mean_learned_weights'], indent=2))\n"
        "display(Image('indo_emotion_ensemble/figures/fig5_ensemble_subset_ablation_and_weights.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 6. Analisis Kualitatif: Studi Kasus Tweet yang Diselamatkan oleh Ensemble"
    ))

    cells.append(new_code_cell(
        "cs_df = pd.DataFrame(res['case_studies'])\n"
        "display(cs_df[['tweet_id', 'true_emotion', 'SimpleNN_pred', 'DeepNN_pred', 'Encoder_pred', 'Ensemble_pred', 'Ensemble_confidence', 'tweet']].head(10))"
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }

    with open(NB_OUT, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(BASE_DIR)}})
    client.execute()
    with open(NB_OUT, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Executed notebook saved to: {NB_OUT}")


if __name__ == "__main__":
    build_notebook()
