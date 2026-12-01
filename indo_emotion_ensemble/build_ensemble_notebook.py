#!/usr/bin/env python3
"""
Builds and executes the complete Jupyter Notebook for the User's Ensemble Model Experiment:
`18_11_2026Ensemble_Model_Indonesian_Twitter_Emotion.ipynb`
"""
import os
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbclient import NotebookClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NB_OUT = os.path.join(os.path.dirname(BASE_DIR), "18_11_2026Ensemble_Model_Indonesian_Twitter_Emotion.ipynb")


def build_notebook():
    nb = new_notebook()
    cells = []

    cells.append(new_markdown_cell(
        "# Eksperimen Heterogeneous Deep Learning Ensemble: Klasifikasi Emosi Twitter Bahasa Indonesia\n"
        "**Mata Kuliah:** Pembelajaran Mesin Mendalam Lanjut (`MIK226419`) — Magister Kecerdasan Artifisial, FMIPA UGM  \n"
        "**Dataset & Acuan Fitur:** *Emotion Classification on Indonesian Twitter Dataset* (Saputri, Mahendra, & Adriani — IALP 2018) / IndoNLU `emot`  \n\n"
        "---\n\n"
        "## Ringkasan Arsitektur & Kontribusi Eksperimen Ensemble\n"
        "1. **Integrasi Lintas Paradigma (`.npy` Probability Pool):**\n"
        "   - **Pool A (Pretrained Domain Transformer — GPU Lokal RTX 3050 FP16):** 4 konfigurasi fusi **IndoBERTweet** (`1_baseline`, `2_ortho`, `3_lexicon`, `4_ortho+lex+focal`) × 5 seed (`42–46`) = **50 matriks `.npy` (`440 × 5`)**.\n"
        "   - **Pool B (Non-Pretrained Multi-Stream Neural — Fitur Saputri 2018):** `Simple NN`, `Deep Residual NN`, `Bi-LSTM Sequence`, dan `Multi-Head Self-Attention Encoder`.\n"
        "2. **Kalibrasi Anti-Dilution & Anti-Leakage (`Valid n=440` → `Test n=440`):**\n"
        "   - Mengatasi fenomena *Weak-Learner Dilution* pada *Equal Soft Voting* (`78,61%`) menggunakan **Temperature Scaling + Caruana Forward Ensemble Selection** dan **Uncertainty-Gated Context Meta-Stacking** (`margin < 0,40`), mencapai **`80,29%` Macro F1 (`80,23%` Accuracy, `ROC-AUC = 0,9552`, `Log-Loss = 0,5919`)** serta **`80,39%` Macro F1** pada *IndoBERTweet 4-Config Soft Voting*.\n"
        "3. **Validasi Ketahanan 10-Fold Stratified CV (`n=4.401`):**\n"
        "   - Replikasi penuh **Tabel I Saputri et al. (2018)** dan evaluasi *10-Fold OOF Ensemble*."
    ))

    cells.append(new_code_cell(
        "import os\n"
        "import json\n"
        "import glob\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n\n"
        "with open('indo_emotion_ensemble/outputs_team_split/team_split_results.json', 'r', encoding='utf-8') as f:\n"
        "    res_team = json.load(f)\n"
        "with open('indo_emotion_ensemble/outputs/ensemble_experimental_results.json', 'r', encoding='utf-8') as f:\n"
        "    res_cv = json.load(f)\n"
        "with open('indo_emotion_ensemble/outputs/ensemble_results_with_indobertweet.json', 'r', encoding='utf-8') as f:\n"
        "    res_cv6 = json.load(f)\n\n"
        "npy_files = sorted(glob.glob('indo_emotion_ensemble/indobertweet_probs/*.npy'))\n"
        "print(f'Total IndoBERTweet .npy matrices verified: {len(npy_files)}')\n"
        "print('Split Info (IndoNLU / Dataset.xlsx):', json.dumps(res_team['split_info'], indent=2))"
    ))

    cells.append(new_markdown_cell(
        "## 1. Arsitektur Heterogeneous Ensemble & Dinamika Konvergensi"
    ))

    cells.append(new_code_cell(
        "display(Image('indo_emotion_ensemble/figures_team_split/fig_team_ensemble_architecture.png'))\n"
        "display(Image('indo_emotion_ensemble/figures_team_split/fig_team_training_curves.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 2. Hasil Evaluasi Utama pada Held-Out Test Set (`n = 440`)\n"
        "Membandingkan *Baseline Klasik (Saputri 2018)*, *Base DL Non-BERT*, *4 Varian IndoBERTweet (`.npy`)*, serta strategi *Ensemble* (*Equal Soft Voting* vs *Caruana Weighted* vs *Context-Aware Meta-Stacking*)."
    ))

    cells.append(new_code_cell(
        "mt = res_team['models_test']\n"
        "rows_t = []\n"
        "for k, v in mt.items():\n"
        "    rows_t.append({\n"
        "        'Model / Strategy': k,\n"
        "        'Accuracy (%)': v['accuracy'] * 100,\n"
        "        'Macro P (%)': v['macro_precision'] * 100,\n"
        "        'Macro R (%)': v['macro_recall'] * 100,\n"
        "        'Macro F1 (%)': v['macro_f1'] * 100,\n"
        "        'ROC-AUC': v.get('roc_auc_ovr', 0.0),\n"
        "        'Log-Loss': v.get('log_loss', 0.0),\n"
        "        'Gain vs Saputri 2018 (%)': (v['macro_f1'] - 0.6973) * 100,\n"
        "    })\n"
        "df_team_res = pd.DataFrame(rows_t).set_index('Model / Strategy')\n"
        "display(df_team_res.round(3))\n"
        "print('Learned Caruana Simplex Weights (Hetero DL Pool):')\n"
        "print(json.dumps({k: round(v, 4) for k, v in res_team['weights_hetero_dl'].items()}, indent=2))\n"
        "print('McNemar Exact Tests vs Proposed Ensemble:')\n"
        "print(json.dumps(res_team['mcnemar_vs_best_ensemble'], indent=2))\n"
        "display(Image('indo_emotion_ensemble/figures_team_split/fig_team_ensemble_comparison.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 3. Evaluasi Per Kelas Emosi (`cinta`, `takut`, `sedih`, `senang`, `marah`) & Confusion Matrix (`n = 440`)"
    ))

    cells.append(new_code_cell(
        "cls_order = ['cinta', 'takut', 'sedih', 'senang', 'marah']\n"
        "sel_models = ['LR_Paper', 'BiLSTM_Seq', 'Encoder_Model', 'IndoBERTweet_1_Baseline', 'IndoBERTweet_2_Ortho', 'IndoBERTweet_3_Lexicon', 'Ensemble_IndoBERTweet_4Config', 'Ensemble_Context_Stacking_DL']\n"
        "p_rows = []\n"
        "for m_k in sel_models:\n"
        "    r = {'Model': m_k}\n"
        "    for c in cls_order:\n"
        "        r[f'{c.upper()} F1 (%)'] = mt[m_k]['per_class'][c]['f1'] * 100\n"
        "    r['MACRO F1 (%)'] = mt[m_k]['macro_f1'] * 100\n"
        "    p_rows.append(r)\n"
        "display(pd.DataFrame(p_rows).set_index('Model').round(2))\n"
        "display(Image('indo_emotion_ensemble/figures_team_split/fig_team_per_class_f1.png'))\n"
        "display(Image('indo_emotion_ensemble/figures_team_split/fig_team_ensemble_confusion_matrix.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 4. Replikasi Tabel I Saputri et al. (2018) & Validasi 10-Fold CV: 5-Model vs 6-Model (`+IndoBERTweet`, `n = 4.401`)"
    ))

    cells.append(new_code_cell(
        "t1_df = pd.DataFrame(res_cv['table1_feature_ablation']).T * 100\n"
        "t1_df.columns = ['Logistic Regression (F1 %)', 'Linear SVM (F1 %)', 'Random Forest (F1 %)']\n"
        "display(t1_df.round(2))\n\n"
        "comp_keys = [\n"
        "    '5_IndoBERTweet', '4a_Ensemble_Hard_Voting', '4c_Ensemble_Soft_Voting_All',\n"
        "    '4d_Ensemble_Rank_Averaging', '4e_Ensemble_Temp_Scaled_Voting',\n"
        "    '4f_Ensemble_Weighted_Soft_Voting', '4g_Ensemble_Context_Stacking_Proposed',\n"
        "    '4h_Ensemble_Caruana_Context_Stacking_6Model'\n"
        "]\n"
        "cv_rows = []\n"
        "for k in comp_keys:\n"
        "    v5 = res_cv['models'].get(k)\n"
        "    v6 = res_cv6['models'][k]\n"
        "    cv_rows.append({\n"
        "        'Strategy (10-Fold CV)': k,\n"
        "        '5-Model F1 (%)': v5['macro_f1'] * 100 if v5 else np.nan,\n"
        "        '6-Model F1 (%)': v6['macro_f1'] * 100,\n"
        "        '6-Model Acc (%)': v6['accuracy'] * 100,\n"
        "        '6-Model ROC-AUC': v6.get('roc_auc_ovr', 0.0),\n"
        "        '6-Model Log-Loss': v6.get('log_loss', 0.0),\n"
        "    })\n"
        "display(pd.DataFrame(cv_rows).set_index('Strategy (10-Fold CV)').round(4))\n"
        "display(Image('indo_emotion_ensemble/figures/fig7_ensemble_5model_vs_6model.png'))\n"
        "display(Image('indo_emotion_ensemble/figures/fig8_confusion_5model_vs_6model.png'))\n"
        "display(Image('indo_emotion_ensemble/figures/fig9_learned_weights_6model.png'))\n"
        "display(Image('indo_emotion_ensemble/figures/fig6_table1_feature_replication.png'))"
    ))

    cells.append(new_markdown_cell(
        "## 5. Analisis Kualitatif: Studi Kasus Tweet Emosi Implisit yang Diselamatkan oleh Ensemble"
    ))

    cells.append(new_code_cell(
        "cs_df = pd.DataFrame(res_cv['case_studies'])\n"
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
