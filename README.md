# Model Deep Learning untuk Klasifikasi Emosi Teks Bahasa Indonesia di Twitter
### Fokus Eksperimen: *Heterogeneous Deep Learning Ensemble (`IndoBERTweet` `.npy` + Multi-Stream Neural Meta-Stacking)*

**Mata Kuliah:** Pembelajaran Mesin Mendalam Lanjut (`MIK226419`)  
**Dosen Pengampu:** Yunita Sari, S.Kom., M.Sc., Ph.D.  
**Program Studi:** Magister Kecerdasan Artifisial, Departemen Ilmu Komputer dan Elektronika, FMIPA — Universitas Gadjah Mada (2026)

**Tim Penyusun:**
- **Frans Alwan Purba** (`25/563545/PPA/07116`)
- **Rafel Romero Hirawanto** (`25/573260/PPA/07216`)
- **Sidikara Hakim** (`25/573720/PPA/07221`)
- **Muhammad Fikry Rizal** (`25/573936/PPA/07229`)

---

## 📌 Gambaran Umum & Objektif Penelitian

Klasifikasi emosi pada unggahan pendek berbahasa Indonesia di platform X/Twitter menghadapi tiga tantangan utama:
1. **Emosi Implisit, Bahasa Informal & Varians Seed:** Banyak tweet mengekspresikan emosi tanpa kata emosi eksplisit—melainkan melalui penggunaan **HURUF KAPITAL (`ALL CAPS`)**, tanda seru berulang (`...!!!`), singkatan gaul, serta sarkasme. Bahkan pada Transformer pralatih tunggal, derau stokastik antar-*seed* mencapai `~2,90` poin F1.
2. **Ketidakseimbangan Kelas (*Class Imbalance*):** Pada dataset acuan **Saputri et al. (IALP 2018)**, kelas minoritas `takut (fear)` dan `cinta (love)` jauh lebih sedikit dibanding `marah (anger)`, `senang (happy)`, dan `sedih (sadness)`—menyebabkan F1 kelas `fear` pada paper acuan hanya mencapai **59,00%** (*recall* 53%).
3. **Kegagalan *Tree Ensemble* & Risiko *Weak-Learner Dilution*:** Satu-satunya metode *ensemble* pada Saputri et al. (2018) adalah **Random Forest** (**63,06%** F1 < **Logistic Regression** **69,73%**), sementara merata-ratakan model lintas kapasitas secara polos (*Equal Soft Voting*) memicu *weak-learner dilution*.

Repositori ini mengimplementasikan dan mengintegrasikan **50 matriks probabilitas `.npy` dari 4 varian fusi `IndoBERTweet` (5 *seed* pada GPU lokal RTX 3050 `FP16`)** bersama **4 model Deep Learning multi-aliran (`Simple NN`, `Deep Residual NN`, `Bi-LSTM`, `MH-Attention Encoder`)** melalui **Caruana Forward Ensemble Selection + Uncertainty-Gated Context Meta-Stacking** yang 100% bebas *data leakage*.

![Arsitektur Heterogeneous Deep Learning Ensemble](indo_emotion_ensemble/figures_team_split/fig_team_ensemble_architecture.png)

---

## 📊 Dataset & Penyelarasan Fitur (Saputri et al., 2018 & IndoNLU)

- **Sumber Dataset:** [`meisaputri21/Indonesian-Twitter-Emotion-Dataset`](https://github.com/meisaputri21/Indonesian-Twitter-Emotion-Dataset) & split resmi IndoNLU EmoT (`Dataset.xlsx` — terverifikasi **100% identik baris demi baris**).
- **Total Sampel Valid:** **4.401 tweet** dalam 5 kelas emosi dasar Shaver (*Cohen's Kappa* = `0,917`):
  - **Split Utama Tim (`Dataset.xlsx` / IndoNLU):** `Train = 3.521` (80%) | `Valid = 440` (10%) | `Test = 440` (10%)
  - **Validasi Ketahanan:** `10-Fold Stratified Cross-Validation` (`seed = 42`, mengikuti protokol asli Saputri et al., 2018).
- **Kelompok Fitur Terstandarisasi:**
  1. **Basic Features:** *Shaver Indonesian Emotion Words List (`EW`)*, *Bag-of-Words (`BoW`)* berbasis *stemming*, serta proyeksi semantik *Word2Vec (`WV`)* dan *FastText Subword (`FT`)*.
  2. **Lexicon Features:** *InSet Sentiment Lexicon* resmi Koto (2017) (`9.071` kata unik dari `inset_positive.tsv` & `inset_negative.tsv`), *Vania's Lexicon*, dan kamus emotikon (`emoticon_dict.json`).
  3. **Additional Features:** Fitur *Orthographic* (dihitung dari teks mentah sebelum *lowercasing*: rasio huruf kapital, kata *ALL-CAPS*, tanda `!` dan `?`, pemanjangan huruf, panjang teks) serta *POS Tag* (kata sifat & negasi).

---

## 🏆 Ringkasan Hasil Eksperimen (`Test Set n = 440` & `10-Fold CV n = 4.401`)

![Progresi Performa Base Models, IndoBERTweet Fusion, & Heterogeneous Ensemble](indo_emotion_ensemble/figures_team_split/fig_team_ensemble_comparison.png)

### 1. Perbandingan Lengkap Base Models, Varian `IndoBERTweet` (`.npy`), & Strategi Ensemble

| Kategori | Model / Strategi Ensemble | Test Acc (`n=440`) | Test Macro P | Test Macro R | **Test Macro F1** | ROC-AUC / LogLoss | **10F CV (5M)** | **10F CV (6M +BERT)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper Ref (2018)** | Logistic Regression *(Saputri et al., 2018)* | — | — | — | — | — | **69,73%** | — |
| **Paper Ref / Repro** | Random Forest *(Homogeneous Tree Ensemble)* | 61,14% | 61,31% | 62,76% | **61,50%** | 0,847 / 1,066 | **64,16%** *(Ref: 63,06%)* | — |
| **Paper Repro** | Logistic Regression *(Saputri Features)* | 70,00% | 71,37% | 70,07% | **70,55%** | 0,902 / 0,860 | **69,74%** | — |
| **DL Non-BERT** | Bi-LSTM *(Sequence DL)* | 66,59% | 67,85% | 67,29% | **67,42%** | 0,886 / 0,926 | — | — |
| **DL Non-BERT** | Deep Residual NN *(3-Block + Highway)* | 67,50% | 69,13% | 67,79% | **68,15%** | 0,897 / 0,877 | **68,48%** | — |
| **DL Non-BERT** | MH-Attention Encoder *(4-Head Attn + Gate)* | 69,77% | 71,19% | 69,89% | **70,38%** | 0,904 / 0,846 | **70,03%** | — |
| **DL Non-BERT** | Simple NN *(Shallow 1-Layer MLP)* | 70,91% | 71,99% | 71,71% | **71,66%** | 0,907 / 0,831 | **71,74%** | — |
| **DL Non-BERT** | Ensemble DL Non-BERT *(Tanpa Transformer)* | 71,14% | 72,22% | 71,37% | **71,57%** | 0,908 / 0,829 | **72,66%** *(Hybrid: **72,80%**)* | — |
| **IndoBERTweet (`.npy`)** | `1_baseline` *(Single-Seed: 78,09 ± 0,77%)* / OOF | 79,55% | 79,98% | 79,54% | **79,70%** | 0,954 / 0,609 | — | **79,99%** *(LogLoss 0,769)* |
| **IndoBERTweet (`.npy`)** | `2_ortho` *(Single-Seed: 78,62 ± 0,66%)* → 5-Seed | 80,00% | 80,55% | 79,94% | **80,18%** | 0,954 / 0,638 | — | — |
| **IndoBERTweet (`.npy`)** | `3_lexicon` *(Single-Seed: 77,90 ± 0,82%)* → 5-Seed | 78,18% | 79,19% | 78,13% | **78,53%** | 0,953 / 0,614 | — | — |
| **IndoBERTweet (`.npy`)** | `4_ortho+lex+focal` *(Single-Seed: 78,11 ± 0,67%)* → 5-Seed | 78,64% | 79,30% | 78,66% | **78,91%** | 0,950 / 0,609 | — | — |
| **Ensemble Pool** | **IndoBERTweet 4-Config Soft Voting** | **80,23%** | **80,82%** | **80,11%** | **80,39%** *(+10,66%)* | 0,954 / 0,602 | — | — |
| **Hetero DL Pool** | Equal Soft Voting *(Cross-Paradigm)* | 78,64% | 79,23% | 78,24% | **78,61%** | 0,950 / 0,625 | **71,26%** | **75,86%** *(Hybrid)* |
| **Hetero DL Pool** | Caruana / Weighted Soft Blending | **80,23%** | 80,64% | **79,98%** | **80,24%** | **0,955 / 0,592** | **72,56%** | **79,99%** *(AUC 0,952)* |
| **Proposed** | **Context-Aware Meta-Stacking** | **80,23%** | **80,78%** | **79,98%** | **80,29%** *(+10,56%)* | **0,955 / 0,592** | **72,66%** | **80,03%** *(Caruana: **80,16%**, Loss **0,582**)* |

> **Uji Signifikansi & Kalibrasi:** Pada `Test Set (n=440)`, `Context-Aware Meta-Stacking` unggul signifikan atas `LR_Paper` ($p = 1{,}41 \times 10^{-6}$), `Encoder_Model` ($p = 9{,}20 \times 10^{-7}$), serta `IndoBERTweet_3_Lexicon` ($p = 0{,}0490 < 0{,}05$), dengan *Oracle Upper Bound* **`89,32%`** (`Hetero DL`) / **`90,00%`** (`Hybrid`). Pada `10-Fold Stratified CV (n=4.401)`, integrasi `oof_IndoBERTweet.npy` memangkas *Log-Loss* sebesar **24,2%** (`0,7685 → 0,5824`) dan menaikkan `ROC-AUC` (`0,9441 → 0,9524`).

### 2. Evaluasi Per Kelas Emosi (`Test Set n = 440`)

![Perbandingan F1-Score per Kelas Emosi](indo_emotion_ensemble/figures_team_split/fig_team_per_class_f1.png)

| Kelas Emosi (`Support`) | Saputri et al. (2018) F1 | Bi-LSTM (Bab IV.A) F1 | MH-Attn Encoder F1 | IndoBERTweet + Lexicon F1 | **Proposed Meta-Stacking (P / R / F1)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cinta / Love** (`n=64`) | 69,00% | 78,00% | 74,80% | 79,07% | 78,8% / 81,3% / **80,00%** *(+11,00% vs Paper)* |
| **Takut / Fear** (`n=65`) | 59,00% | 61,00% | 75,20% | 81,67% | 87,7% / 76,9% / **81,97%** *(+22,97% vs Paper)* |
| **Sedih / Sadness** (`n=100`) | 80,00% | 54,00% | 61,62% | 71,43% | 72,6% / 77,0% / **74,76%** *(+20,76% vs Bi-LSTM)* |
| **Senang / Happy** (`n=101`) | 69,00% | 70,00% | 67,68% | 79,02% | 80,2% / 80,2% / **80,20%** *(+11,20% vs Paper)* |
| **Marah / Anger** (`n=110`) | 70,00% | 73,00% | 72,58% | 81,48% | 84,5% / 84,5% / **84,55%** *(+14,55% vs Paper)* |

---

## 🤝 Standar Matriks Probabilitas `.npy` (Terintegrasi Penuh)

Seluruh **50 file `.npy`** hasil pelatihan `IndoBERTweet` lokal tersimpan di `indo_emotion_ensemble/indobertweet_probs/` dengan spesifikasi:
- **Dimensi & Tipe:** `(440, 5)`, `float32` (distribusi probabilitas *softmax*, jumlah tiap baris = `1.0`).
- **Urutan Kolom Kelas `indobertweet_probs/`:** `["anger", "fear", "happy", "love", "sadness"]` (`0..4`), dipetakan otomatis secara presisi di `integrate_indobertweet_ensemble.py` ke urutan evaluasi tim `["love", "fear", "sadness", "happy", "anger"]` (`[3, 1, 4, 2, 0]`).
- **Berkas Konsolidasi 5-Seed:** `prob_val_1_baseline.npy` s/d `prob_val_4_ortho+lex+focal.npy` (`valid_preprocess.csv`) dan `prob_test_1_baseline.npy` s/d `prob_test_4_ortho+lex+focal.npy` (`test_preprocess.csv`).

---

## 📁 Struktur Repositori

```text
├── 18_11_2026_Report Deep Learning - Proposal.docx            # Laporan Proposal Tim (BAB I - III & Referensi)
├── 18_11_2026_Report Deep Learning - Final Results.docx       # Laporan Hasil Akhir Tim (BAB IV - V, Terupdate 80,29% / 80,39%)
├── Presentasi_Final_Project_Deep_Learning_Ensemble.pptx       # Slide Presentasi Final Project (12 Slide 16:9 + Speaker Notes)
├── 18_11_2026_Laporan_Eksperimen_Ensemble_Indonesian_Twitter_Emotion.pdf  # Laporan Teknis Mandiri Eksperimen Ensemble
├── 18_11_2026Ensemble_Model_Indonesian_Twitter_Emotion.ipynb  # Jupyter Notebook Eksperimen Ensemble (Executed)
├── 18_11_2026_Final Project Scripts.ipynb                     # Notebook Eksperimen Bi-LSTM (Frozen IndoBERT)
├── Dataset.xlsx                                               # Dataset Resmi (Sheet: Original, Train, Valid, Test)
├── emoticon_dict.json                                         # Kamus Pemetaan Emotikon
├── Journal - Emotion_Classification_on_Indonesian_Twitter_Dataset.pdf # Paper Acuan (Saputri et al., IALP 2018)
└── indo_emotion_ensemble/
    ├── features_saputri2018.py                                # Modul ekstraksi fitur identik Saputri et al. (2018)
    ├── run_indobertweet_local.py                              # Pelatihan GPU lokal (FP16) 4 konfig IndoBERTweet × 5 seed -> .npy
    ├── integrate_indobertweet_ensemble.py                     # Integrasi .npy (Test n=440) + Caruana Selection + Context Meta-Stacking
    ├── update_ensemble_10fold_with_indobertweet.py            # Integrasi oof_IndoBERTweet.npy (10-Fold CV n=4401) & grafik fig7-fig9
    ├── run_team_split_ensemble.py                             # Pipeline model dasar non-pralatih pada split resmi
    ├── run_ensemble_experiments.py                            # Pipeline eksperimen 10-Fold Stratified CV (n=4401)
    ├── generate_team_curves_and_arch.py                       # Generator diagram arsitektur & kurva training/validasi (300 DPI)
    ├── update_docx_reports.py                                 # Skrip pembaruan otomatis laporan Proposal & Final Results (.docx)
    ├── build_ensemble_report_pdf.py                           # Skrip generator laporan mandiri (.pdf)
    ├── build_ensemble_notebook.py                             # Skrip generator & eksekutor Jupyter Notebook (.ipynb)
    ├── build_presentation_pptx.py                             # Skrip generator slide presentasi PowerPoint (.pptx)
    ├── indobertweet_probs/                                    # 50 matriks probabilitas .npy IndoBERTweet (per-seed & 5-seed avg)
    ├── oof_predictions_team_split/ & oof_predictions/         # Cache probabilitas .npy model pendamping & OOF 10-Fold (+oof_IndoBERTweet.npy)
    ├── outputs_team_split/ & outputs/                         # Log metrik lengkap dalam format JSON (termasuk ensemble_results_with_indobertweet.json)
    └── figures_team_split/ & figures/                         # Seluruh visualisasi beresolusi tinggi (300 DPI)
```

---

## ⚙️ Cara Menjalankan Ulang Eksperimen di Lokal (GPU NVIDIA CUDA)

```bash
# 1. Instalasi dependensi (termasuk PyTorch CUDA & HuggingFace Transformers)
pip install "torch==2.5.1+cu118" --index-url https://download.pytorch.org/whl/cu118
pip install "transformers==4.49.0" numpy pandas scipy scikit-learn tensorflow matplotlib openpyxl python-docx python-pptx reportlab nbformat nbclient

# 2. Melatih 4 konfigurasi IndoBERTweet × 5 seed di GPU lokal & mengekspor 50 file .npy
python indo_emotion_ensemble/run_indobertweet_local.py

# 3. Menggabungkan seluruh matriks .npy pada Test Set (n=440) & 10-Fold CV (n=4.401)
python indo_emotion_ensemble/integrate_indobertweet_ensemble.py
python indo_emotion_ensemble/update_ensemble_10fold_with_indobertweet.py

# 4. Memperbarui grafik arsitektur, laporan (.docx & .pdf), notebook (.ipynb), dan slide (.pptx)
python indo_emotion_ensemble/generate_team_curves_and_arch.py
python indo_emotion_ensemble/update_docx_reports.py
python indo_emotion_ensemble/build_ensemble_report_pdf.py
python indo_emotion_ensemble/build_ensemble_notebook.py
python indo_emotion_ensemble/build_presentation_pptx.py
```

---

## 📚 Referensi Utama

- Saputri, M. S., Mahendra, R., & Adriani, M. (2018). *Emotion Classification on Indonesian Twitter Dataset*. Proceedings of the 2018 International Conference on Asian Language Processing (IALP), pp. 90–95.
- Koto, F. (2017). *InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs*. IALP 2017, pp. 391–394.
- Koto, F., Lau, J. H., & Baldwin, T. (2021). *IndoBERTweet: A Pretrained Language Model for Indonesian Twitter with Effective Domain-Specific Vocabulary Initialization*. EMNLP 2021, pp. 10660–10668.
- Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). *Ensemble Selection from Libraries of Models*. ICML 2004, pp. 18–25.
- Dietterich, T. G. (2000). *Ensemble Methods in Machine Learning*. Multiple Classifier Systems (MCS 2000), LNCS 1857, pp. 1–15.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017, pp. 1321–1330.
- Wolpert, D. H. (1992). *Stacked Generalization*. Neural Networks, 5(2), pp. 241–259.
