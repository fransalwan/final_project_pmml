# Model Deep Learning untuk Klasifikasi Emosi Teks Bahasa Indonesia di Twitter
### Fokus Eksperimen: *Heterogeneous Deep Learning Ensemble & Context-Aware Meta-Stacking*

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
1. **Emosi Implisit & Bahasa Informal:** Banyak tweet mengekspresikan emosi tanpa kata emosi eksplisit—melainkan melalui penggunaan **HURUF KAPITAL (`ALL CAPS`)**, tanda seru berulang (`...!!!`), pemanjangan huruf, singkatan gaul, serta sarkasme.
2. **Ketidakseimbangan Kelas (*Class Imbalance*):** Pada dataset acuan **Saputri et al. (IALP 2018)**, kelas minoritas `takut (fear)` dan `cinta (love)` jauh lebih sedikit dibanding `marah (anger)`, `senang (happy)`, dan `sedih (sadness)`—menyebabkan F1 kelas `fear` pada paper acuan hanya mencapai **59,00%** (*recall* 53%).
3. **Kegagalan *Homogeneous Tree Ensemble* di Paper Acuan:** Satu-satunya metode *ensemble* pada Saputri et al. (2018) adalah **Random Forest**, yang justru memperoleh Macro F1 lebih rendah (**63,06%**) dibanding model linear tunggal **Logistic Regression** (**69,73%**) akibat fitur teks berdimensi tinggi dan *sparse*.

Repositori ini mengimplementasikan dan mengevaluasi arsitektur **Deep Learning** serta **Heterogeneous Deep Learning Ensemble (`Context-Aware Meta-Stacking`)** dengan menyelaraskan seluruh kelompok fitur dari paper acuan secara *apple-to-apple* untuk menjawab empat rumusan masalah (`RQ1`–`RQ4`).

![Arsitektur Deep Learning Ensemble Method](indo_emotion_ensemble/figures_team_split/fig_team_ensemble_architecture.png)

---

## 📊 Dataset & Penyelarasan Fitur (Saputri et al., 2018)

- **Sumber Dataset:** [`meisaputri21/Indonesian-Twitter-Emotion-Dataset`](https://github.com/meisaputri21/Indonesian-Twitter-Emotion-Dataset) & split resmi IndoNLU EmoT (`Dataset.xlsx`).
- **Total Sampel Valid:** **4.401 tweet** dalam 5 kelas emosi dasar Shaver (*Cohen's Kappa* = `0,917`):
  - **Split Utama Tim (`Dataset.xlsx` / IndoNLU):** `Train = 3.521` (80%) | `Valid = 440` (10%) | `Test = 440` (10%)
  - **Validasi Ketahanan:** `10-Fold Stratified Cross-Validation` (`seed = 42`, mengikuti protokol evaluasi asli Saputri et al., 2018).
- **Kelompok Fitur Terstandarisasi:**
  1. **Basic Features:** *Shaver Indonesian Emotion Words List (`EW`)*, *Bag-of-Words (`BoW`)* berbasis *stemming*, serta proyeksi semantik *Word2Vec (`WV`)* dan *FastText Subword (`FT`)*.
  2. **Lexicon Features:** *InSet Sentiment Lexicon* resmi Koto (2017) (`3.609` kata positif & `6.609` kata negatif), *Vania's Lexicon*, dan kamus emotikon (`emoticon_dict.json`).
  3. **Additional Features:** Fitur *Orthographic* (dihitung dari teks mentah sebelum *lowercasing*: rasio huruf kapital, kata *ALL-CAPS*, tanda `!` dan `?`, pemanjangan huruf, panjang teks) serta *POS Tag* (kata sifat & negasi).

---

## 🏆 Ringkasan Hasil Eksperimen

![Perbandingan Base Models vs Variasi Ensemble pada Test Set](indo_emotion_ensemble/figures_team_split/fig_team_ensemble_comparison.png)

### 1. Perbandingan Model Dasar vs. Strategi Ensemble (`Test Set n=440` & `10-Fold CV n=4.401`)

| Kategori | Model / Strategi Ensemble | Test Acc (`n=440`) | Test Macro P | Test Macro R | **Test Macro F1** | ROC-AUC / LogLoss | **10-Fold CV F1** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper Ref (2018)** | Logistic Regression *(Saputri et al., 2018)* | — | — | — | — | — | **69,73%** |
| **Paper Ref / Repro** | Random Forest *(Homogeneous Tree Ensemble)* | 61,82% | 62,81% | 63,38% | **62,20%** | 0,845 / 1,075 | **64,16%** *(Ref: 63,06%)* |
| **Base DL (Tim)** | Bi-LSTM *(Frozen IndoBERT — Bab IV.A)* | 67,27% | 69,00% | 67,00% | **67,20%** | — | — |
| **Base DL Pool** | Bi-LSTM *(Sequence DL)* | 64,55% | 65,85% | 65,22% | **65,49%** | 0,873 / 0,962 | — |
| **Base DL Pool** | Deep Residual NN *(3-Block + Highway)* | 67,05% | 68,01% | 68,05% | **67,87%** | 0,893 / 0,891 | **68,48%** |
| **Base DL Pool** | Encoder Model *(4-Head Self-Attention + Gate)* | 68,64% | 69,44% | 69,36% | **69,31%** | 0,903 / 0,851 | **70,03%** |
| **Base DL Pool** | Simple NN *(Shallow 1-Layer MLP)* | 70,23% | 71,48% | 70,89% | **70,99%** | 0,909 / 0,822 | **71,74%** |
| **Ensemble 1** | Hard Voting *(Majority Vote)* | 68,64% | 69,53% | 69,50% | **69,35%** | 0,903 / 1,621 | **72,43%** |
| **Ensemble 2** | Soft Voting *(Equal Probability Average)* | 68,41% | 69,12% | 69,17% | **68,99%** | 0,906 / 0,846 | **71,26%** |
| **Ensemble 3** | Optimized Weighted Soft Voting *(Simplex)* | 69,55% | 70,15% | 70,02% | **69,95%** | 0,907 / 0,835 | **72,56%** |
| **Ensemble 4** | Hybrid Soft / Temp-Scaled Voting | 70,00% | 71,03% | 70,36% | **70,59%** | 0,909 / 0,832 | **72,80%** *(+3,07%)* |
| **Proposed** | **Context-Aware Meta-Stacking Ensemble** | **70,45%** | **71,51%** | **70,73%** | **71,00%** | **0,910 / 0,821** | **72,66%** *(+2,93%)* |

### 2. Evaluasi Per Kelas Emosi (`Test Set n=440`)

| Kelas Emosi (`Support`) | Saputri et al. (2018) F1 | Bi-LSTM (Bab IV.A) F1 | Simple NN F1 | Encoder Model F1 | **Proposed Meta-Stacking (P / R / F1)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cinta / Love** (`n=64`) | 69,00% | 78,00% | 78,20% | 74,07% | 72,7% / 75,0% / **73,85%** |
| **Takut / Fear** (`n=65`) | 59,00% | 61,00% | 76,03% | 74,19% | 82,5% / 72,3% / **77,05%** *(+18,05% vs Paper)* |
| **Sedih / Sadness** (`n=100`) | 80,00% | 54,00% | 59,69% | 57,71% | 60,8% / 59,0% / **59,90%** *(+5,90% vs Bi-LSTM)* |
| **Senang / Happy** (`n=101`) | 69,00% | 70,00% | 67,00% | 67,35% | 69,4% / 67,3% / **68,34%** |
| **Marah / Anger** (`n=110`) | 70,00% | 73,00% | 74,04% | 73,21% | 72,1% / 80,0% / **75,86%** *(+5,86% vs Paper)* |

---

## 🤝 Protokol Standarisasi Matriks Probabilitas (Untuk Integrasi Pool Tim)

Agar model tambahan anggota tim (seperti *Fine-Tuned* `IndoBERTweet`, `IndoBERT`, dan `XLM-R`) dapat digabungkan ke dalam **Soft Voting** maupun **Context-Aware Meta-Stacking** tanpa *misalignment* atau *data leakage*:

1. **Urutan Kelas Kolom Matriks `(N, 5)` (`float32`, jumlah baris = `1.0`):**
   - `["anger", "fear", "happy", "love", "sadness"]` (`0: anger`, `1: fear`, `2: happy`, `3: love`, `4: sadness`).
2. **Skema 1 — Split Resmi IndoNLU (`Train 3.521 / Valid 440 / Test 440`):**
   - Ekspor pasangan `prob_val_<model>.npy` berukuran `(440, 5)` (urutan `valid_preprocess.csv`) dan `prob_test_<model>.npy` berukuran `(440, 5)` (urutan `test_preprocess.csv`).
3. **Skema 2 — 10-Fold Stratified Cross-Validation (`4.401` Sampel):**
   - Gunakan urutan baris asli `indo_emotion_ensemble/data/Twitter_Emotion_Dataset.csv` setelah `.dropna(subset=['label', 'tweet']).reset_index(drop=True)` (identik dengan sheet `Original` pada `Dataset.xlsx` dan `indo_emotion_ensemble/oof_predictions/fold_split_manifest_10fold.csv` — **jangan** menggunakan urutan `concat(train+valid+test)` IndoNLU).
   - Gunakan `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`, dengan *early stopping* dilakukan pada *inner split* `10%` dari `train_idx` (atau *fixed epoch*) agar bebas bias pada prediksi OOF.

---

## 📁 Struktur Repositori

```text
├── 18_11_2026_Report Deep Learning - Proposal.docx            # Laporan Proposal Tim (BAB I - III & Referensi)
├── 18_11_2026_Report Deep Learning - Final Results.docx       # Laporan Hasil Akhir Tim (BAB IV - V)
├── Presentasi_Final_Project_Deep_Learning_Ensemble.pptx       # Slide Presentasi Final Project (12 Slide 16:9 + Speaker Notes)
├── 18_11_2026_Laporan_Eksperimen_Ensemble_Indonesian_Twitter_Emotion.pdf  # Laporan Teknis Mandiri Eksperimen Ensemble
├── 18_11_2026Ensemble_Model_Indonesian_Twitter_Emotion.ipynb  # Jupyter Notebook Eksperimen Ensemble (Executed)
├── 18_11_2026_Final Project Scripts.ipynb                     # Notebook Eksperimen Bi-LSTM (Frozen IndoBERT)
├── Dataset.xlsx                                               # Dataset Resmi (Sheet: Original, Train, Valid, Test)
├── emoticon_dict.json                                         # Kamus Pemetaan Emotikon
├── Journal - Emotion_Classification_on_Indonesian_Twitter_Dataset.pdf # Paper Acuan (Saputri et al., IALP 2018)
└── indo_emotion_ensemble/
    ├── features_saputri2018.py                                # Modul ekstraksi fitur identik Saputri et al. (2018)
    ├── run_team_split_ensemble.py                             # Pipeline eksperimen pada split resmi (3521/440/440)
    ├── run_ensemble_experiments.py                            # Pipeline eksperimen 10-Fold Stratified CV (n=4401)
    ├── generate_ensemble_figures.py                           # Generator grafik evaluasi 10-Fold CV (300 DPI)
    ├── generate_team_curves_and_arch.py                       # Generator diagram arsitektur & kurva training/validasi
    ├── update_docx_reports.py                                 # Skrip pembaruan otomatis laporan Proposal & Final Results
    ├── build_presentation_pptx.py                             # Skrip generator slide presentasi PowerPoint (.pptx)
    ├── data/                                                  # CSV dataset, kamus_singkatan.csv, & leksikon InSet
    ├── oof_predictions/                                       # Manifest 10-fold & matriks probabilitas OOF (.npy & .csv)
    ├── outputs/ & outputs_team_split/                         # Log metrik lengkap dalam format JSON
    └── figures/ & figures_team_split/                         # Seluruh visualisasi beresolusi tinggi (300 DPI)
```

---

## ⚙️ Cara Menjalankan Ulang Eksperimen

```bash
# 1. Instalasi dependensi
pip install numpy pandas scipy scikit-learn tensorflow matplotlib openpyxl python-docx python-pptx jupyter nbformat nbclient

# 2. Menjalankan eksperimen pada Split Utama Tim (Train 3521 / Valid 440 / Test 440)
python indo_emotion_ensemble/run_team_split_ensemble.py

# 3. Menjalankan eksperimen penuh 10-Fold Stratified Cross-Validation (4401 sampel)
python indo_emotion_ensemble/run_ensemble_experiments.py

# 4. Men-generate ulang seluruh visualisasi, laporan PDF, dan slide PPTX
python indo_emotion_ensemble/generate_team_curves_and_arch.py
python indo_emotion_ensemble/generate_ensemble_figures.py
python indo_emotion_ensemble/build_presentation_pptx.py
```

---

## 📚 Referensi Utama

- Saputri, M. S., Mahendra, R., & Adriani, M. (2018). *Emotion Classification on Indonesian Twitter Dataset*. Proceedings of the 2018 International Conference on Asian Language Processing (IALP), pp. 90–95.
- Koto, F. (2017). *InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs*. IALP 2017, pp. 391–394.
- Koto, F., Lau, J. H., & Baldwin, T. (2021). *IndoBERTweet: A Pretrained Language Model for Indonesian Twitter with Effective Domain-Specific Vocabulary Initialization*. EMNLP 2021, pp. 10660–10668.
- Dietterich, T. G. (2000). *Ensemble Methods in Machine Learning*. Multiple Classifier Systems (MCS 2000), LNCS 1857, pp. 1–15.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017, pp. 1321–1330.
- Wolpert, D. H. (1992). *Stacked Generalization*. Neural Networks, 5(2), pp. 241–259.
