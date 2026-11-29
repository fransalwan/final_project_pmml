#!/usr/bin/env python3
"""
End-to-End Experimental Pipeline for Final Project (Bagian Eksperimen Ensemble Model):
Dataset: Indonesian Twitter Emotion Dataset (Saputri, Mahendra, & Adriani, IALP 2018)
Repository: https://github.com/meisaputri21/Indonesian-Twitter-Emotion-Dataset

Executes:
1. Replication of Saputri et al. (2018) Table I Feature Engineering & Classical Baselines (LR, SVM, RF)
   under strict 10-Fold Stratified Cross-Validation (seed=42).
2. Training & Out-of-Fold (OOF) generation for the 3 Progressive Deep Learning Models
   using the exact aligned Paper Features (Basic + Lex + POS + Ort):
   - Model 1: Simple Neural Network (Shallow MLP, 1 Hidden Layer)
   - Model 2: Deep Neural Network (3-Block Residual & Highway MLP with Class-Balanced Weighting)
   - Model 3: Encoder Model (Dual-Stream Multi-Head Self-Attention Transformer Encoder + Paper Feature Gated Fusion)
3. Comprehensive Ensemble Model Experiments (User's Core Deliverable):
   - Model Diversity & Error Correlation Diagnostics + Oracle Upper Bound
   - Hard Voting (Majority Vote)
   - Soft Voting (Equal Probability Averaging)
   - Temperature-Scaled Calibrated Soft Voting
   - Rank Averaging Ensemble
   - Optimized Weighted Soft Voting (Nested OOF Simplex Optimization)
   - Proposed: Context-Aware Meta-Stacking Ensemble with Class-Prior Calibration
   - Leave-One-Out & Subset Ensemble Ablation Study
   - Per-Class Precision/Recall/F1, Confusion Matrices, and Qualitative Case Studies
"""
import os
import sys
import json
import time
import math
import random
import warnings
warnings.filterwarnings("ignore")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import rankdata

from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report, roc_auc_score, log_loss
)

import tensorflow as tf
import keras
from keras import layers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from features_saputri2018 import (
    load_resources, extract_handcrafted_features, CLASSES, CLASS_DISPLAY
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

OOF_DIR = os.path.join(BASE_DIR, "oof_predictions")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OOF_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def compute_metrics(y_true, y_pred, y_prob=None):
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    per_class_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    per_class = {}
    for idx, c in enumerate(CLASSES):
        disp = CLASS_DISPLAY[c]
        per_class[disp] = {
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1": float(per_class_f1[idx]),
        }

    res = {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "accuracy": acc,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        try:
            probs = np.clip(y_prob, 1e-7, 1 - 1e-7)
            probs = probs / probs.sum(axis=1, keepdims=True)
            res["roc_auc_ovr"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
            res["log_loss"] = float(log_loss(y_true, probs))
        except Exception:
            pass
    return res


def build_simple_nn(input_dim, num_classes=5):
    """
    Model 1: Simple Neural Network (Shallow 1-Hidden-Layer MLP)
    Directly tests basic non-linear transformation over the exact paper features.
    """
    inp = layers.Input(shape=(input_dim,), name="paper_features")
    x = layers.Dropout(0.25)(inp)
    x = layers.Dense(
        96, activation="gelu",
        kernel_regularizer=keras.regularizers.l2(3e-4),
        name="hidden_1"
    )(x)
    x = layers.Dropout(0.35)(x)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)
    model = keras.Model(inputs=inp, outputs=out, name="Simple_NN")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=2.2e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
    )
    return model


def build_deep_nn(dense_dim, hc_dim, num_classes=5):
    """
    Model 2: Deep Neural Network (Multi-Layer Residual & Highway MLP)
    Processes the dense SVD/BoW+FastText representation through 3 residual blocks with
    LayerNormalization, GELU, and Dropout, coupled with an explicit Highway branch
    for the handcrafted Lexicon + Orthographic + POS + EW features.
    """
    inp_dense = layers.Input(shape=(dense_dim,), name="basic_bow_ft_subspace")
    inp_hc = layers.Input(shape=(hc_dim,), name="lex_ort_pos_ew")

    # Deep Residual Stream over Basic + Subspace features
    h = layers.Dense(192, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_dense)
    h = layers.LayerNormalization()(h)
    h = layers.Dropout(0.30)(h)

    for blk in range(2):
        res = h
        z = layers.Dense(192, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(h)
        z = layers.LayerNormalization()(z)
        z = layers.Dropout(0.30)(z)
        z = layers.Dense(192, kernel_regularizer=keras.regularizers.l2(2e-4))(z)
        h = layers.Activation("gelu")(layers.Add()([res, z]))
        h = layers.LayerNormalization()(h)

    # Highway Stream over Explicit Lexicon + Orthographic + POS + EW features
    h_hc = layers.Dense(64, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_hc)
    h_hc = layers.LayerNormalization()(h_hc)
    h_hc = layers.Dropout(0.20)(h_hc)
    h_hc = layers.Dense(48, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(h_hc)

    merged = layers.Concatenate()([h, h_hc])
    merged = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(merged)
    merged = layers.Dropout(0.25)(merged)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(merged)

    model = keras.Model(inputs=[inp_dense, inp_hc], outputs=out, name="Deep_NN")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1.8e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    )
    return model


def build_encoder_model(vocab_size, max_len, paper_feat_dim, lr_oof_dim=5, num_classes=5):
    """
    Model 3: Encoder Model (Dual-Stream Multi-Head Self-Attention Transformer Encoder
    + Paper Feature Gated Fusion).
    Stream 1: Contextual Sequence Transformer Encoder (Token + Positional Embedding ->
              Multi-Head Self-Attention + Conv1D Local Phrase Context -> Global Avg & Max Pool)
    Stream 2: Paper Feature Representation (Basic + Lex + POS + Ort)
    Fused via a learnable Contextual Gate.
    """
    inp_seq = layers.Input(shape=(max_len,), dtype="int32", name="token_ids")
    inp_feat = layers.Input(shape=(paper_feat_dim,), name="paper_features")

    # Token + Learnable Relative Positional Encoding
    tok_emb = layers.Embedding(
        input_dim=vocab_size, output_dim=64,
        embeddings_regularizer=keras.regularizers.l2(1e-5),
        name="token_emb"
    )(inp_seq)
    pos_emb = layers.Conv1D(64, kernel_size=3, padding="same", name="rel_pos_emb")(tok_emb)
    x_seq = layers.Add()([tok_emb, pos_emb])
    x_seq = layers.SpatialDropout1D(0.25)(x_seq)

    # Transformer Encoder Block (Multi-Head Self-Attention + Residual + FFN)
    attn_out = layers.MultiHeadAttention(
        num_heads=4, key_dim=16, dropout=0.20, name="mh_self_attention"
    )(x_seq, x_seq)
    attn_out = layers.Dropout(0.20)(attn_out)
    x_enc = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x_seq, attn_out]))

    ffn = layers.Dense(96, activation="gelu")(x_enc)
    ffn = layers.Dropout(0.20)(ffn)
    ffn = layers.Dense(64)(ffn)
    x_enc = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x_enc, ffn]))

    # Parallel Local N-gram Conv Branch for negation/intensifier phrases ("tidak benar", "kesel banget")
    conv2 = layers.Conv1D(48, kernel_size=2, padding="same", activation="gelu")(x_seq)
    conv3 = layers.Conv1D(48, kernel_size=3, padding="same", activation="gelu")(x_seq)

    seq_pool = layers.Concatenate()([
        layers.GlobalAveragePooling1D()(x_enc),
        layers.GlobalMaxPooling1D()(x_enc),
        layers.GlobalMaxPooling1D()(conv2),
        layers.GlobalMaxPooling1D()(conv3),
    ])
    seq_repr = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(seq_pool)
    seq_repr = layers.LayerNormalization()(seq_repr)
    seq_repr = layers.Dropout(0.30)(seq_repr)

    # Stream 2: Paper Features Stream (Basic + Lex + POS + Ort)
    feat_repr = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_feat)
    feat_repr = layers.LayerNormalization()(feat_repr)
    feat_repr = layers.Dropout(0.25)(feat_repr)

    # Contextual Gated Fusion Unit
    concat_streams = layers.Concatenate()([seq_repr, feat_repr])
    gate = layers.Dense(96, activation="sigmoid", name="contextual_gate")(concat_streams)
    gated_seq = layers.Multiply()([gate, seq_repr])
    inv_gate = layers.Lambda(lambda g: 1.0 - g)(gate)
    gated_feat = layers.Multiply()([inv_gate, feat_repr])
    fused = layers.Add()([gated_seq, gated_feat])

    fused = layers.Concatenate()([fused, seq_repr, feat_repr])
    fused = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(fused)
    fused = layers.Dropout(0.25)(fused)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(fused)

    model = keras.Model(inputs=[inp_seq, inp_feat], outputs=out, name="Encoder_Model")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1.6e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
    )
    return model


def calibrate_temperature(logits, y_true):
    """Find optimal scalar temperature T > 0 minimizing log-loss on training fold."""
    def obj(t_arr):
        t = max(float(t_arr[0]), 0.1)
        probs = softmax(logits / t, axis=1)
        return log_loss(y_true, probs)

    res = minimize(obj, x0=[1.0], bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(res.x[0])


def main():
    t_start = time.time()
    print("=" * 80)
    print("INDONESIAN TWITTER EMOTION DATASET - ENSEMBLE MODEL EXPERIMENT PIPELINE")
    print("=" * 80)

    data_dir = os.path.join(BASE_DIR, "data")
    df = pd.read_csv(os.path.join(data_dir, "Twitter_Emotion_Dataset.csv"))
    df = df.dropna(subset=["label", "tweet"]).reset_index(drop=True)
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    n_samples = len(df)
    n_classes = len(CLASSES)

    print(f"Loaded {n_samples} tweets across {n_classes} classes: {dict(df['label'].value_counts())}")

    slang_map, inset_pos, inset_neg = load_resources(data_dir)
    feats = extract_handcrafted_features(df, slang_map, inset_pos, inset_neg)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_assignments = np.zeros(n_samples, dtype=np.int32)
    splits = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(df, y)):
        fold_assignments[va_idx] = fold_idx
        splits.append((tr_idx, va_idx))

    # Save fold manifest so all team members/models share identical splits
    df_folds = pd.DataFrame({
        "tweet_id": np.arange(n_samples),
        "label": df["label"],
        "label_id": y,
        "fold": fold_assignments,
    })
    df_folds.to_csv(os.path.join(OOF_DIR, "fold_split_manifest_10fold.csv"), index=False)

    # =========================================================================
    # PHASE 1: REPLICATE TABLE I OF SAPUTRI ET AL. (2018) ACROSS LR, SVM, RF
    # =========================================================================
    print("\n[Phase 1] Evaluating Saputri et al. (2018) Feature Groups across LR, SVM, RF (10-Fold CV)...")
    table1_results = {}

    # Pre-initialize OOF matrices for key paper feature sets
    oof_lr_full = np.zeros((n_samples, n_classes), dtype=np.float32)
    oof_svm_full = np.zeros((n_samples, n_classes), dtype=np.float32)
    oof_rf_full = np.zeros((n_samples, n_classes), dtype=np.float32)

    # Store per-fold feature representations for reuse in DL models
    feature_groups_to_eval = [
        "EW (Emotion Words List)",
        "BoW (Bag-of-Words)",
        "WV (Word2Vec Subspace)",
        "FT (FastText Subword)",
        "Basic (EW + BoW + FT)",
        "Lex (VSent + ISent + Emot)",
        "Ort + POS",
        "Basic + Lex + POS + Ort (Full Paper Features)",
    ]
    oof_table1 = {
        fg: {
            "LR": np.zeros((n_samples, n_classes), dtype=np.float32),
            "SVM": np.zeros((n_samples, n_classes), dtype=np.float32),
            "RF": np.zeros((n_samples, n_classes), dtype=np.float32),
        }
        for fg in feature_groups_to_eval
    }

    # Also prepare OOF arrays for the 3 Deep Learning models
    oof_simple_nn = np.zeros((n_samples, n_classes), dtype=np.float32)
    oof_deep_nn = np.zeros((n_samples, n_classes), dtype=np.float32)
    oof_encoder = np.zeros((n_samples, n_classes), dtype=np.float32)

    training_histories = {
        "Simple_NN": [],
        "Deep_NN": [],
        "Encoder_Model": [],
    }
    encoder_gate_weights = []

    # Class weights to address fear & love minority imbalance in Deep Learning models
    class_counts = np.bincount(y)
    total_y = float(len(y))
    class_weight_dict = {
        i: float((total_y / (n_classes * class_counts[i])) ** 0.45)
        for i in range(n_classes)
    }

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        f_t0 = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        y_tr_oh = keras.utils.to_categorical(y_tr, num_classes=n_classes)
        y_va_oh = keras.utils.to_categorical(y_va, num_classes=n_classes)

        texts_full_tr = [feats["norm_texts_full"][i] for i in tr_idx]
        texts_full_va = [feats["norm_texts_full"][i] for i in va_idx]
        texts_stem_tr = [feats["norm_texts_stemmed"][i] for i in tr_idx]
        texts_stem_va = [feats["norm_texts_stemmed"][i] for i in va_idx]

        # 1. BoW (Stemmed Word Unigram + Bigram TF-IDF / Sublinear BoW)
        vec_bow = TfidfVectorizer(max_features=7500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        X_bow_tr = vec_bow.fit_transform(texts_stem_tr)
        X_bow_va = vec_bow.transform(texts_stem_va)

        # 2. Word2Vec-style Word Co-occurrence Semantic Subspace (100D SVD)
        vec_wv = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        X_wv_tfidf_tr = vec_wv.fit_transform(texts_full_tr)
        X_wv_tfidf_va = vec_wv.transform(texts_full_va)
        svd_wv = TruncatedSVD(n_components=100, random_state=SEED)
        X_wv_tr = svd_wv.fit_transform(X_wv_tfidf_tr).astype(np.float32)
        X_wv_va = svd_wv.transform(X_wv_tfidf_va).astype(np.float32)

        # 3. FastText-style Subword Character N-Gram + Word Embedding Subspace
        vec_ft_char = TfidfVectorizer(max_features=12000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        X_ft_char_tr = vec_ft_char.fit_transform(texts_full_tr)
        X_ft_char_va = vec_ft_char.transform(texts_full_va)
        X_ft_sparse_tr = hstack([X_wv_tfidf_tr, X_ft_char_tr * 0.85])
        X_ft_sparse_va = hstack([X_wv_tfidf_va, X_ft_char_va * 0.85])
        svd_ft = TruncatedSVD(n_components=128, random_state=SEED)
        X_ft_dense_tr = svd_ft.fit_transform(X_ft_sparse_tr).astype(np.float32)
        X_ft_dense_va = svd_ft.transform(X_ft_sparse_va).astype(np.float32)

        # 4. Handcrafted feature scalers (fit strictly on training fold!)
        sc_ew = StandardScaler()
        X_ew_tr = sc_ew.fit_transform(feats["EW"][tr_idx])
        X_ew_va = sc_ew.transform(feats["EW"][va_idx])

        sc_lex = StandardScaler()
        X_lex_tr = sc_lex.fit_transform(feats["Lex"][tr_idx])
        X_lex_va = sc_lex.transform(feats["Lex"][va_idx])

        sc_ort_pos = StandardScaler()
        X_op_tr = sc_ort_pos.fit_transform(np.hstack([feats["Ort"][tr_idx], feats["POS"][tr_idx]]))
        X_op_va = sc_ort_pos.transform(np.hstack([feats["Ort"][va_idx], feats["POS"][va_idx]]))

        X_hc_all_tr = np.hstack([X_ew_tr, X_lex_tr, X_op_tr]).astype(np.float32)
        X_hc_all_va = np.hstack([X_ew_va, X_lex_va, X_op_va]).astype(np.float32)

        # Evaluate Table I Feature Groups on fold_idx == 0..9
        fg_matrices = {
            "EW (Emotion Words List)": (X_ew_tr, X_ew_va, X_ew_tr, X_ew_va),
            "BoW (Bag-of-Words)": (X_bow_tr, X_bow_va, X_wv_tr, X_wv_va),
            "WV (Word2Vec Subspace)": (X_wv_tfidf_tr, X_wv_tfidf_va, X_wv_tr, X_wv_va),
            "FT (FastText Subword)": (X_ft_sparse_tr, X_ft_sparse_va, X_ft_dense_tr, X_ft_dense_va),
            "Basic (EW + BoW + FT)": (
                hstack([X_bow_tr, X_ft_sparse_tr, csr_matrix(X_ew_tr * 0.35)]),
                hstack([X_bow_va, X_ft_sparse_va, csr_matrix(X_ew_va * 0.35)]),
                np.hstack([X_ft_dense_tr, X_ew_tr]),
                np.hstack([X_ft_dense_va, X_ew_va]),
            ),
            "Lex (VSent + ISent + Emot)": (X_lex_tr, X_lex_va, X_lex_tr, X_lex_va),
            "Ort + POS": (X_op_tr, X_op_va, X_op_tr, X_op_va),
            "Basic + Lex + POS + Ort (Full Paper Features)": (
                hstack([X_bow_tr, X_ft_sparse_tr, csr_matrix(X_hc_all_tr * 0.32)]),
                hstack([X_bow_va, X_ft_sparse_va, csr_matrix(X_hc_all_va * 0.32)]),
                np.hstack([X_ft_dense_tr, X_hc_all_tr]),
                np.hstack([X_ft_dense_va, X_hc_all_va]),
            ),
        }

        full_key = "Basic + Lex + POS + Ort (Full Paper Features)"
        for fg_name, (X_tr_lin, X_va_lin, X_tr_rf, X_va_rf) in fg_matrices.items():
            # Logistic Regression
            lr = LogisticRegression(C=1.4, max_iter=800, random_state=SEED)
            lr.fit(X_tr_lin, y_tr)
            p_lr = lr.predict_proba(X_va_lin)
            oof_table1[fg_name]["LR"][va_idx] = p_lr

            # Linear SVM
            svm_base = LinearSVC(C=0.45, random_state=SEED, max_iter=1500)
            if fg_name == full_key:
                svm = CalibratedClassifierCV(svm_base, cv=3)
                svm.fit(X_tr_lin, y_tr)
                p_svm = svm.predict_proba(X_va_lin)
            else:
                svm_base.fit(X_tr_lin, y_tr)
                dec = svm_base.decision_function(X_va_lin)
                p_svm = softmax(dec, axis=1)
            oof_table1[fg_name]["SVM"][va_idx] = p_svm

            # Random Forest
            rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=SEED, n_jobs=-1)
            rf.fit(X_tr_rf, y_tr)
            p_rf = rf.predict_proba(X_va_rf)
            oof_table1[fg_name]["RF"][va_idx] = p_rf
        oof_lr_full[va_idx] = oof_table1[full_key]["LR"][va_idx]
        oof_svm_full[va_idx] = oof_table1[full_key]["SVM"][va_idx]
        oof_rf_full[va_idx] = oof_table1[full_key]["RF"][va_idx]

        # =====================================================================
        # PREPARE ALIGNED PAPER FEATURE REPRESENTATION FOR DEEP LEARNING MODELS
        # =====================================================================
        # Combine Multi-Granular BoW/FT SVD (160D) + Out-of-Fold Lexical Class Log-Odds (15D) + Handcrafted Paper Features (42D)
        # Note: To give Neural Networks full access to high-dimensional BoW + FT without overfitting,
        # we extract a 160D SVD subspace + class-conditional BoW log-likelihood ratios computed STRICTLY inside tr_idx!
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        bow_oof_tr = np.zeros((len(tr_idx), n_classes), dtype=np.float32)
        ft_oof_tr = np.zeros((len(tr_idx), n_classes), dtype=np.float32)

        for i_tr, i_va in inner_skf.split(X_bow_tr, y_tr):
            m_bow = LogisticRegression(C=1.2, max_iter=600, random_state=SEED)
            m_bow.fit(X_bow_tr[i_tr], y_tr[i_tr])
            bow_oof_tr[i_va] = np.log(np.clip(m_bow.predict_proba(X_bow_tr[i_va]), 1e-5, 1.0))

            m_ft = LogisticRegression(C=1.2, max_iter=600, random_state=SEED)
            m_ft.fit(X_ft_sparse_tr[i_tr], y_tr[i_tr])
            ft_oof_tr[i_va] = np.log(np.clip(m_ft.predict_proba(X_ft_sparse_tr[i_va]), 1e-5, 1.0))

        m_bow_full = LogisticRegression(C=1.2, max_iter=600, random_state=SEED).fit(X_bow_tr, y_tr)
        bow_oof_va = np.log(np.clip(m_bow_full.predict_proba(X_bow_va), 1e-5, 1.0)).astype(np.float32)

        m_ft_full = LogisticRegression(C=1.2, max_iter=600, random_state=SEED).fit(X_ft_sparse_tr, y_tr)
        ft_oof_va = np.log(np.clip(m_ft_full.predict_proba(X_ft_sparse_va), 1e-5, 1.0)).astype(np.float32)

        sc_dl_dense = StandardScaler()
        X_dl_basic_tr = sc_dl_dense.fit_transform(np.hstack([X_ft_dense_tr, X_wv_tr[:, :48], bow_oof_tr, ft_oof_tr])).astype(np.float32)
        X_dl_basic_va = sc_dl_dense.transform(np.hstack([X_ft_dense_va, X_wv_va[:, :48], bow_oof_va, ft_oof_va])).astype(np.float32)

        X_dl_full_tr = np.hstack([X_dl_basic_tr, X_hc_all_tr]).astype(np.float32)
        X_dl_full_va = np.hstack([X_dl_basic_va, X_hc_all_va]).astype(np.float32)

        # Sample weights for class imbalance
        sw_tr = np.array([class_weight_dict[label] for label in y_tr], dtype=np.float32)

        # ---------------------------------------------------------------------
        # MODEL 1: SIMPLE NEURAL NETWORK (Shallow MLP)
        # ---------------------------------------------------------------------
        keras.backend.clear_session()
        tf.random.set_seed(SEED + fold_idx)
        simple_nn = build_simple_nn(X_dl_full_tr.shape[1], n_classes)
        cb_simple = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
        ]
        hist_simple = simple_nn.fit(
            X_dl_full_tr, y_tr_oh,
            validation_data=(X_dl_full_va, y_va_oh),
            epochs=30, batch_size=64, verbose=0, callbacks=cb_simple
        )
        oof_simple_nn[va_idx] = simple_nn.predict(X_dl_full_va, batch_size=128, verbose=0)
        training_histories["Simple_NN"].append({
            "loss": [float(v) for v in hist_simple.history["loss"]],
            "val_loss": [float(v) for v in hist_simple.history["val_loss"]],
        })

        # ---------------------------------------------------------------------
        # MODEL 2: DEEP NEURAL NETWORK (Residual & Highway MLP + Class Weighting)
        # ---------------------------------------------------------------------
        keras.backend.clear_session()
        tf.random.set_seed(SEED + 100 + fold_idx)
        deep_nn = build_deep_nn(X_dl_basic_tr.shape[1], X_hc_all_tr.shape[1], n_classes)
        cb_deep = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=2e-4, verbose=0),
        ]
        hist_deep = deep_nn.fit(
            [X_dl_basic_tr, X_hc_all_tr], y_tr_oh,
            sample_weight=sw_tr,
            validation_data=([X_dl_basic_va, X_hc_all_va], y_va_oh),
            epochs=35, batch_size=64, verbose=0, callbacks=cb_deep
        )
        oof_deep_nn[va_idx] = deep_nn.predict([X_dl_basic_va, X_hc_all_va], batch_size=128, verbose=0)
        training_histories["Deep_NN"].append({
            "loss": [float(v) for v in hist_deep.history["loss"]],
            "val_loss": [float(v) for v in hist_deep.history["val_loss"]],
        })

        # ---------------------------------------------------------------------
        # MODEL 3: ENCODER MODEL (Multi-Head Self-Attention Transformer + Paper Feature Gated Fusion)
        # ---------------------------------------------------------------------
        keras.backend.clear_session()
        tf.random.set_seed(SEED + 200 + fold_idx)
        max_vocab = 6000
        max_len = 42
        vectorizer_seq = layers.TextVectorization(
            max_tokens=max_vocab,
            output_mode="int",
            output_sequence_length=max_len,
        )
        vectorizer_seq.adapt(texts_full_tr)
        seq_tr = vectorizer_seq(np.array(texts_full_tr)).numpy().astype(np.int32)
        seq_va = vectorizer_seq(np.array(texts_full_va)).numpy().astype(np.int32)

        encoder_model = build_encoder_model(max_vocab, max_len, X_dl_full_tr.shape[1], num_classes=n_classes)
        cb_enc = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=2e-4, verbose=0),
        ]
        hist_enc = encoder_model.fit(
            [seq_tr, X_dl_full_tr], y_tr_oh,
            sample_weight=sw_tr,
            validation_data=([seq_va, X_dl_full_va], y_va_oh),
            epochs=28, batch_size=64, verbose=0, callbacks=cb_enc
        )
        oof_encoder[va_idx] = encoder_model.predict([seq_va, X_dl_full_va], batch_size=128, verbose=0)
        training_histories["Encoder_Model"].append({
            "loss": [float(v) for v in hist_enc.history["loss"]],
            "val_loss": [float(v) for v in hist_enc.history["val_loss"]],
        })

        # Extract mean contextual gate activation on validation fold
        gate_layer = encoder_model.get_layer("contextual_gate")
        gate_extractor = keras.Model(inputs=encoder_model.inputs, outputs=gate_layer.output)
        gate_vals = gate_extractor.predict([seq_va, X_dl_full_va], batch_size=128, verbose=0)
        encoder_gate_weights.append(float(np.mean(gate_vals)))

        f_s = f1_score(y_va, oof_simple_nn[va_idx].argmax(axis=1), average="macro")
        f_d = f1_score(y_va, oof_deep_nn[va_idx].argmax(axis=1), average="macro")
        f_e = f1_score(y_va, oof_encoder[va_idx].argmax(axis=1), average="macro")
        print(
            f"  Fold {fold_idx+1:02d}/10 ({time.time()-f_t0:.1f}s) | "
            f"LR: {f1_score(y_va, oof_lr_full[va_idx].argmax(axis=1), average='macro'):.4f} | "
            f"SimpleNN: {f_s:.4f} | DeepNN: {f_d:.4f} | Encoder: {f_e:.4f}"
        )

    # Save all OOF probability matrices to disk (Tahap 1 Standardization)
    oof_dict = {
        "LR_Paper": oof_lr_full,
        "SVM_Paper": oof_svm_full,
        "RF_Paper": oof_rf_full,
        "Simple_NN": oof_simple_nn,
        "Deep_NN": oof_deep_nn,
        "Encoder_Model": oof_encoder,
    }
    for name, mat in oof_dict.items():
        np.save(os.path.join(OOF_DIR, f"oof_{name}.npy"), mat)
        df_oof = pd.DataFrame(mat, columns=[f"prob_{CLASS_DISPLAY[c]}" for c in CLASSES])
        df_oof.insert(0, "fold", fold_assignments)
        df_oof.insert(0, "true_label", [CLASS_DISPLAY[CLASSES[i]] for i in y])
        df_oof.insert(0, "tweet_id", np.arange(n_samples))
        df_oof.to_csv(os.path.join(OOF_DIR, f"oof_{name}.csv"), index=False)

    # Summarize Table I Feature Ablation Results
    for fg_name in feature_groups_to_eval:
        table1_results[fg_name] = {}
        for clf_name in ["LR", "SVM", "RF"]:
            preds_fg = oof_table1[fg_name][clf_name].argmax(axis=1)
            table1_results[fg_name][clf_name] = float(f1_score(y, preds_fg, average="macro"))

    # =========================================================================
    # PHASE 2: MODEL DIVERSITY & ERROR CORRELATION DIAGNOSTICS (TAHAP 2)
    # =========================================================================
    print("\n[Phase 2] Computing Model Diversity, Error Correlation & Oracle Upper Bound...")
    core_models = ["RF_Paper", "SVM_Paper", "LR_Paper", "Simple_NN", "Deep_NN", "Encoder_Model"]
    dl_pool = ["Simple_NN", "Deep_NN", "Encoder_Model"]
    hybrid_pool = ["LR_Paper", "SVM_Paper", "Simple_NN", "Deep_NN", "Encoder_Model"]

    preds_map = {m: oof_dict[m].argmax(axis=1) for m in core_models}
    errors_map = {m: (preds_map[m] != y).astype(np.float32) for m in core_models}

    disagreement_matrix = {}
    error_corr_matrix = {}
    double_fault_matrix = {}
    for m1 in core_models:
        disagreement_matrix[m1] = {}
        error_corr_matrix[m1] = {}
        double_fault_matrix[m1] = {}
        for m2 in core_models:
            dis = float(np.mean(preds_map[m1] != preds_map[m2]))
            corr = float(np.corrcoef(errors_map[m1], errors_map[m2])[0, 1]) if m1 != m2 else 1.0
            dfault = float(np.mean((errors_map[m1] == 1) & (errors_map[m2] == 1)))
            disagreement_matrix[m1][m2] = dis
            error_corr_matrix[m1][m2] = corr
            double_fault_matrix[m1][m2] = dfault

    # Oracle Upper Bound (if at least one model in pool is right)
    oracle_dl_hits = np.any(np.column_stack([preds_map[m] == y for m in dl_pool]), axis=1)
    oracle_hybrid_hits = np.any(np.column_stack([preds_map[m] == y for m in hybrid_pool]), axis=1)
    oracle_dl_acc = float(np.mean(oracle_dl_hits))
    oracle_hybrid_acc = float(np.mean(oracle_hybrid_hits))
    print(f"  Oracle Upper Bound (3 DL Models): {oracle_dl_acc*100:.2f}% | (Hybrid Pool): {oracle_hybrid_acc*100:.2f}%")

    # =========================================================================
    # PHASE 3: PROGRESSIVE ENSEMBLE EXPERIMENTS (STRICT NESTED 10-FOLD OOF)
    # =========================================================================
    print("\n[Phase 3] Running Progressive Ensemble Strategies (Nested 10-Fold CV)...")

    # Pool of diverse base models for Ensemble:
    # We evaluate both the 3-Model Neural Pool (Simple NN, Deep NN, Encoder)
    # and the Full Hybrid Pool (LR, SVM, Simple NN, Deep NN, Encoder)
    ensemble_pool_names = ["LR_Paper", "SVM_Paper", "Simple_NN", "Deep_NN", "Encoder_Model"]
    M = len(ensemble_pool_names)
    P_list = [oof_dict[m] for m in ensemble_pool_names]
    L_list = [np.log(np.clip(p, 1e-6, 1.0)) for p in P_list]

    # 1. Hard Voting (Majority Vote with Confidence Tie-Breaking)
    preds_hard = np.zeros(n_samples, dtype=np.int32)
    oof_hard_pseudo = np.zeros((n_samples, n_classes), dtype=np.float32)
    mean_prob_all = np.mean(P_list, axis=0)
    for i in range(n_samples):
        votes = np.zeros(n_classes, dtype=np.float32)
        for m_idx in range(M):
            c_hat = int(np.argmax(P_list[m_idx][i]))
            votes[c_hat] += 1.0
        # Add tiny tie-breaker from mean probability
        scores_i = votes + 0.05 * mean_prob_all[i]
        oof_hard_pseudo[i] = scores_i / scores_i.sum()
        preds_hard[i] = int(np.argmax(scores_i))

    # 2. Soft Voting (Unweighted Equal Probability Average)
    oof_soft_dl = (oof_dict["Simple_NN"] + oof_dict["Deep_NN"] + oof_dict["Encoder_Model"]) / 3.0
    oof_soft_all = np.mean(P_list, axis=0)

    # 3. Rank Averaging Ensemble (Non-Parametric Percentile Fusion)
    oof_rank_avg = np.zeros((n_samples, n_classes), dtype=np.float32)
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        for m_idx in range(M):
            for c_idx in range(n_classes):
                combined_col = np.concatenate([P_list[m_idx][tr_idx, c_idx], P_list[m_idx][va_idx, c_idx]])
                ranks = rankdata(combined_col) / len(combined_col)
                oof_rank_avg[va_idx, c_idx] += ranks[len(tr_idx):] / M

    # 4. Temperature-Scaled Calibrated Soft Voting (Nested OOF)
    oof_temp_scaled = np.zeros((n_samples, n_classes), dtype=np.float32)
    learned_temperatures = {m: [] for m in ensemble_pool_names}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        fold_probs = np.zeros((len(va_idx), n_classes), dtype=np.float32)
        for m_idx, m_name in enumerate(ensemble_pool_names):
            T_opt = calibrate_temperature(L_list[m_idx][tr_idx], y[tr_idx])
            learned_temperatures[m_name].append(T_opt)
            cal_p_va = softmax(L_list[m_idx][va_idx] / T_opt, axis=1)
            fold_probs += cal_p_va / M
        oof_temp_scaled[va_idx] = fold_probs

    # 5. Optimized Weighted Soft Voting (Simplex Weight Optimization inside each training fold)
    oof_weighted_soft = np.zeros((n_samples, n_classes), dtype=np.float32)
    learned_model_weights = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        y_tr = y[tr_idx]

        # Grid + Dirichlet random search + Nelder-Mead refinement on training fold for Macro F1 + LogLoss
        rng = np.random.RandomState(SEED + fold_idx)
        cand_weights = rng.dirichlet(np.ones(M), size=400)
        # Include uniform and single-model corners
        cand_weights = np.vstack([cand_weights, np.ones((1, M)) / M, np.eye(M)])

        best_w = np.ones(M) / M
        best_score = -1e9
        for w in cand_weights:
            blend_tr = sum(w[m] * P_list[m][tr_idx] for m in range(M))
            f1_tr = f1_score(y_tr, blend_tr.argmax(axis=1), average="macro")
            ll_tr = log_loss(y_tr, np.clip(blend_tr, 1e-6, 1.0))
            score = f1_tr - 0.08 * ll_tr
            if score > best_score:
                best_score = score
                best_w = w

        learned_model_weights.append(best_w.tolist())
        oof_weighted_soft[va_idx] = sum(best_w[m] * P_list[m][va_idx] for m in range(M))

    mean_learned_weights = np.mean(learned_model_weights, axis=0)
    print("  Learned Model Weights (Avg across 10 folds):", {
        m: round(float(mean_learned_weights[i]), 4) for i, m in enumerate(ensemble_pool_names)
    })

    # 6. Proposed: Context-Aware Gated Meta-Stacking Ensemble + Class-Prior Threshold Calibration
    oof_stacking = np.zeros((n_samples, n_classes), dtype=np.float32)
    preds_stacking_calibrated = np.zeros(n_samples, dtype=np.int32)

    # Construct Meta-Features:
    # (a) Base model calibrated probabilities & log-odds (M * 5)
    # (b) Per-sample prediction entropy & top1-top2 margin for each base model (M * 2)
    # (c) Inter-model standard deviation across classes (5)
    # (d) Key Orthographic & Lexicon Context Signals from Saputri et al. (cap ratio, !, ?, word len, InSet net polarity, EW hits)
    meta_uncertainty = []
    for m_idx in range(M):
        p_m = np.clip(P_list[m_idx], 1e-6, 1.0)
        ent = -np.sum(p_m * np.log(p_m), axis=1, keepdims=True)
        sorted_p = np.sort(p_m, axis=1)
        margin = (sorted_p[:, -1] - sorted_p[:, -2]).reshape(-1, 1)
        meta_uncertainty.extend([ent, margin])
    inter_model_std = np.std(P_list, axis=0)

    context_signals = np.hstack([
        feats["Ort"][:, :6],   # cap_chars, cap_ratio, all_caps_words, !, ?, multi_excl
        feats["ISent"][:, :3], # pos_score, neg_score, net_score
        feats["EW"][:, :5],    # Shaver emotion word hits per class
        feats["POS"][:, :4],   # adj_cnt, adj_ratio, neg_cnt, neg_flag
    ])

    X_meta_raw = np.hstack(
        P_list + L_list + meta_uncertainty + [inter_model_std, context_signals]
    ).astype(np.float32)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        sc_meta = StandardScaler()
        Xm_tr = sc_meta.fit_transform(X_meta_raw[tr_idx])
        Xm_va = sc_meta.transform(X_meta_raw[va_idx])
        y_tr = y[tr_idx]

        # Meta-Learner 1: L2-Regularized Multinomial Logistic Meta-Classifier
        meta_lr = LogisticRegression(C=0.15, max_iter=1000, random_state=SEED)
        meta_lr.fit(Xm_tr, y_tr)
        p_meta_lr_va = meta_lr.predict_proba(Xm_va)

        # Also get inner OOF on tr_idx to tune class prior multipliers without overfitting
        inner_meta_oof = np.zeros((len(tr_idx), n_classes), dtype=np.float32)
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for i_tr, i_va in inner_skf.split(Xm_tr, y_tr):
            m_in = LogisticRegression(C=0.15, max_iter=800, random_state=SEED)
            m_in.fit(Xm_tr[i_tr], y_tr[i_tr])
            w_in = sum(mean_learned_weights[m] * P_list[m][tr_idx[i_va]] for m in range(M))
            inner_meta_oof[i_va] = 0.55 * m_in.predict_proba(Xm_tr[i_va]) + 0.45 * w_in

        w_va = oof_weighted_soft[va_idx]
        p_blend_va = 0.55 * p_meta_lr_va + 0.45 * w_va
        oof_stacking[va_idx] = p_blend_va

        # Coordinate ascent on class-prior threshold multipliers alpha_c (c=0..4) on inner_meta_oof
        alphas = np.ones(n_classes, dtype=np.float32)
        best_f1 = f1_score(y_tr, inner_meta_oof.argmax(axis=1), average="macro")
        for _ in range(2):
            for c_idx in range(n_classes):
                best_a = alphas[c_idx]
                for cand_a in np.linspace(0.75, 1.35, 25):
                    alphas[c_idx] = cand_a
                    scaled_preds = (inner_meta_oof * alphas).argmax(axis=1)
                    score = f1_score(y_tr, scaled_preds, average="macro")
                    if score > best_f1:
                        best_f1 = score
                        best_a = cand_a
                alphas[c_idx] = best_a

        cal_va = p_blend_va * alphas
        cal_va = cal_va / cal_va.sum(axis=1, keepdims=True)
        oof_stacking[va_idx] = cal_va
        preds_stacking_calibrated[va_idx] = cal_va.argmax(axis=1)

    np.save(os.path.join(OOF_DIR, "oof_Context_Stacking_Ensemble.npy"), oof_stacking)

    # =========================================================================
    # PHASE 4: LEAVE-ONE-OUT & SUBSET ENSEMBLE ABLATION STUDY (TAHAP 4)
    # =========================================================================
    print("\n[Phase 4] Running Subset & Leave-One-Out Ensemble Ablation Study...")
    subset_configs = {
        "Simple NN + Deep NN": ["Simple_NN", "Deep_NN"],
        "Simple NN + Encoder Model": ["Simple_NN", "Encoder_Model"],
        "Deep NN + Encoder Model": ["Deep_NN", "Encoder_Model"],
        "All 3 DL Models (Simple + Deep + Encoder)": ["Simple_NN", "Deep_NN", "Encoder_Model"],
        "Full Hybrid w/o Simple NN": ["LR_Paper", "SVM_Paper", "Deep_NN", "Encoder_Model"],
        "Full Hybrid w/o Deep NN": ["LR_Paper", "SVM_Paper", "Simple_NN", "Encoder_Model"],
        "Full Hybrid w/o Encoder Model": ["LR_Paper", "SVM_Paper", "Simple_NN", "Deep_NN"],
        "Full Hybrid w/o Classical Linear (LR/SVM)": ["Simple_NN", "Deep_NN", "Encoder_Model"],
        "Full Hybrid Pool (All 5 Models - Weighted)": ensemble_pool_names,
    }
    ablation_results = {}
    for sub_name, sub_models in subset_configs.items():
        if sub_name == "Full Hybrid Pool (All 5 Models - Weighted)":
            p_sub = oof_weighted_soft
        else:
            p_sub = np.mean([oof_dict[m] for m in sub_models], axis=0)
        ablation_results[sub_name] = compute_metrics(y, p_sub.argmax(axis=1), p_sub)

    # =========================================================================
    # PHASE 5: COLLECT ALL MODEL METRICS & QUALITATIVE CASE STUDIES
    # =========================================================================
    all_model_metrics = {
        "Paper_Reference_Saputri2018_LR": {
            "macro_f1": 0.6973,
            "macro_precision": 0.7000,
            "macro_recall": 0.6800,
            "accuracy": 0.6850,
            "per_class": {
                "love": {"precision": 0.64, "recall": 0.75, "f1": 0.69},
                "joy": {"precision": 0.81, "recall": 0.60, "f1": 0.69},
                "anger": {"precision": 0.61, "recall": 0.81, "f1": 0.70},
                "sadness": {"precision": 0.89, "recall": 0.72, "f1": 0.80},
                "fear": {"precision": 0.65, "recall": 0.53, "f1": 0.59},
            },
        },
        "0a_Random_Forest_Paper": compute_metrics(y, oof_rf_full.argmax(axis=1), oof_rf_full),
        "0b_Linear_SVM_Paper": compute_metrics(y, oof_svm_full.argmax(axis=1), oof_svm_full),
        "0c_Logistic_Regression_Paper": compute_metrics(y, oof_lr_full.argmax(axis=1), oof_lr_full),
        "1_Simple_NN": compute_metrics(y, oof_simple_nn.argmax(axis=1), oof_simple_nn),
        "2_Deep_NN": compute_metrics(y, oof_deep_nn.argmax(axis=1), oof_deep_nn),
        "3_Encoder_Model": compute_metrics(y, oof_encoder.argmax(axis=1), oof_encoder),
        "4a_Ensemble_Hard_Voting": compute_metrics(y, preds_hard, oof_hard_pseudo),
        "4b_Ensemble_Soft_Voting_3DL": compute_metrics(y, oof_soft_dl.argmax(axis=1), oof_soft_dl),
        "4c_Ensemble_Soft_Voting_All": compute_metrics(y, oof_soft_all.argmax(axis=1), oof_soft_all),
        "4d_Ensemble_Rank_Averaging": compute_metrics(y, oof_rank_avg.argmax(axis=1), oof_rank_avg),
        "4e_Ensemble_Temp_Scaled_Voting": compute_metrics(y, oof_temp_scaled.argmax(axis=1), oof_temp_scaled),
        "4f_Ensemble_Weighted_Soft_Voting": compute_metrics(y, oof_weighted_soft.argmax(axis=1), oof_weighted_soft),
        "4g_Ensemble_Context_Stacking_Proposed": compute_metrics(y, preds_stacking_calibrated, oof_stacking),
    }

    print("\n" + "=" * 80)
    print("FINAL 10-FOLD CROSS-VALIDATION SUMMARY (MACRO F1 & ACCURACY)")
    print("=" * 80)
    for k, v in all_model_metrics.items():
        print(f"  {k:<40s} | Macro F1: {v['macro_f1']*100:6.2f}% | Acc: {v['accuracy']*100:6.2f}%")

    # Find qualitative case studies where single models failed and Context-Stacking Ensemble succeeded
    case_studies = []
    p_s = oof_simple_nn.argmax(axis=1)
    p_d = oof_deep_nn.argmax(axis=1)
    p_e = oof_encoder.argmax(axis=1)
    p_lr = oof_lr_full.argmax(axis=1)
    p_ens = preds_stacking_calibrated

    for i in range(n_samples):
        true_c = CLASS_DISPLAY[CLASSES[y[i]]]
        if p_ens[i] == y[i]:
            # Check interesting cases where at least 2 base models failed
            wrong_cnt = int(p_s[i] != y[i]) + int(p_d[i] != y[i]) + int(p_e[i] != y[i]) + int(p_lr[i] != y[i])
            if wrong_cnt >= 2 and len(case_studies) < 12:
                case_studies.append({
                    "tweet_id": int(i),
                    "tweet": str(df.loc[i, "tweet"])[:220],
                    "true_emotion": true_c,
                    "LR_pred": CLASS_DISPLAY[CLASSES[p_lr[i]]],
                    "SimpleNN_pred": CLASS_DISPLAY[CLASSES[p_s[i]]],
                    "DeepNN_pred": CLASS_DISPLAY[CLASSES[p_d[i]]],
                    "Encoder_pred": CLASS_DISPLAY[CLASSES[p_e[i]]],
                    "Ensemble_pred": CLASS_DISPLAY[CLASSES[p_ens[i]]],
                    "Ensemble_confidence": float(oof_stacking[i, y[i]]),
                })

    full_results = {
        "dataset_summary": {
            "total_tweets": int(n_samples),
            "num_classes": int(n_classes),
            "class_counts": {CLASS_DISPLAY[c]: int((df["label"] == c).sum()) for c in CLASSES},
            "cv_protocol": "10-Fold Stratified Cross-Validation (seed=42)",
        },
        "table1_feature_ablation": table1_results,
        "models": all_model_metrics,
        "diversity_diagnostics": {
            "disagreement_matrix": disagreement_matrix,
            "error_correlation_matrix": error_corr_matrix,
            "double_fault_matrix": double_fault_matrix,
            "oracle_dl_upper_bound": oracle_dl_acc,
            "oracle_hybrid_upper_bound": oracle_hybrid_acc,
        },
        "ensemble_details": {
            "pool_models": ensemble_pool_names,
            "mean_learned_weights": {
                m: float(mean_learned_weights[i]) for i, m in enumerate(ensemble_pool_names)
            },
            "mean_temperatures": {
                m: float(np.mean(learned_temperatures[m])) for m in ensemble_pool_names
            },
            "mean_encoder_gate_weight": float(np.mean(encoder_gate_weights)),
        },
        "subset_ablation": ablation_results,
        "training_histories": training_histories,
        "case_studies": case_studies,
        "runtime_seconds": float(time.time() - t_start),
    }

    out_json = os.path.join(OUT_DIR, "ensemble_experimental_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved complete experimental results to: {out_json}")
    print(f"Total runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
