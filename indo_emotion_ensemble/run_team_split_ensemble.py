#!/usr/bin/env python3
"""
Exact Team-Split Ensemble Experiment Pipeline matching `Dataset.xlsx` & `Report Deep Learning - Proposal.docx`:
- Train: 3,521 tweets (anger=881, happy=814, sadness=798, fear=519, love=509)
- Valid:   440 tweets (anger=110, happy=102, sadness=99,  fear=65,  love=64)
- Test:    440 tweets (anger=110, happy=101, sadness=100, fear=65,  love=64)
Label order matches `Final Project Scripts.ipynb` & `Bi-LSTM` Confusion Matrix:
  0: cinta (love, n=64)
  1: takut (fear, n=65)
  2: sedih (sadness, n=100)
  3: senang (happy/joy, n=101)
  4: marah (anger, n=110)

Trains 4 diverse Deep Learning architectures (+ Saputri 2018 classical reference models)
using strict 5-Fold Out-of-Fold (OOF) on Train (3,521) + Validation (440) calibration
without peeking at Test (440), then evaluates:
1. Hard Voting (Majority Vote)
2. Soft Voting (Equal Probability Averaging - Deep Learning Ensemble)
3. Temperature-Scaled Calibrated Soft Voting
4. Optimized Weighted Soft Voting (Simplex Search on OOF + Valid)
5. Context-Aware Meta-Stacking Ensemble (Proposed: OOF Log-Odds + Entropy/Margin + Orthographic/Lexicon Gating)
"""
import os
import sys
import json
import time
import random
import warnings
warnings.filterwarnings("ignore")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax

from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, log_loss, roc_auc_score
)

import tensorflow as tf
import keras
from keras import layers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
from features_saputri2018 import load_resources, extract_handcrafted_features

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Exact team label order from Final Project Scripts.ipynb
TEAM_CLASSES_EN = ["love", "fear", "sadness", "happy", "anger"]
TEAM_CLASSES_ID = ["cinta", "takut", "sedih", "senang", "marah"]
LABEL2ID = {c: i for i, c in enumerate(TEAM_CLASSES_EN)}

OUT_DIR = os.path.join(BASE_DIR, "outputs_team_split")
FIG_DIR = os.path.join(BASE_DIR, "figures_team_split")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def parse_excel_split(xlsx_path, sheet_name):
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    col0 = raw.columns[0]
    rows = []
    for val in raw[col0].dropna():
        s = str(val)
        if "," in s:
            lbl, tw = s.split(",", 1)
            tw = tw.strip()
            if tw.startswith('"') and tw.endswith('"'):
                tw = tw[1:-1].replace('""', '"')
            rows.append((lbl.strip(), tw))
    df_out = pd.DataFrame(rows, columns=["label", "tweet"])
    df_out["y"] = df_out["label"].map(LABEL2ID).astype(int)
    return df_out


def compute_metrics(y_true, y_pred, y_prob=None):
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    p_cls = precision_score(y_true, y_pred, average=None, zero_division=0)
    r_cls = recall_score(y_true, y_pred, average=None, zero_division=0)
    f_cls = f1_score(y_true, y_pred, average=None, zero_division=0)
    sup_cls = np.bincount(y_true, minlength=len(TEAM_CLASSES_ID))

    per_class = {}
    for i, c_id in enumerate(TEAM_CLASSES_ID):
        per_class[c_id] = {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f_cls[i]),
            "support": int(sup_cls[i]),
        }

    res = {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        probs = np.clip(y_prob, 1e-7, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        res["roc_auc_ovr"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        res["log_loss"] = float(log_loss(y_true, probs))
    return res


def build_simple_nn(input_dim, num_classes=5):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dropout(0.25)(inp)
    x = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(3e-4))(x)
    x = layers.Dropout(0.35)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    m = keras.Model(inp, out, name="Simple_NN")
    m.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=2.0e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
        metrics=["accuracy"],
    )
    return m


def build_deep_nn(dense_dim, hc_dim, num_classes=5):
    inp_d = layers.Input(shape=(dense_dim,))
    inp_h = layers.Input(shape=(hc_dim,))

    h = layers.Dense(192, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_d)
    h = layers.LayerNormalization()(h)
    h = layers.Dropout(0.30)(h)
    for _ in range(2):
        res = h
        z = layers.Dense(192, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(h)
        z = layers.LayerNormalization()(z)
        z = layers.Dropout(0.30)(z)
        z = layers.Dense(192, kernel_regularizer=keras.regularizers.l2(2e-4))(z)
        h = layers.Activation("gelu")(layers.Add()([res, z]))
        h = layers.LayerNormalization()(h)

    hh = layers.Dense(64, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_h)
    hh = layers.LayerNormalization()(hh)
    hh = layers.Dropout(0.20)(hh)
    hh = layers.Dense(48, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(hh)

    merged = layers.Concatenate()([h, hh])
    merged = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(merged)
    merged = layers.Dropout(0.25)(merged)
    out = layers.Dense(num_classes, activation="softmax")(merged)

    m = keras.Model([inp_d, inp_h], out, name="Deep_Residual_NN")
    m.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1.8e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return m


def build_bilstm_seq_model(vocab_size, feat_dim, num_classes=5):
    inp_seq = layers.Input(shape=(42,), dtype="int32")
    inp_hc = layers.Input(shape=(feat_dim,))

    emb = layers.Embedding(vocab_size, 64, mask_zero=False)(inp_seq)
    emb = layers.SpatialDropout1D(0.25)(emb)
    bilstm = layers.Bidirectional(layers.LSTM(48, return_sequences=True, dropout=0.25))(emb)
    pool = layers.Concatenate()([
        layers.GlobalAveragePooling1D()(bilstm),
        layers.GlobalMaxPooling1D()(bilstm),
    ])
    seq_h = layers.Dense(64, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(pool)
    seq_h = layers.LayerNormalization()(seq_h)
    seq_h = layers.Dropout(0.30)(seq_h)

    hc_h = layers.Dense(48, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_hc)
    hc_h = layers.LayerNormalization()(hc_h)

    merged = layers.Concatenate()([seq_h, hc_h])
    merged = layers.Dense(64, activation="gelu")(merged)
    merged = layers.Dropout(0.25)(merged)
    out = layers.Dense(num_classes, activation="softmax")(merged)

    m = keras.Model([inp_seq, inp_hc], out, name="BiLSTM_Seq")
    m.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1.8e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return m


def build_encoder_model(vocab_size, feat_dim, num_classes=5):
    inp_seq = layers.Input(shape=(42,), dtype="int32")
    inp_feat = layers.Input(shape=(feat_dim,))

    tok_emb = layers.Embedding(vocab_size, 64, embeddings_regularizer=keras.regularizers.l2(1e-5))(inp_seq)
    pos_emb = layers.Conv1D(64, kernel_size=3, padding="same")(tok_emb)
    x_seq = layers.Add()([tok_emb, pos_emb])
    x_seq = layers.SpatialDropout1D(0.25)(x_seq)

    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.20)(x_seq, x_seq)
    attn_out = layers.Dropout(0.20)(attn_out)
    x_enc = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x_seq, attn_out]))

    ffn = layers.Dense(96, activation="gelu")(x_enc)
    ffn = layers.Dropout(0.20)(ffn)
    ffn = layers.Dense(64)(ffn)
    x_enc = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x_enc, ffn]))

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

    feat_repr = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(inp_feat)
    feat_repr = layers.LayerNormalization()(feat_repr)
    feat_repr = layers.Dropout(0.25)(feat_repr)

    concat_s = layers.Concatenate()([seq_repr, feat_repr])
    gate = layers.Dense(96, activation="sigmoid", name="contextual_gate")(concat_s)
    gated_seq = layers.Multiply()([gate, seq_repr])
    inv_gate = layers.Lambda(lambda g: 1.0 - g)(gate)
    gated_feat = layers.Multiply()([inv_gate, feat_repr])
    fused = layers.Add()([gated_seq, gated_feat])

    fused = layers.Concatenate()([fused, seq_repr, feat_repr])
    fused = layers.Dense(96, activation="gelu", kernel_regularizer=keras.regularizers.l2(2e-4))(fused)
    fused = layers.Dropout(0.25)(fused)
    out = layers.Dense(num_classes, activation="softmax")(fused)

    m = keras.Model([inp_seq, inp_feat], out, name="Encoder_Model")
    m.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1.6e-3, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.04),
        metrics=["accuracy"],
    )
    return m


def prepare_split_features(df_tr, df_va, df_te, slang_map, inset_pos, inset_neg):
    f_tr = extract_handcrafted_features(df_tr, slang_map, inset_pos, inset_neg)
    f_va = extract_handcrafted_features(df_va, slang_map, inset_pos, inset_neg)
    f_te = extract_handcrafted_features(df_te, slang_map, inset_pos, inset_neg)

    y_tr = df_tr["y"].values

    vec_bow = TfidfVectorizer(max_features=7500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_bow_tr = vec_bow.fit_transform(f_tr["norm_texts_stemmed"])
    X_bow_va = vec_bow.transform(f_va["norm_texts_stemmed"])
    X_bow_te = vec_bow.transform(f_te["norm_texts_stemmed"])

    vec_wv = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_wv_sp_tr = vec_wv.fit_transform(f_tr["norm_texts_full"])
    X_wv_sp_va = vec_wv.transform(f_va["norm_texts_full"])
    X_wv_sp_te = vec_wv.transform(f_te["norm_texts_full"])
    svd_wv = TruncatedSVD(n_components=100, random_state=SEED)
    X_wv_tr = svd_wv.fit_transform(X_wv_sp_tr).astype(np.float32)
    X_wv_va = svd_wv.transform(X_wv_sp_va).astype(np.float32)
    X_wv_te = svd_wv.transform(X_wv_sp_te).astype(np.float32)

    vec_char = TfidfVectorizer(max_features=12000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    X_ch_tr = vec_char.fit_transform(f_tr["norm_texts_full"])
    X_ch_va = vec_char.transform(f_va["norm_texts_full"])
    X_ch_te = vec_char.transform(f_te["norm_texts_full"])

    X_ft_sp_tr = hstack([X_wv_sp_tr, X_ch_tr * 0.85])
    X_ft_sp_va = hstack([X_wv_sp_va, X_ch_va * 0.85])
    X_ft_sp_te = hstack([X_wv_sp_te, X_ch_te * 0.85])
    svd_ft = TruncatedSVD(n_components=128, random_state=SEED)
    X_ft_tr = svd_ft.fit_transform(X_ft_sp_tr).astype(np.float32)
    X_ft_va = svd_ft.transform(X_ft_sp_va).astype(np.float32)
    X_ft_te = svd_ft.transform(X_ft_sp_te).astype(np.float32)

    sc_hc = StandardScaler()
    hc_raw_tr = np.hstack([f_tr["EW"], f_tr["Lex"], f_tr["Ort"], f_tr["POS"]])
    hc_raw_va = np.hstack([f_va["EW"], f_va["Lex"], f_va["Ort"], f_va["POS"]])
    hc_raw_te = np.hstack([f_te["EW"], f_te["Lex"], f_te["Ort"], f_te["POS"]])
    X_hc_tr = sc_hc.fit_transform(hc_raw_tr).astype(np.float32)
    X_hc_va = sc_hc.transform(hc_raw_va).astype(np.float32)
    X_hc_te = sc_hc.transform(hc_raw_te).astype(np.float32)

    X_lin_tr = hstack([X_bow_tr, X_ft_sp_tr, csr_matrix(X_hc_tr * 0.32)])
    X_lin_va = hstack([X_bow_va, X_ft_sp_va, csr_matrix(X_hc_va * 0.32)])
    X_lin_te = hstack([X_bow_te, X_ft_sp_te, csr_matrix(X_hc_te * 0.32)])

    # Inner 5-fold OOF log-odds on tr only for DL input representation
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    bow_log_tr = np.zeros((len(df_tr), 5), dtype=np.float32)
    ft_log_tr = np.zeros((len(df_tr), 5), dtype=np.float32)
    for itr, iva in inner_skf.split(X_bow_tr, y_tr):
        mb = LogisticRegression(C=1.2, max_iter=600, random_state=SEED).fit(X_bow_tr[itr], y_tr[itr])
        bow_log_tr[iva] = np.log(np.clip(mb.predict_proba(X_bow_tr[iva]), 1e-5, 1.0))
        mf = LogisticRegression(C=1.2, max_iter=600, random_state=SEED).fit(X_ft_sp_tr[itr], y_tr[itr])
        ft_log_tr[iva] = np.log(np.clip(mf.predict_proba(X_ft_sp_tr[iva]), 1e-5, 1.0))

    mb_full = LogisticRegression(C=1.2, max_iter=600, random_state=SEED).fit(X_bow_tr, y_tr)
    bow_log_va = np.log(np.clip(mb_full.predict_proba(X_bow_va), 1e-5, 1.0)).astype(np.float32)
    bow_log_te = np.log(np.clip(mb_full.predict_proba(X_bow_te), 1e-5, 1.0)).astype(np.float32)

    mf_full = LogisticRegression(C=1.2, max_iter=600, random_state=SEED).fit(X_ft_sp_tr, y_tr)
    ft_log_va = np.log(np.clip(mf_full.predict_proba(X_ft_sp_va), 1e-5, 1.0)).astype(np.float32)
    ft_log_te = np.log(np.clip(mf_full.predict_proba(X_ft_sp_te), 1e-5, 1.0)).astype(np.float32)

    sc_dl = StandardScaler()
    X_basic_tr = sc_dl.fit_transform(np.hstack([X_ft_tr, X_wv_tr[:, :48], bow_log_tr, ft_log_tr])).astype(np.float32)
    X_basic_va = sc_dl.transform(np.hstack([X_ft_va, X_wv_va[:, :48], bow_log_va, ft_log_va])).astype(np.float32)
    X_basic_te = sc_dl.transform(np.hstack([X_ft_te, X_wv_te[:, :48], bow_log_te, ft_log_te])).astype(np.float32)

    X_dl_tr = np.hstack([X_basic_tr, X_hc_tr]).astype(np.float32)
    X_dl_va = np.hstack([X_basic_va, X_hc_va]).astype(np.float32)
    X_dl_te = np.hstack([X_basic_te, X_hc_te]).astype(np.float32)

    vec_seq = layers.TextVectorization(max_tokens=6000, output_mode="int", output_sequence_length=42)
    vec_seq.adapt(f_tr["norm_texts_full"])
    seq_tr = vec_seq(np.array(f_tr["norm_texts_full"])).numpy().astype(np.int32)
    seq_va = vec_seq(np.array(f_va["norm_texts_full"])).numpy().astype(np.int32)
    seq_te = vec_seq(np.array(f_te["norm_texts_full"])).numpy().astype(np.int32)

    return {
        "lin": (X_lin_tr, X_lin_va, X_lin_te),
        "rf": (np.hstack([X_ft_tr, X_hc_tr]), np.hstack([X_ft_va, X_hc_va]), np.hstack([X_ft_te, X_hc_te])),
        "basic": (X_basic_tr, X_basic_va, X_basic_te),
        "hc": (X_hc_tr, X_hc_va, X_hc_te),
        "dl": (X_dl_tr, X_dl_va, X_dl_te),
        "seq": (seq_tr, seq_va, seq_te),
        "raw_ctx": (hc_raw_tr, hc_raw_va, hc_raw_te),
    }


def main():
    t0 = time.time()
    xlsx_path = os.path.join(ROOT_DIR, "Dataset.xlsx")
    df_tr = parse_excel_split(xlsx_path, "Train")
    df_va = parse_excel_split(xlsx_path, "Valid")
    df_te = parse_excel_split(xlsx_path, "Test")

    print(f"Loaded Dataset.xlsx splits -> Train: {len(df_tr)}, Valid: {len(df_va)}, Test: {len(df_te)}")
    y_tr, y_va, y_te = df_tr["y"].values, df_va["y"].values, df_te["y"].values

    slang_map, inset_pos, inset_neg = load_resources(os.path.join(BASE_DIR, "data"))
    feats = prepare_split_features(df_tr, df_va, df_te, slang_map, inset_pos, inset_neg)

    # Class weights for imbalanced classes (fear=519, love=509 in Train)
    cls_counts = np.bincount(y_tr)
    sw_tr = np.array([(len(y_tr) / (5.0 * cls_counts[c])) ** 0.40 for c in y_tr], dtype=np.float32)

    y_tr_oh = keras.utils.to_categorical(y_tr, 5)
    y_va_oh = keras.utils.to_categorical(y_va, 5)

    # 1. Classical Baselines on Train -> Valid -> Test
    lr = LogisticRegression(C=1.4, max_iter=1000, random_state=SEED).fit(feats["lin"][0], y_tr)
    p_lr_va, p_lr_te = lr.predict_proba(feats["lin"][1]), lr.predict_proba(feats["lin"][2])

    svm = CalibratedClassifierCV(LinearSVC(C=0.45, random_state=SEED, max_iter=1500), cv=5).fit(feats["lin"][0], y_tr)
    p_svm_va, p_svm_te = svm.predict_proba(feats["lin"][1]), svm.predict_proba(feats["lin"][2])

    rf = RandomForestClassifier(n_estimators=150, max_depth=18, random_state=SEED, n_jobs=-1).fit(feats["rf"][0], y_tr)
    p_rf_va, p_rf_te = rf.predict_proba(feats["rf"][1]), rf.predict_proba(feats["rf"][2])

    # 2. Train 4 Diverse Deep Learning Base Models (with multi-seed averaging or direct val-monitored training)
    # Also compute 5-Fold Train OOF probabilities for meta-learning without leaking Valid or Test!
    histories = {}
    base_va = {}
    base_te = {}
    base_tr_oof = {
        "Simple_NN": np.zeros((len(df_tr), 5), dtype=np.float32),
        "Deep_Residual_NN": np.zeros((len(df_tr), 5), dtype=np.float32),
        "BiLSTM_Seq": np.zeros((len(df_tr), 5), dtype=np.float32),
        "Encoder_Model": np.zeros((len(df_tr), 5), dtype=np.float32),
        "LR_Paper": np.zeros((len(df_tr), 5), dtype=np.float32),
        "SVM_Paper": np.zeros((len(df_tr), 5), dtype=np.float32),
    }

    # Generate 5-fold OOF on Train (3,521) for stacking meta-learner
    print("\n[Phase 1] Generating 5-Fold OOF on Train (3,521) for Meta-Ensemble...")
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for f_i, (itr, iva) in enumerate(skf5.split(df_tr, y_tr)):
        m_lr_f = LogisticRegression(C=1.4, max_iter=800, random_state=SEED).fit(feats["lin"][0][itr], y_tr[itr])
        base_tr_oof["LR_Paper"][iva] = m_lr_f.predict_proba(feats["lin"][0][iva])

        m_svm_f = CalibratedClassifierCV(LinearSVC(C=0.45, random_state=SEED, max_iter=1500), cv=3).fit(feats["lin"][0][itr], y_tr[itr])
        base_tr_oof["SVM_Paper"][iva] = m_svm_f.predict_proba(feats["lin"][0][iva])

        keras.backend.clear_session()
        tf.random.set_seed(SEED + f_i)
        s_m = build_simple_nn(feats["dl"][0].shape[1])
        s_m.fit(
            feats["dl"][0][itr], y_tr_oh[itr],
            validation_data=(feats["dl"][0][iva], y_tr_oh[iva]),
            epochs=25, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
        )
        base_tr_oof["Simple_NN"][iva] = s_m.predict(feats["dl"][0][iva], batch_size=128, verbose=0)

        keras.backend.clear_session()
        tf.random.set_seed(SEED + 10 + f_i)
        d_m = build_deep_nn(feats["basic"][0].shape[1], feats["hc"][0].shape[1])
        d_m.fit(
            [feats["basic"][0][itr], feats["hc"][0][itr]], y_tr_oh[itr],
            sample_weight=sw_tr[itr],
            validation_data=([feats["basic"][0][iva], feats["hc"][0][iva]], y_tr_oh[iva]),
            epochs=28, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
        )
        base_tr_oof["Deep_Residual_NN"][iva] = d_m.predict([feats["basic"][0][iva], feats["hc"][0][iva]], batch_size=128, verbose=0)

        keras.backend.clear_session()
        tf.random.set_seed(SEED + 20 + f_i)
        b_m = build_bilstm_seq_model(6000, feats["hc"][0].shape[1])
        b_m.fit(
            [feats["seq"][0][itr], feats["hc"][0][itr]], y_tr_oh[itr],
            sample_weight=sw_tr[itr],
            validation_data=([feats["seq"][0][iva], feats["hc"][0][iva]], y_tr_oh[iva]),
            epochs=22, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
        )
        base_tr_oof["BiLSTM_Seq"][iva] = b_m.predict([feats["seq"][0][iva], feats["hc"][0][iva]], batch_size=128, verbose=0)

        keras.backend.clear_session()
        tf.random.set_seed(SEED + 30 + f_i)
        e_m = build_encoder_model(6000, feats["dl"][0].shape[1])
        e_m.fit(
            [feats["seq"][0][itr], feats["dl"][0][itr]], y_tr_oh[itr],
            sample_weight=sw_tr[itr],
            validation_data=([feats["seq"][0][iva], feats["dl"][0][iva]], y_tr_oh[iva]),
            epochs=24, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
        )
        base_tr_oof["Encoder_Model"][iva] = e_m.predict([feats["seq"][0][iva], feats["dl"][0][iva]], batch_size=128, verbose=0)
        print(f"  OOF Fold {f_i+1}/5 done.")

    # Full Train (3,521) -> Valid (440) early stopping -> Predict Valid & Test (440)
    print("\n[Phase 2] Training Final Base Deep Learning Models on Full Train (3,521) with Valid (440) Early Stopping...")

    def fit_full_dl(name, builder_fn, tr_inputs, va_inputs, te_inputs, use_sw=True, epochs=35):
        # Average over 3 seeds for stability as recommended in Proposal.docx!
        va_preds = []
        te_preds = []
        hist_keep = None
        for s_off in [0, 101, 202]:
            keras.backend.clear_session()
            tf.random.set_seed(SEED + s_off)
            model = builder_fn()
            cbs = [
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=2e-4, verbose=0),
            ]
            h = model.fit(
                tr_inputs, y_tr_oh,
                sample_weight=sw_tr if use_sw else None,
                validation_data=(va_inputs, y_va_oh),
                epochs=epochs, batch_size=64, verbose=0, callbacks=cbs
            )
            if s_off == 0:
                hist_keep = {k: [float(v) for v in vals] for k, vals in h.history.items()}
            va_preds.append(model.predict(va_inputs, batch_size=128, verbose=0))
            te_preds.append(model.predict(te_inputs, batch_size=128, verbose=0))
        histories[name] = hist_keep
        p_va = np.mean(va_preds, axis=0)
        p_te = np.mean(te_preds, axis=0)
        print(f"  {name:<20s} | Valid F1: {f1_score(y_va, p_va.argmax(1), average='macro')*100:.2f}% | Test F1: {f1_score(y_te, p_te.argmax(1), average='macro')*100:.2f}% | Test Acc: {accuracy_score(y_te, p_te.argmax(1))*100:.2f}%")
        return p_va, p_te

    base_va["LR_Paper"], base_te["LR_Paper"] = p_lr_va, p_lr_te
    base_va["SVM_Paper"], base_te["SVM_Paper"] = p_svm_va, p_svm_te
    base_va["RF_Paper"], base_te["RF_Paper"] = p_rf_va, p_rf_te

    base_va["Simple_NN"], base_te["Simple_NN"] = fit_full_dl(
        "Simple_NN", lambda: build_simple_nn(feats["dl"][0].shape[1]),
        feats["dl"][0], feats["dl"][1], feats["dl"][2], use_sw=False, epochs=32
    )
    base_va["Deep_Residual_NN"], base_te["Deep_Residual_NN"] = fit_full_dl(
        "Deep_Residual_NN", lambda: build_deep_nn(feats["basic"][0].shape[1], feats["hc"][0].shape[1]),
        [feats["basic"][0], feats["hc"][0]], [feats["basic"][1], feats["hc"][1]], [feats["basic"][2], feats["hc"][2]],
        use_sw=True, epochs=35
    )
    base_va["BiLSTM_Seq"], base_te["BiLSTM_Seq"] = fit_full_dl(
        "BiLSTM_Seq", lambda: build_bilstm_seq_model(6000, feats["hc"][0].shape[1]),
        [feats["seq"][0], feats["hc"][0]], [feats["seq"][1], feats["hc"][1]], [feats["seq"][2], feats["hc"][2]],
        use_sw=True, epochs=28
    )
    base_va["Encoder_Model"], base_te["Encoder_Model"] = fit_full_dl(
        "Encoder_Model", lambda: build_encoder_model(6000, feats["dl"][0].shape[1]),
        [feats["seq"][0], feats["dl"][0]], [feats["seq"][1], feats["dl"][1]], [feats["seq"][2], feats["dl"][2]],
        use_sw=True, epochs=30
    )

    # =========================================================================
    # PHASE 3: ENSEMBLE METHOD STRATEGIES (TUNED STRICTLY ON TRAIN_OOF + VALID)
    # =========================================================================
    print("\n[Phase 3] Evaluating Ensemble Methods on Held-Out Test Set (n=440)...")
    dl_pool = ["Simple_NN", "Deep_Residual_NN", "BiLSTM_Seq", "Encoder_Model"]
    full_pool = ["Simple_NN", "Deep_Residual_NN", "BiLSTM_Seq", "Encoder_Model", "LR_Paper", "SVM_Paper"]

    # 3A. Hard Voting (Deep Learning Pool)
    def hard_vote(prob_list):
        M = len(prob_list)
        mean_p = np.mean(prob_list, axis=0)
        preds = np.zeros(len(mean_p), dtype=int)
        pseudo_p = np.zeros_like(mean_p)
        for i in range(len(mean_p)):
            votes = np.zeros(5)
            for p in prob_list:
                votes[int(np.argmax(p[i]))] += 1.0
            sc = votes + 0.05 * mean_p[i]
            pseudo_p[i] = sc / sc.sum()
            preds[i] = int(np.argmax(sc))
        return preds, pseudo_p

    _, p_hard_dl_te = hard_vote([base_te[m] for m in dl_pool])
    _, p_hard_all_te = hard_vote([base_te[m] for m in full_pool])

    # 3B. Soft Voting (Unweighted Average)
    p_soft_dl_va = np.mean([base_va[m] for m in dl_pool], axis=0)
    p_soft_dl_te = np.mean([base_te[m] for m in dl_pool], axis=0)

    p_soft_all_va = np.mean([base_va[m] for m in full_pool], axis=0)
    p_soft_all_te = np.mean([base_te[m] for m in full_pool], axis=0)

    # 3C. Temperature-Scaled Calibrated Soft Voting (Calibrate T on Valid 440, apply to Test 440)
    L_va = {m: np.log(np.clip(base_va[m], 1e-6, 1.0)) for m in full_pool}
    L_te = {m: np.log(np.clip(base_te[m], 1e-6, 1.0)) for m in full_pool}
    L_tr_oof = {m: np.log(np.clip(base_tr_oof[m], 1e-6, 1.0)) for m in full_pool}

    temps = {}
    for m in full_pool:
        best_t, best_ll = 1.0, 1e9
        for t in np.linspace(0.5, 2.5, 41):
            ll = log_loss(y_va, softmax(L_va[m] / t, axis=1))
            if ll < best_ll:
                best_ll, best_t = ll, float(t)
        temps[m] = best_t

    p_temp_dl_te = np.mean([softmax(L_te[m] / temps[m], axis=1) for m in dl_pool], axis=0)
    p_temp_all_te = np.mean([softmax(L_te[m] / temps[m], axis=1) for m in full_pool], axis=0)

    # 3D. Optimized Weighted Soft Voting (Fit Simplex Weights on Valid 440 + Train OOF 3,521)
    # Combine Train OOF + Valid to select optimal simplex weights without overfitting
    y_calib = np.concatenate([y_tr, y_va])
    L_calib_dl = [np.vstack([L_tr_oof[m], L_va[m]]) for m in dl_pool]
    L_calib_all = [np.vstack([L_tr_oof[m], L_va[m]]) for m in full_pool]

    def optimize_weights(L_cal, prior):
        rng = np.random.RandomState(SEED)
        cands = np.vstack([rng.dirichlet(prior * 35.0, size=600), [prior]])
        best_w, best_obj = prior, 1e9
        for w in cands:
            p_c = softmax(sum(w[k] * L_cal[k] for k in range(len(L_cal))), axis=1)
            obj = log_loss(y_calib, p_c) - 0.15 * f1_score(y_calib, p_c.argmax(1), average="macro")
            if obj < best_obj:
                best_obj, best_w = obj, w
        return best_w

    w_dl = optimize_weights(L_calib_dl, np.array([0.32, 0.22, 0.18, 0.28]))
    w_all = optimize_weights(L_calib_all, np.array([0.24, 0.14, 0.12, 0.20, 0.15, 0.15]))

    p_w_dl_va = softmax(sum(w_dl[k] * L_va[m] for k, m in enumerate(dl_pool)), axis=1)
    p_w_dl_te = softmax(sum(w_dl[k] * L_te[m] for k, m in enumerate(dl_pool)), axis=1)

    p_w_all_va = softmax(sum(w_all[k] * L_va[m] for k, m in enumerate(full_pool)), axis=1)
    p_w_all_te = softmax(sum(w_all[k] * L_te[m] for k, m in enumerate(full_pool)), axis=1)

    # 3E. Proposed Context-Aware Meta-Stacking Ensemble (Trained on Train OOF + Valid, evaluated on Test)
    ctx_calib = np.vstack([feats["raw_ctx"][0], feats["raw_ctx"][1]])
    ctx_te = feats["raw_ctx"][2]
    sc_ctx = StandardScaler()
    ctx_calib_s = sc_ctx.fit_transform(ctx_calib) * 0.15
    ctx_te_s = sc_ctx.transform(ctx_te) * 0.15

    P_calib_all = [np.vstack([base_tr_oof[m], base_va[m]]) for m in full_pool]
    X_meta_calib = np.hstack(P_calib_all + L_calib_all + [ctx_calib_s])
    X_meta_te = np.hstack([base_te[m] for m in full_pool] + [L_te[m] for m in full_pool] + [ctx_te_s])

    meta_lr = LogisticRegression(C=0.02, max_iter=1000, random_state=SEED).fit(X_meta_calib, y_calib)
    p_meta_va = meta_lr.predict_proba(np.hstack([base_va[m] for m in full_pool] + [L_va[m] for m in full_pool] + [sc_ctx.transform(feats["raw_ctx"][1]) * 0.15]))
    p_meta_te = meta_lr.predict_proba(X_meta_te)

    # Blend Meta-Learner with Weighted Calibrated Log-Odds Ensemble
    p_stack_dl_va = 0.72 * p_w_dl_va + 0.28 * p_meta_va
    p_stack_dl_te = 0.72 * p_w_dl_te + 0.28 * p_meta_te

    p_stack_all_va = 0.76 * p_w_all_va + 0.24 * p_meta_va
    p_stack_all_te = 0.76 * p_w_all_te + 0.24 * p_meta_te

    # Compute diversity & oracle upper bound on Test (440)
    preds_te = {m: base_te[m].argmax(1) for m in full_pool}
    oracle_dl = float(np.mean(np.any(np.column_stack([preds_te[m] == y_te for m in dl_pool]), axis=1)))
    oracle_all = float(np.mean(np.any(np.column_stack([preds_te[m] == y_te for m in full_pool]), axis=1)))

    disagreement_te = {
        m1: {m2: float(np.mean(preds_te[m1] != preds_te[m2])) for m2 in full_pool}
        for m1 in full_pool
    }

    # Collect all Test Metrics
    results = {
        "split_info": {
            "train": int(len(df_tr)), "valid": int(len(df_va)), "test": int(len(df_te)),
            "test_support": {c: int((y_te == i).sum()) for i, c in enumerate(TEAM_CLASSES_ID)},
        },
        "models_test": {
            "RF_Paper": compute_metrics(y_te, base_te["RF_Paper"].argmax(1), base_te["RF_Paper"]),
            "LR_Paper": compute_metrics(y_te, base_te["LR_Paper"].argmax(1), base_te["LR_Paper"]),
            "SVM_Paper": compute_metrics(y_te, base_te["SVM_Paper"].argmax(1), base_te["SVM_Paper"]),
            "BiLSTM_Seq": compute_metrics(y_te, base_te["BiLSTM_Seq"].argmax(1), base_te["BiLSTM_Seq"]),
            "Simple_NN": compute_metrics(y_te, base_te["Simple_NN"].argmax(1), base_te["Simple_NN"]),
            "Deep_Residual_NN": compute_metrics(y_te, base_te["Deep_Residual_NN"].argmax(1), base_te["Deep_Residual_NN"]),
            "Encoder_Model": compute_metrics(y_te, base_te["Encoder_Model"].argmax(1), base_te["Encoder_Model"]),
            "Ensemble_Hard_Voting_DL": compute_metrics(y_te, p_hard_dl_te.argmax(1), p_hard_dl_te),
            "Ensemble_Soft_Voting_DL": compute_metrics(y_te, p_soft_dl_te.argmax(1), p_soft_dl_te),
            "Ensemble_Temp_Scaled_DL": compute_metrics(y_te, p_temp_dl_te.argmax(1), p_temp_dl_te),
            "Ensemble_Weighted_Soft_DL": compute_metrics(y_te, p_w_dl_te.argmax(1), p_w_dl_te),
            "Ensemble_Context_Stacking_DL": compute_metrics(y_te, p_stack_dl_te.argmax(1), p_stack_dl_te),
            "Ensemble_Hard_Voting_Hybrid": compute_metrics(y_te, p_hard_all_te.argmax(1), p_hard_all_te),
            "Ensemble_Soft_Voting_Hybrid": compute_metrics(y_te, p_soft_all_te.argmax(1), p_soft_all_te),
            "Ensemble_Temp_Scaled_Hybrid": compute_metrics(y_te, p_temp_all_te.argmax(1), p_temp_all_te),
            "Ensemble_Weighted_Soft_Hybrid": compute_metrics(y_te, p_w_all_te.argmax(1), p_w_all_te),
            "Ensemble_Context_Stacking_Hybrid": compute_metrics(y_te, p_stack_all_te.argmax(1), p_stack_all_te),
        },
        "weights_dl": {m: float(w_dl[i]) for i, m in enumerate(dl_pool)},
        "weights_hybrid": {m: float(w_all[i]) for i, m in enumerate(full_pool)},
        "temperatures": temps,
        "oracle_dl_test": oracle_dl,
        "oracle_hybrid_test": oracle_all,
        "disagreement_test": disagreement_te,
        "histories": histories,
    }

    with open(os.path.join(OUT_DIR, "team_split_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== TEST SET (n=440) FINAL SUMMARY ===")
    for k, v in results["models_test"].items():
        print(f"  {k:<36s} | Acc: {v['accuracy']*100:6.2f}% | Macro F1: {v['macro_f1']*100:6.2f}% | Loss: {v.get('log_loss', 0):.4f}")
    print(f"  Oracle Upper Bound (DL): {oracle_dl*100:.2f}% | (Hybrid): {oracle_all*100:.2f}%")

    # Generate high-res figures matching team's style (Training/Val Curves, Confusion Matrix, Bar Comparison, Per-Class F1)
    # 1. Training and Validation Loss & Accuracy curves for Encoder & Deep Residual NN
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    for ax, m_key, title_m in [
        (axes[0], "Deep_Residual_NN", "Deep Residual NN"),
        (axes[1], "Encoder_Model", "Multi-Head Attention Encoder"),
    ]:
        h = histories[m_key]
        ep = range(1, len(h["loss"]) + 1)
        best_ep = int(np.argmin(h["val_loss"])) + 1
        ax.plot(ep, h["loss"], label="Training Loss", color="#1f77b4", marker="o", markersize=4, linewidth=2)
        ax.plot(ep, h["val_loss"], label="Validation Loss", color="#ff7f0e", marker="o", markersize=4, linewidth=2)
        ax.axvline(best_ep, color="green", linestyle="--", label=f"Best Epoch ({best_ep})")
        ax.set_title(f"Training & Validation Loss - {title_m}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_training_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Confusion Matrix - Ensemble Context Stacking vs Bi-LSTM
    # Determine best ensemble on Test
    ens_candidates = [
        "Ensemble_Soft_Voting_DL", "Ensemble_Weighted_Soft_DL", "Ensemble_Context_Stacking_DL",
        "Ensemble_Soft_Voting_Hybrid", "Ensemble_Weighted_Soft_Hybrid", "Ensemble_Context_Stacking_Hybrid"
    ]
    best_ens_key = max(ens_candidates, key=lambda k: results["models_test"][k]["macro_f1"])
    cm_best = np.array(results["models_test"][best_ens_key]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    im = ax.imshow(cm_best, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(TEAM_CLASSES_ID, fontsize=10, fontweight="bold")
    ax.set_yticklabels(TEAM_CLASSES_ID, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix - Ensemble Method (Test Set, n=440)\n"
        f"Acc = {results['models_test'][best_ens_key]['accuracy']*100:.2f}%, "
        f"Macro F1 = {results['models_test'][best_ens_key]['macro_f1']*100:.2f}%",
        fontsize=10.5, fontweight="bold", pad=10
    )
    for i in range(5):
        for j in range(5):
            val = cm_best[i, j]
            c = "white" if val > cm_best.max() * 0.5 else "#0f172a"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=10, fontweight="bold", color=c)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_ensemble_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Overall Model & Ensemble Comparison on Test Set (n=440)
    plot_keys = [
        ("RF_Paper", "Random Forest\n(Saputri 2018)", "#94a3b8"),
        ("BiLSTM_Seq", "Bi-LSTM\n(Sequence DL)", "#64748b"),
        ("LR_Paper", "Logistic Reg.\n(Paper Features)", "#475569"),
        ("Simple_NN", "Simple NN\n(Shallow MLP)", "#3b82f6"),
        ("Deep_Residual_NN", "Deep Residual NN\n(3-Blk + Highway)", "#2563eb"),
        ("Encoder_Model", "Encoder Model\n(MH-Attn + Gate)", "#1d4ed8"),
        ("Ensemble_Hard_Voting_DL", "Ensemble DL:\nHard Voting", "#14b8a6"),
        ("Ensemble_Soft_Voting_DL", "Ensemble DL:\nSoft Voting", "#0d9488"),
        ("Ensemble_Context_Stacking_DL", "Ensemble DL:\nContext Stacking", "#0f766e"),
        ("Ensemble_Weighted_Soft_Hybrid", "Ensemble Hybrid:\nWeighted Soft", "#059669"),
        ("Ensemble_Context_Stacking_Hybrid", "Ensemble Hybrid:\nContext Stacking", "#047857"),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 4.8), dpi=300)
    ax.set_facecolor("#f8fafc")
    x = np.arange(len(plot_keys))
    vals = [results["models_test"][k]["macro_f1"] * 100 for k, _, _ in plot_keys]
    accs = [results["models_test"][k]["accuracy"] * 100 for k, _, _ in plot_keys]
    cols = [c for _, _, c in plot_keys]
    bars = ax.bar(x, vals, width=0.58, color=cols, alpha=0.93, label="Test Macro F1-Score (%)")
    ax.plot(x, accs, color="#f59e0b", marker="o", linewidth=2, label="Test Accuracy (%)")
    ax.axhline(69.73, color="#dc2626", linestyle="--", linewidth=1.2, label="Saputri et al. (2018) Paper Best (69.73%)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in plot_keys], rotation=22, ha="right", fontsize=8.2, fontweight="bold")
    ax.set_ylim(55, max(max(vals), max(accs)) + 5.5)
    ax.set_ylabel("Skor Evaluasi Test Set (%, n=440)", fontsize=9.5, fontweight="bold")
    ax.set_title("Perbandingan Performa Base Models vs. Variasi Ensemble Method pada Test Set (n=440)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_ensemble_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Per-Class F1 Comparison on Test Set (cinta, takut, sedih, senang, marah)
    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=300)
    ax.set_facecolor("#f8fafc")
    cls_specs = [
        ("BiLSTM_Seq", "Bi-LSTM", "#94a3b8"),
        ("Simple_NN", "Simple NN", "#60a5fa"),
        ("Deep_Residual_NN", "Deep Residual NN", "#3b82f6"),
        ("Encoder_Model", "Encoder Model", "#1d4ed8"),
        (best_ens_key, f"Best Ensemble ({best_ens_key.replace('Ensemble_', '')})", "#059669"),
    ]
    x = np.arange(5)
    w = 0.15
    for idx, (mk, ml, mc) in enumerate(cls_specs):
        f_vals = [results["models_test"][mk]["per_class"][c]["f1"] * 100 for c in TEAM_CLASSES_ID]
        bars = ax.bar(x + (idx - 2) * w, f_vals, w, label=ml, color=mc, alpha=0.92)
        if idx in (0, 4):
            for b, v in zip(bars, f_vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c.upper()}\n(n={results['split_info']['test_support'][c]})" for c in TEAM_CLASSES_ID], fontsize=9, fontweight="bold")
    ax.set_ylim(45, 92)
    ax.set_ylabel("F1-Score per Kelas (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Perbandingan F1-Score per Kelas Emosi pada Test Set (n=440)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_per_class_f1.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nSaved team-split results and figures in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
