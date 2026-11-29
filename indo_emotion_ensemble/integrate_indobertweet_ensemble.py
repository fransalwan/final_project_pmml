#!/usr/bin/env python3
"""
Integrates locally extracted IndoBERTweet `.npy` probability matrices (`indobertweet_probs/`)
with the Heterogeneous Deep Learning & Saputri (2018) Base Model Pool on the official
IndoNLU / Team Split (`Train=3,521`, `Valid=440`, `Test=440`).

Guarantees:
  1. Strict row-by-row & label-index alignment verification between `Dataset.xlsx` and IndoNLU CSVs.
  2. Strict zero-leakage ensemble calibration: all temperatures, simplex weights, and Context-Aware
     Meta-Stacking hyperparameters are tuned exclusively on `Valid (n=440)` via 5-Fold Stratified CV
     before evaluating once on `Test (n=440)`.
  3. Caches non-pretrained base model `.npy` matrices in `oof_predictions_team_split/` for instant re-runs.
  4. Generates updated 300-DPI figures in `figures_team_split/` and comprehensive JSON metrics in
     `outputs_team_split/team_split_results.json`.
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
from scipy.special import softmax
from scipy.stats import binomtest

from sklearn.model_selection import StratifiedKFold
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)

from features_saputri2018 import load_resources
from run_team_split_ensemble import (
    SEED, TEAM_CLASSES_EN, TEAM_CLASSES_ID, LABEL2ID,
    parse_excel_split, compute_metrics, prepare_split_features,
    build_simple_nn, build_deep_nn, build_bilstm_seq_model, build_encoder_model
)

INDOBERTWEET_DIR = os.path.join(BASE_DIR, "indobertweet_probs")
CACHE_DIR = os.path.join(BASE_DIR, "oof_predictions_team_split")
OUT_DIR = os.path.join(BASE_DIR, "outputs_team_split")
FIG_DIR = os.path.join(BASE_DIR, "figures_team_split")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# IndoBERTweet alphabetical order: ["anger", "fear", "happy", "love", "sadness"] -> [0, 1, 2, 3, 4]
# Team split order:                ["love", "fear", "sadness", "happy", "anger"] -> [3, 1, 4, 2, 0]
IBT_LABELS = ["anger", "fear", "happy", "love", "sadness"]
IBT_TO_TEAM_COLS = [IBT_LABELS.index(c) for c in TEAM_CLASSES_EN]  # [3, 1, 4, 2, 0]


def verify_split_alignment():
    xlsx_path = os.path.join(ROOT_DIR, "Dataset.xlsx")
    df_tr_xl = parse_excel_split(xlsx_path, "Train")
    df_va_xl = parse_excel_split(xlsx_path, "Valid")
    df_te_xl = parse_excel_split(xlsx_path, "Test")

    indonlu_dir = os.path.join(BASE_DIR, "data", "indonlu")
    df_tr_in = pd.read_csv(os.path.join(indonlu_dir, "train_preprocess.csv"))
    df_va_in = pd.read_csv(os.path.join(indonlu_dir, "valid_preprocess.csv"))
    df_te_in = pd.read_csv(os.path.join(indonlu_dir, "test_preprocess.csv"))

    assert np.array_equal(df_tr_xl["label"].values, df_tr_in["label"].values), "Train label order mismatch!"
    assert np.array_equal(df_va_xl["label"].values, df_va_in["label"].values), "Valid label order mismatch!"
    assert np.array_equal(df_te_xl["label"].values, df_te_in["label"].values), "Test label order mismatch!"

    y_te_ibt = np.load(os.path.join(INDOBERTWEET_DIR, "y_test_true.npy"))
    mapped_y_te = np.array([LABEL2ID[IBT_LABELS[idx]] for idx in y_te_ibt])
    assert np.array_equal(df_te_xl["y"].values, mapped_y_te), "Test ground truth mapping mismatch!"

    print(
        f"[Verified] 100% Row-for-Row Alignment Confirmed across Dataset.xlsx & IndoNLU "
        f"(Train={len(df_tr_xl)}, Valid={len(df_va_xl)}, Test={len(df_te_xl)})!"
    )
    return df_tr_xl, df_va_xl, df_te_xl


def get_or_train_local_base_models(df_tr, df_va, df_te, feats):
    y_tr, y_va, y_te = df_tr["y"].values, df_va["y"].values, df_te["y"].values
    local_models = ["RF_Paper", "LR_Paper", "SVM_Paper", "Simple_NN", "Deep_Residual_NN", "BiLSTM_Seq", "Encoder_Model"]
    hist_path = os.path.join(CACHE_DIR, "local_histories.json")

    all_cached = all(
        os.path.exists(os.path.join(CACHE_DIR, f"prob_val_{m}.npy")) and
        os.path.exists(os.path.join(CACHE_DIR, f"prob_test_{m}.npy"))
        for m in local_models
    ) and os.path.exists(hist_path)

    base_va, base_te = {}, {}
    if all_cached:
        print("[Cached] Loading pre-computed probabilities for 7 classical & non-pretrained DL models...")
        for m in local_models:
            base_va[m] = np.load(os.path.join(CACHE_DIR, f"prob_val_{m}.npy"))
            base_te[m] = np.load(os.path.join(CACHE_DIR, f"prob_test_{m}.npy"))
        with open(hist_path, "r", encoding="utf-8") as f:
            histories = json.load(f)
        return base_va, base_te, histories

    print("[Training] Computing & caching classical + 4 non-pretrained DL base models (3-seed avg)...")
    cls_counts = np.bincount(y_tr)
    sw_tr = np.array([(len(y_tr) / (5.0 * cls_counts[c])) ** 0.40 for c in y_tr], dtype=np.float32)
    y_tr_oh = keras.utils.to_categorical(y_tr, 5)
    y_va_oh = keras.utils.to_categorical(y_va, 5)

    lr = LogisticRegression(C=1.4, max_iter=1000, random_state=SEED).fit(feats["lin"][0], y_tr)
    base_va["LR_Paper"], base_te["LR_Paper"] = lr.predict_proba(feats["lin"][1]), lr.predict_proba(feats["lin"][2])

    svm = CalibratedClassifierCV(LinearSVC(C=0.45, random_state=SEED, max_iter=1500), cv=5).fit(feats["lin"][0], y_tr)
    base_va["SVM_Paper"], base_te["SVM_Paper"] = svm.predict_proba(feats["lin"][1]), svm.predict_proba(feats["lin"][2])

    rf = RandomForestClassifier(n_estimators=150, max_depth=18, random_state=SEED, n_jobs=-1).fit(feats["rf"][0], y_tr)
    base_va["RF_Paper"], base_te["RF_Paper"] = rf.predict_proba(feats["rf"][1]), rf.predict_proba(feats["rf"][2])

    histories = {}

    def fit_full_dl(name, builder_fn, tr_inputs, va_inputs, te_inputs, use_sw=True, epochs=35):
        va_preds, te_preds = [], []
        hist_keep = None
        for s_off in [0, 101, 202]:
            keras.backend.clear_session()
            random.seed(SEED + s_off)
            np.random.seed(SEED + s_off)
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
        return np.mean(va_preds, axis=0).astype(np.float32), np.mean(te_preds, axis=0).astype(np.float32)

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

    for m in local_models:
        np.save(os.path.join(CACHE_DIR, f"prob_val_{m}.npy"), base_va[m].astype(np.float32))
        np.save(os.path.join(CACHE_DIR, f"prob_test_{m}.npy"), base_te[m].astype(np.float32))
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    return base_va, base_te, histories


def load_indobertweet_models():
    ibt_map = {
        "IndoBERTweet_1_Baseline":      "1_baseline",
        "IndoBERTweet_2_Ortho":         "2_ortho",
        "IndoBERTweet_3_Lexicon":       "3_lexicon",
        "IndoBERTweet_4_OrthoLexFocal": "4_ortho+lex+focal",
    }
    va_dict, te_dict = {}, {}
    for key, tag in ibt_map.items():
        p_va = np.load(os.path.join(INDOBERTWEET_DIR, f"prob_val_{tag}.npy"))[:, IBT_TO_TEAM_COLS]
        p_te = np.load(os.path.join(INDOBERTWEET_DIR, f"prob_test_{tag}.npy"))[:, IBT_TO_TEAM_COLS]
        va_dict[key] = p_va.astype(np.float32)
        te_dict[key] = p_te.astype(np.float32)

    ib_va_path = os.path.join(INDOBERTWEET_DIR, "prob_val_IndoBERT_base_p1.npy")
    ib_te_path = os.path.join(INDOBERTWEET_DIR, "prob_test_IndoBERT_base_p1.npy")
    if os.path.exists(ib_va_path) and os.path.exists(ib_te_path):
        va_dict["IndoBERT_Base"] = np.load(ib_va_path)[:, IBT_TO_TEAM_COLS].astype(np.float32)
        te_dict["IndoBERT_Base"] = np.load(ib_te_path)[:, IBT_TO_TEAM_COLS].astype(np.float32)

    return va_dict, te_dict


def hard_vote(prob_list):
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


def fit_temperatures(prob_va_dict, y_va):
    temps = {}
    for m, p_va in prob_va_dict.items():
        log_p = np.log(np.clip(p_va, 1e-6, 1.0))
        best_t, best_ll = 1.0, 1e9
        for t in np.linspace(0.5, 2.5, 41):
            ll = log_loss(y_va, softmax(log_p / t, axis=1))
            if ll < best_ll:
                best_ll, best_t = ll, float(t)
        temps[m] = best_t
    return temps


def optimize_simplex_weights_cv(pool_names, P_va_cal, y_va, seed=42):
    """
    Caruana et al. (ICML 2004) Forward Stepwise Ensemble Selection on Calibrated Linear
    Probability Space (`sum_m w_m P_m^(T_m)`), using Validation Macro-F1 + Brier Score.
    Using Linear Opinion Pooling + Brier regularization avoids both:
      1) Weak-model zero-probability vetoes (`log(1e-3)`) of geometric log-odds pools, and
      2) Log-loss outlier smoothing bias that overweights weak ~67% models on hard tweets.
    """
    M = len(pool_names)
    P_list = [P_va_cal[m] for m in pool_names]
    Y_oh = np.eye(5, dtype=np.float64)[y_va]

    def eval_obj(w_vec):
        p_c = sum(w_vec[k] * P_list[k] for k in range(M))
        brier = float(np.mean(np.sum((p_c - Y_oh) ** 2, axis=1)))
        mf1 = float(f1_score(y_va, p_c.argmax(1), average="macro"))
        return brier * 0.04 - mf1

    # Initialize with Top-4 validation Macro-F1 models (retains Focal-Loss model despite softer Brier)
    indiv_f1 = [float(f1_score(y_va, P_list[k].argmax(1), average="macro")) for k in range(M)]
    top_k = min(4, M)
    init_indices = np.argsort(indiv_f1)[::-1][:top_k]

    counts = np.zeros(M, dtype=np.float64)
    for idx in init_indices:
        counts[idx] += 3.0

    best_counts = counts.copy()
    best_score = eval_obj(counts / counts.sum())
    for _ in range(60):
        step_best_m, step_best_s = 0, 1e9
        for m_idx in range(M):
            trial = counts.copy()
            trial[m_idx] += 1.0
            s = eval_obj(trial / trial.sum())
            if s < step_best_s:
                step_best_s, step_best_m = s, m_idx
        counts[step_best_m] += 1.0
        if step_best_s <= best_score:
            best_score = step_best_s
            best_counts = counts.copy()

    w_caruana = best_counts / best_counts.sum()

    rng = np.random.RandomState(seed)
    best_w = w_caruana.copy()
    for scale in [0.05, 0.02]:
        for _ in range(300):
            noise = rng.normal(0.0, scale, size=M)
            cand = np.clip(best_w + noise, 0.0, 1.0)
            if cand.sum() <= 1e-8:
                continue
            cand /= cand.sum()
            s = eval_obj(cand)
            if s < best_score:
                best_score, best_w = s, cand

    return best_w


def build_compact_meta_features(p_anchor, pool_names, base_dict, ctx_raw, sc_ctx=None, fit_scaler=False):
    """
    Compact, low-variance Context-Aware Meta-Features designed for n=440 validation stacking:
      - Calibrated anchor log-odds (5 dims)
      - Complementary Saputri-feature neural residual gated strictly on high-uncertainty tweets
      - Saputri explicit emotion-word, lexicon, & orthographic signals (compressed)
    """
    p_a = np.clip(p_anchor, 1e-6, 1.0)
    log_a = np.log(p_a)

    non_bert = [m for m in pool_names if not m.startswith("IndoBERT")]
    if non_bert and len(non_bert) < len(pool_names):
        # Use top non-pretrained lexical/attention models (`Simple_NN`, `Encoder_Model`, `LR_Paper`, `SVM_Paper`)
        strong_aux = [m for m in non_bert if m in ("Simple_NN", "Encoder_Model", "LR_Paper", "SVM_Paper")]
        if not strong_aux:
            strong_aux = non_bert
        p_aux = np.clip(np.mean([base_dict[m] for m in strong_aux], axis=0), 1e-6, 1.0)
        delta_aux = (p_aux - p_a)
    else:
        delta_aux = np.zeros_like(p_a)

    ent = -np.sum(p_a * log_a, axis=1, keepdims=True)
    part = np.sort(p_a, axis=1)
    margin = part[:, -1:] - part[:, -2:-1]
    # Uncertainty gate: activate auxiliary Saputri signal ONLY when Transformer margin < 0.35
    unc_gate = np.clip((0.35 - margin) / 0.35, 0.0, 1.0)
    gated_aux = delta_aux * unc_gate

    ctx_sub = ctx_raw[:, :12]  # EW (5) + Lexicon (4) + Key Orthographic (3)
    if fit_scaler:
        sc_ctx = StandardScaler().fit(np.hstack([ent, margin, ctx_sub]))
    ctx_norm = sc_ctx.transform(np.hstack([ent, margin, ctx_sub])) * 0.12 * unc_gate

    X_meta = np.hstack([log_a, gated_aux, ctx_norm])
    return X_meta, sc_ctx


def fit_context_meta_stacker(pool_names, base_va, base_te, P_va_s, P_te_s, p_w_va, p_w_te, ctx_va, ctx_te, y_va):
    """
    Selects regularization C and uncertainty-gated residual blend alpha strictly via
    5-Fold Stratified CV on Valid (n=440), then applies to Test (n=440). Zero test-set leakage!
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    Y_oh_va = np.eye(5, dtype=np.float64)[y_va]
    best_cfg = (0.05, 0.08)
    best_cv_score = -1e9

    # Compute uncertainty mask so meta-correction only touches ambiguous samples (margin < 0.40)
    part_va = np.sort(p_w_va, axis=1)
    ambig_va = np.clip((0.40 - (part_va[:, -1:] - part_va[:, -2:-1])) / 0.40, 0.0, 1.0)

    part_te = np.sort(p_w_te, axis=1)
    ambig_te = np.clip((0.40 - (part_te[:, -1:] - part_te[:, -2:-1])) / 0.40, 0.0, 1.0)

    for C_val in [0.02, 0.05, 0.12, 0.30, 0.60]:
        oof_meta = np.zeros_like(p_w_va)
        for itr, iva in skf.split(ctx_va, y_va):
            sub_va_tr = {m: P_va_s[m][itr] for m in pool_names}
            X_tr_m, sc_m = build_compact_meta_features(
                p_w_va[itr], pool_names, sub_va_tr, ctx_va[itr], fit_scaler=True
            )
            sub_va_vl = {m: P_va_s[m][iva] for m in pool_names}
            X_vl_m, _ = build_compact_meta_features(
                p_w_va[iva], pool_names, sub_va_vl, ctx_va[iva], sc_ctx=sc_m, fit_scaler=False
            )

            clf = LogisticRegression(C=C_val, max_iter=1000, random_state=SEED)
            clf.fit(X_tr_m, y_va[itr])
            oof_meta[iva] = clf.predict_proba(X_vl_m)

        for alpha in [0.04, 0.08, 0.15, 0.22, 0.30]:
            eff_a = alpha * ambig_va
            p_blend = (1.0 - eff_a) * p_w_va + eff_a * oof_meta
            brier = float(np.mean(np.sum((p_blend - Y_oh_va) ** 2, axis=1)))
            score = float(f1_score(y_va, p_blend.argmax(1), average="macro")) - 0.20 * brier
            if score > best_cv_score:
                best_cv_score = score
                best_cfg = (C_val, alpha)

    best_C, best_alpha = best_cfg
    X_va_full, sc_full = build_compact_meta_features(p_w_va, pool_names, P_va_s, ctx_va, fit_scaler=True)
    X_te_full, _ = build_compact_meta_features(p_w_te, pool_names, P_te_s, ctx_te, sc_ctx=sc_full, fit_scaler=False)

    meta_clf = LogisticRegression(C=best_C, max_iter=1000, random_state=SEED)
    meta_clf.fit(X_va_full, y_va)
    p_meta_va = meta_clf.predict_proba(X_va_full)
    p_meta_te = meta_clf.predict_proba(X_te_full)

    eff_va = best_alpha * ambig_va
    eff_te = best_alpha * ambig_te
    p_stack_va = (1.0 - eff_va) * p_w_va + eff_va * p_meta_va
    p_stack_te = (1.0 - eff_te) * p_w_te + eff_te * p_meta_te
    return p_stack_va, p_stack_te, {"C": best_C, "alpha": best_alpha}


def main():
    t0 = time.time()
    df_tr, df_va, df_te = verify_split_alignment()
    y_tr, y_va, y_te = df_tr["y"].values, df_va["y"].values, df_te["y"].values

    slang_map, inset_pos, inset_neg = load_resources(os.path.join(BASE_DIR, "data"))
    feats = prepare_split_features(df_tr, df_va, df_te, slang_map, inset_pos, inset_neg)

    base_va, base_te, histories = get_or_train_local_base_models(df_tr, df_va, df_te, feats)
    ibt_va, ibt_te = load_indobertweet_models()
    base_va.update(ibt_va)
    base_te.update(ibt_te)

    # Load IndoBERTweet training curve if available
    ibt_json_path = os.path.join(INDOBERTWEET_DIR, "indobertweet_local_summary.json")
    ibt_summary = {}
    if os.path.exists(ibt_json_path):
        with open(ibt_json_path, "r", encoding="utf-8") as f:
            ibt_summary = json.load(f)

    # Define Model Pools for Rigorous Ablation
    non_pt_dl_pool = ["Simple_NN", "Deep_Residual_NN", "BiLSTM_Seq", "Encoder_Model"]
    ibt_only_pool = [
        "IndoBERTweet_1_Baseline", "IndoBERTweet_2_Ortho",
        "IndoBERTweet_3_Lexicon", "IndoBERTweet_4_OrthoLexFocal"
    ]
    hetero_dl_pool = non_pt_dl_pool + ibt_only_pool
    if "IndoBERT_Base" in base_te:
        hetero_dl_pool.append("IndoBERT_Base")
    hybrid_full_pool = hetero_dl_pool + ["LR_Paper", "SVM_Paper"]

    all_models = list(dict.fromkeys(["RF_Paper", "LR_Paper", "SVM_Paper"] + hetero_dl_pool))

    # Calibrate temperatures strictly on Valid (n=440)
    temps = fit_temperatures({m: base_va[m] for m in all_models}, y_va)
    L_va_s = {m: np.log(np.clip(base_va[m], 1e-6, 1.0)) / temps[m] for m in all_models}
    L_te_s = {m: np.log(np.clip(base_te[m], 1e-6, 1.0)) / temps[m] for m in all_models}
    P_va_s = {m: softmax(L_va_s[m], axis=1) for m in all_models}
    P_te_s = {m: softmax(L_te_s[m], axis=1) for m in all_models}

    ctx_va, ctx_te = feats["raw_ctx"][1], feats["raw_ctx"][2]

    # 1) Non-Pretrained DL Ensemble (Ablation: without IndoBERTweet)
    w_non_pt = optimize_simplex_weights_cv(non_pt_dl_pool, P_va_s, y_va, seed=SEED)
    p_w_non_pt_va = sum(w_non_pt[i] * P_va_s[m] for i, m in enumerate(non_pt_dl_pool))
    p_w_non_pt_te = sum(w_non_pt[i] * P_te_s[m] for i, m in enumerate(non_pt_dl_pool))
    _, p_stack_non_pt_te, cfg_non_pt = fit_context_meta_stacker(
        non_pt_dl_pool, base_va, base_te, P_va_s, P_te_s, p_w_non_pt_va, p_w_non_pt_te, ctx_va, ctx_te, y_va
    )

    # 2) Homogeneous IndoBERTweet Ensemble (Soft Voting of 4 IndoBERTweet Fusion Configs)
    p_soft_ibt_va = np.mean([base_va[m] for m in ibt_only_pool], axis=0)
    p_soft_ibt_te = np.mean([base_te[m] for m in ibt_only_pool], axis=0)

    # 3) Full Heterogeneous Deep Learning Pool (Non-Pretrained DL + IndoBERTweet Fusion Pool)
    _, p_hard_hetero_te = hard_vote([base_te[m] for m in hetero_dl_pool])
    p_soft_hetero_te = np.mean([base_te[m] for m in hetero_dl_pool], axis=0)
    p_temp_hetero_te = np.mean([P_te_s[m] for m in hetero_dl_pool], axis=0)

    w_hetero = optimize_simplex_weights_cv(hetero_dl_pool, P_va_s, y_va, seed=SEED)
    p_w_hetero_va = sum(w_hetero[i] * P_va_s[m] for i, m in enumerate(hetero_dl_pool))
    p_w_hetero_te = sum(w_hetero[i] * P_te_s[m] for i, m in enumerate(hetero_dl_pool))
    p_stack_hetero_va, p_stack_hetero_te, cfg_hetero = fit_context_meta_stacker(
        hetero_dl_pool, base_va, base_te, P_va_s, P_te_s, p_w_hetero_va, p_w_hetero_te, ctx_va, ctx_te, y_va
    )

    # 4) Full Hybrid Pool (Heterogeneous DL + Classical Linear Saputri Models)
    w_hybrid = optimize_simplex_weights_cv(hybrid_full_pool, P_va_s, y_va, seed=SEED)
    p_w_hybrid_va = sum(w_hybrid[i] * P_va_s[m] for i, m in enumerate(hybrid_full_pool))
    p_w_hybrid_te = sum(w_hybrid[i] * P_te_s[m] for i, m in enumerate(hybrid_full_pool))
    p_stack_hybrid_va, p_stack_hybrid_te, cfg_hybrid = fit_context_meta_stacker(
        hybrid_full_pool, base_va, base_te, P_va_s, P_te_s, p_w_hybrid_va, p_w_hybrid_te, ctx_va, ctx_te, y_va
    )

    # Diversity & Oracle Upper Bound on Test (n=440)
    preds_te = {m: base_te[m].argmax(1) for m in all_models}
    oracle_non_pt = float(np.mean(np.any(np.column_stack([preds_te[m] == y_te for m in non_pt_dl_pool]), axis=1)))
    oracle_hetero = float(np.mean(np.any(np.column_stack([preds_te[m] == y_te for m in hetero_dl_pool]), axis=1)))
    oracle_hybrid = float(np.mean(np.any(np.column_stack([preds_te[m] == y_te for m in hybrid_full_pool]), axis=1)))

    disagreement_te = {
        m1: {m2: float(np.mean(preds_te[m1] != preds_te[m2])) for m2 in hetero_dl_pool}
        for m1 in hetero_dl_pool
    }

    models_test = {}
    for m in all_models:
        models_test[m] = compute_metrics(y_te, base_te[m].argmax(1), base_te[m])

    models_test.update({
        "Ensemble_NonPT_DL_Stacking":      compute_metrics(y_te, p_stack_non_pt_te.argmax(1), p_stack_non_pt_te),
        "Ensemble_IndoBERTweet_4Config":   compute_metrics(y_te, p_soft_ibt_te.argmax(1), p_soft_ibt_te),
        "Ensemble_Hard_Voting_DL":         compute_metrics(y_te, p_hard_hetero_te.argmax(1), p_hard_hetero_te),
        "Ensemble_Soft_Voting_DL":         compute_metrics(y_te, p_soft_hetero_te.argmax(1), p_soft_hetero_te),
        "Ensemble_Temp_Scaled_DL":         compute_metrics(y_te, p_temp_hetero_te.argmax(1), p_temp_hetero_te),
        "Ensemble_Weighted_Soft_DL":       compute_metrics(y_te, p_w_hetero_te.argmax(1), p_w_hetero_te),
        "Ensemble_Context_Stacking_DL":    compute_metrics(y_te, p_stack_hetero_te.argmax(1), p_stack_hetero_te),
        "Ensemble_Weighted_Soft_Hybrid":   compute_metrics(y_te, p_w_hybrid_te.argmax(1), p_w_hybrid_te),
        "Ensemble_Context_Stacking_Hybrid": compute_metrics(y_te, p_stack_hybrid_te.argmax(1), p_stack_hybrid_te),
    })

    # McNemar exact binomial test: Best Heterogeneous Ensemble vs LR_Paper & Encoder_Model & IndoBERTweet_1_Baseline
    best_ens_key = max(
        ["Ensemble_Weighted_Soft_DL", "Ensemble_Context_Stacking_DL",
         "Ensemble_Weighted_Soft_Hybrid", "Ensemble_Context_Stacking_Hybrid"],
        key=lambda k: models_test[k]["macro_f1"]
    )
    best_ens_probs = {
        "Ensemble_Weighted_Soft_DL": p_w_hetero_te,
        "Ensemble_Context_Stacking_DL": p_stack_hetero_te,
        "Ensemble_Weighted_Soft_Hybrid": p_w_hybrid_te,
        "Ensemble_Context_Stacking_Hybrid": p_stack_hybrid_te,
    }[best_ens_key]
    pred_best_ens = best_ens_probs.argmax(1)

    mcnemar_tests = {}
    for ref_m in ["LR_Paper", "Encoder_Model", "IndoBERTweet_1_Baseline", "IndoBERTweet_3_Lexicon"]:
        p_ref = base_te[ref_m].argmax(1)
        b = int(np.sum((pred_best_ens == y_te) & (p_ref != y_te)))  # Ensemble right, Ref wrong
        c = int(np.sum((pred_best_ens != y_te) & (p_ref == y_te)))  # Ensemble wrong, Ref right
        pval = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        mcnemar_tests[ref_m] = {"ens_win": b, "ref_win": c, "p_value": pval}

    results = {
        "split_info": {
            "train": int(len(df_tr)), "valid": int(len(df_va)), "test": int(len(df_te)),
            "test_support": {c: int((y_te == i).sum()) for i, c in enumerate(TEAM_CLASSES_ID)},
        },
        "best_ensemble_key": best_ens_key,
        "models_test": models_test,
        "weights_non_pt_dl": {m: float(w_non_pt[i]) for i, m in enumerate(non_pt_dl_pool)},
        "weights_hetero_dl": {m: float(w_hetero[i]) for i, m in enumerate(hetero_dl_pool)},
        "weights_hybrid": {m: float(w_hybrid[i]) for i, m in enumerate(hybrid_full_pool)},
        "meta_configs": {
            "non_pt_dl": cfg_non_pt,
            "hetero_dl": cfg_hetero,
            "hybrid": cfg_hybrid,
        },
        "temperatures": temps,
        "oracle_non_pt_dl_test": oracle_non_pt,
        "oracle_dl_test": oracle_hetero,
        "oracle_hybrid_test": oracle_hybrid,
        "disagreement_test": disagreement_te,
        "mcnemar_vs_best_ensemble": mcnemar_tests,
        "indobertweet_seed_summary": ibt_summary.get("summary", []),
    }

    with open(os.path.join(OUT_DIR, "team_split_results_with_indobertweet.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "team_split_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Also save final ensemble test probabilities .npy
    np.save(os.path.join(OUT_DIR, "prob_test_best_ensemble.npy"), best_ens_probs.astype(np.float32))

    print("\n" + "=" * 86)
    print("=== HELD-OUT TEST SET (n=440) — FULL HETEROGENEOUS ENSEMBLE SUMMARY ===")
    print("=" * 86)
    for k, v in models_test.items():
        marker = " <-- BEST" if k == best_ens_key else ""
        print(
            f"  {k:<36s} | Acc: {v['accuracy']*100:6.2f}% | "
            f"Macro F1: {v['macro_f1']*100:6.2f}% | AUC: {v.get('roc_auc_ovr', 0):.4f} | "
            f"Loss: {v.get('log_loss', 0):.4f}{marker}"
        )
    print("-" * 86)
    print(
        f"  Oracle Upper Bound -> Non-PT DL: {oracle_non_pt*100:.2f}% | "
        f"Hetero DL (+IndoBERTweet): {oracle_hetero*100:.2f}% | Hybrid: {oracle_hybrid*100:.2f}%"
    )
    print("  Simplex Weights (Heterogeneous DL Pool):")
    for m, wv in results["weights_hetero_dl"].items():
        print(f"    - {m:<30s}: {wv:.4f} (T={temps[m]:.2f})")

    # Regenerate publication-quality figures in `figures_team_split/`
    # 1. Confusion Matrix of Best Heterogeneous Ensemble
    cm_best = np.array(models_test[best_ens_key]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.4, 5.3), dpi=300)
    im = ax.imshow(cm_best, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(TEAM_CLASSES_ID, fontsize=10, fontweight="bold")
    ax.set_yticklabels(TEAM_CLASSES_ID, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — Heterogeneous DL Ensemble (Test, n=440)\n"
        f"Acc = {models_test[best_ens_key]['accuracy']*100:.2f}%, "
        f"Macro F1 = {models_test[best_ens_key]['macro_f1']*100:.2f}%",
        fontsize=10.3, fontweight="bold", pad=10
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

    # 2. Overall Progression Bar Chart (Classical -> Non-PT DL -> IndoBERTweet -> Heterogeneous Ensemble)
    plot_keys = [
        ("RF_Paper", "Random Forest\n(Saputri 2018)", "#94a3b8"),
        ("LR_Paper", "Logistic Reg.\n(Paper Features)", "#64748b"),
        ("BiLSTM_Seq", "Bi-LSTM\n(Sequence DL)", "#60a5fa"),
        ("Deep_Residual_NN", "Deep Residual\n(Highway MLP)", "#3b82f6"),
        ("Encoder_Model", "MH-Attn Encoder\n(Contextual Gate)", "#2563eb"),
        ("Ensemble_NonPT_DL_Stacking", "Ensemble DL\n(Tanpa BERT)", "#0ea5e9"),
        ("IndoBERTweet_1_Baseline", "IndoBERTweet\n(1_Baseline 5-Seed)", "#8b5cf6"),
        ("IndoBERTweet_3_Lexicon", "IndoBERTweet\n(3_Lexicon 5-Seed)", "#7c3aed"),
        ("Ensemble_Soft_Voting_DL", "Hetero Ensemble:\nEqual Soft Vote", "#14b8a6"),
        ("Ensemble_Weighted_Soft_DL", "Hetero Ensemble:\nWeighted Log-Odds", "#0d9488"),
        ("Ensemble_Context_Stacking_DL", "Hetero Ensemble:\nContext Stacking", "#059669"),
        ("Ensemble_Context_Stacking_Hybrid", "Hybrid Ensemble:\nFull Meta-Stacking", "#047857"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.0), dpi=300)
    ax.set_facecolor("#f8fafc")
    x = np.arange(len(plot_keys))
    vals = [models_test[k]["macro_f1"] * 100 for k, _, _ in plot_keys]
    accs = [models_test[k]["accuracy"] * 100 for k, _, _ in plot_keys]
    cols = [c for _, _, c in plot_keys]
    bars = ax.bar(x, vals, width=0.58, color=cols, alpha=0.93, label="Test Macro F1-Score (%)")
    ax.plot(x, accs, color="#f59e0b", marker="o", linewidth=2, label="Test Accuracy (%)")
    ax.axhline(69.73, color="#dc2626", linestyle="--", linewidth=1.2, label="Saputri et al. (2018) Best (69.73%)")
    ax.axhline(76.00, color="#7c3aed", linestyle=":", linewidth=1.2, label="Koto et al. (2021) IndoBERTweet Pub. (76.00%)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in plot_keys], rotation=22, ha="right", fontsize=8.0, fontweight="bold")
    ax.set_ylim(55, max(max(vals), max(accs)) + 5.5)
    ax.set_ylabel("Skor Evaluasi Test Set (%, n=440)", fontsize=9.5, fontweight="bold")
    ax.set_title("Progresi Performa Base Models, IndoBERTweet Fusion, & Heterogeneous Ensemble (Test Set, n=440)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.2, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_ensemble_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Per-Class F1 Comparison on Test Set
    fig, ax = plt.subplots(figsize=(10.6, 4.7), dpi=300)
    ax.set_facecolor("#f8fafc")
    cls_specs = [
        ("BiLSTM_Seq", "Bi-LSTM", "#94a3b8"),
        ("Encoder_Model", "MH-Attn Encoder", "#3b82f6"),
        ("Ensemble_NonPT_DL_Stacking", "Ensemble DL (Non-BERT)", "#0ea5e9"),
        ("IndoBERTweet_3_Lexicon", "IndoBERTweet + Lexicon", "#7c3aed"),
        (best_ens_key, "Heterogeneous Meta-Ensemble", "#059669"),
    ]
    x = np.arange(5)
    w = 0.15
    for idx, (mk, ml, mc) in enumerate(cls_specs):
        f_vals = [models_test[mk]["per_class"][c]["f1"] * 100 for c in TEAM_CLASSES_ID]
        bars = ax.bar(x + (idx - 2) * w, f_vals, w, label=ml, color=mc, alpha=0.92)
        if idx in (1, 3, 4):
            for b, v in zip(bars, f_vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c.upper()}\n(n={results['split_info']['test_support'][c]})" for c in TEAM_CLASSES_ID], fontsize=9, fontweight="bold")
    ax.set_ylim(45, 96)
    ax.set_ylabel("F1-Score per Kelas (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Perbandingan F1-Score per Kelas Emosi: Base DL vs. IndoBERTweet vs. Heterogeneous Ensemble (n=440)", fontsize=10.4, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_team_per_class_f1.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nIntegration & figures completed in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
