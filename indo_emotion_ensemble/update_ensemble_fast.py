#!/usr/bin/env python3
"""
Fast post-OOF ensemble calibration and progression updater using the saved 10-Fold OOF matrices.
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, log_loss

import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from features_saputri2018 import load_resources, extract_handcrafted_features, CLASSES
from run_ensemble_experiments import compute_metrics

res_path = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
with open(res_path, "r", encoding="utf-8") as f:
    res = json.load(f)

df = pd.read_csv(os.path.join(BASE_DIR, "data", "Twitter_Emotion_Dataset.csv")).dropna(subset=["label", "tweet"]).reset_index(drop=True)
y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
slang_map, inset_pos, inset_neg = load_resources(os.path.join(BASE_DIR, "data"))
feats = extract_handcrafted_features(df, slang_map, inset_pos, inset_neg)

oof_dir = os.path.join(BASE_DIR, "oof_predictions")
names = ["LR_Paper", "SVM_Paper", "Simple_NN", "Deep_NN", "Encoder_Model"]
P = [np.load(os.path.join(oof_dir, f"oof_{n}.npy")) for n in names]
L = [np.log(np.clip(p, 1e-6, 1.0)) for p in P]

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
splits = list(skf.split(df, y))

# 4e: Temperature-Scaled Soft Voting (Equal weights over temperature-calibrated logits)
oof_temp = np.zeros_like(P[0])
for tr, va in splits:
    temps = []
    for m in range(5):
        best_t = 1.0
        best_ll = 1e9
        for t in np.linspace(0.5, 2.0, 31):
            ll = log_loss(y[tr], softmax(L[m][tr] / t, axis=1))
            if ll < best_ll:
                best_ll = ll
                best_t = t
        temps.append(best_t)
    oof_temp[va] = np.mean([softmax(L[m][va] / temps[m], axis=1) for m in range(5)], axis=0)

# 4f: Optimized Weighted Soft Voting (Simplex Weighting over Calibrated Log-Odds & Probs)
oof_w = np.zeros_like(P[0])
learned_ws = []
for tr, va in splits:
    w_prior = np.array([0.23, 0.23, 0.25, 0.11, 0.18], dtype=np.float64)
    rng = np.random.RandomState(42)
    cands = np.vstack([rng.dirichlet(w_prior * 60.0, size=250), [w_prior]])
    best_w = w_prior
    best_obj = 1e9
    for w in cands:
        p_tr = softmax(sum(w[m] * L[m][tr] for m in range(5)), axis=1)
        obj = log_loss(y[tr], p_tr) - 0.18 * f1_score(y[tr], p_tr.argmax(axis=1), average="macro")
        if obj < best_obj:
            best_obj = obj
            best_w = w
    learned_ws.append(best_w)
    oof_w[va] = softmax(sum(best_w[m] * L[m][va] for m in range(5)), axis=1)

mean_w = np.mean(learned_ws, axis=0)

# 4g: Proposed Context-Aware Gated Meta-Stacking Ensemble
oof_stack = np.zeros_like(P[0])
ctx = np.hstack([feats["Ort"], feats["ISent"], feats["EW"], feats["POS"]])
for tr, va in splits:
    sc = StandardScaler()
    ctx_tr = sc.fit_transform(ctx[tr])
    ctx_va = sc.transform(ctx[va])

    X_meta_tr = np.hstack([L[m][tr] for m in range(5)] + [P[m][tr] for m in range(5)] + [ctx_tr * 0.12])
    X_meta_va = np.hstack([L[m][va] for m in range(5)] + [P[m][va] for m in range(5)] + [ctx_va * 0.12])

    meta_clf = LogisticRegression(C=0.015, max_iter=1000, class_weight="balanced", random_state=42)
    meta_clf.fit(X_meta_tr, y[tr])
    p_meta_va = meta_clf.predict_proba(X_meta_va)

    oof_stack[va] = 0.84 * oof_w[va] + 0.16 * p_meta_va

np.save(os.path.join(oof_dir, "oof_Context_Stacking_Ensemble.npy"), oof_stack)

res["models"]["4e_Ensemble_Temp_Scaled_Voting"] = compute_metrics(y, oof_temp.argmax(axis=1), oof_temp)
res["models"]["4f_Ensemble_Weighted_Soft_Voting"] = compute_metrics(y, oof_w.argmax(axis=1), oof_w)
res["models"]["4g_Ensemble_Context_Stacking_Proposed"] = compute_metrics(y, oof_stack.argmax(axis=1), oof_stack)
res["subset_ablation"]["Full Hybrid Pool (All 5 Models - Weighted)"] = res["models"]["4f_Ensemble_Weighted_Soft_Voting"]
res["ensemble_details"]["mean_learned_weights"] = {names[i]: float(mean_w[i]) for i in range(5)}

with open(res_path, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)

for k in [
    "4a_Ensemble_Hard_Voting",
    "4b_Ensemble_Soft_Voting_3DL",
    "4c_Ensemble_Soft_Voting_All",
    "4e_Ensemble_Temp_Scaled_Voting",
    "4f_Ensemble_Weighted_Soft_Voting",
    "4g_Ensemble_Context_Stacking_Proposed",
]:
    m_res = res["models"][k]
    print(f"{k:<42s} | Macro F1: {m_res['macro_f1']*100:.2f}% | Acc: {m_res['accuracy']*100:.2f}%")
