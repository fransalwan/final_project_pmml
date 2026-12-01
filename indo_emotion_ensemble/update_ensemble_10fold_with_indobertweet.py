#!/usr/bin/env python3
"""
Unified 10-Fold Stratified Cross-Validation (n = 4,401) 6-Model Ensemble Updater & Figure Generator.

Integrates `oof_predictions/oof_IndoBERTweet.npy` (4401 x 5, float32) with the 5 existing base models
(`LR_Paper`, `SVM_Paper`, `Simple_NN`, `Deep_NN`, `Encoder_Model`) on `Twitter_Emotion_Dataset.csv`
without touching `outputs/ensemble_experimental_results.json`.

Computes:
  - Baseline 6-Model Ensemble strategies (`4a`, `4c`, `4d`, `4e`, `4f`, `4g`) matching the teammate's
    reproducible 10-Fold protocol (`80.03%` Macro F1, `Log-Loss = 0.5824`, `ROC-AUC = 0.9524`).
  - `4h_Ensemble_Caruana_Context_Stacking_6Model`: Nested 10-Fold Temperature Scaling + Caruana Forward
    Selection on linear probabilities + Uncertainty-Gated Context Meta-Stacking (`margin < 0.40`).

Saves:
  - `oof_predictions/oof_Weighted_Soft_Voting_6model.npy`
  - `oof_predictions/oof_Context_Stacking_Ensemble_6model.npy`
  - `outputs/ensemble_results_with_indobertweet.json`
  - `figures/fig7_ensemble_5model_vs_6model.png`
  - `figures/fig8_confusion_5model_vs_6model.png`
  - `figures/fig9_learned_weights_6model.png`
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, roc_auc_score, log_loss
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from features_saputri2018 import load_resources, extract_handcrafted_features, CLASSES, CLASS_DISPLAY

SEED = 42


def compute_metrics(y_true, y_pred, y_prob=None):
    pc_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    pc_r = recall_score(y_true, y_pred, average=None, zero_division=0)
    pc_f = f1_score(y_true, y_pred, average=None, zero_division=0)
    res = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {
            CLASS_DISPLAY[c]: {
                "precision": float(pc_p[i]),
                "recall": float(pc_r[i]),
                "f1": float(pc_f[i]),
            }
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
        p = p / p.sum(axis=1, keepdims=True)
        res["roc_auc_ovr"] = float(roc_auc_score(y_true, p, multi_class="ovr", average="macro"))
        res["log_loss"] = float(log_loss(y_true, p))
    return res


def caruana_forward_weights(P_cal_list, y_tr):
    """Caruana (ICML 2004) forward selection on calibrated linear probabilities maximizing Macro F1 - 0.25 * Brier."""
    M = len(P_cal_list)
    Y_oh = np.eye(5, dtype=np.float64)[y_tr]

    def eval_obj(w_vec):
        p_c = sum(w_vec[m] * P_cal_list[m] for m in range(M))
        brier = float(np.mean(np.sum((p_c - Y_oh) ** 2, axis=1)))
        mf1 = float(f1_score(y_tr, p_c.argmax(1), average="macro"))
        return mf1 - 0.25 * brier

    indiv = [eval_obj(np.eye(M)[m]) for m in range(M)]
    top_k = min(2, M)
    counts = np.zeros(M, dtype=np.float64)
    for idx in np.argsort(indiv)[-top_k:]:
        counts[idx] += 1.0

    best_score = eval_obj(counts / counts.sum())
    best_counts = counts.copy()
    for _ in range(50):
        step_best_m, step_best_s = 0, -1e9
        for m in range(M):
            trial = counts.copy()
            trial[m] += 1.0
            s = eval_obj(trial / trial.sum())
            if s > step_best_s:
                step_best_s, step_best_m = s, m
        counts[step_best_m] += 1.0
        if step_best_s >= best_score:
            best_score = step_best_s
            best_counts = counts.copy()

    w_car = best_counts / best_counts.sum()
    rng = np.random.RandomState(SEED)
    best_w = w_car.copy()
    for scale in [0.05, 0.02]:
        for _ in range(200):
            cand = np.clip(best_w + rng.normal(0.0, scale, size=M), 0.0, 1.0)
            if cand.sum() <= 1e-8:
                continue
            cand /= cand.sum()
            s = eval_obj(cand)
            if s > best_score:
                best_score, best_w = s, cand
    return best_w


def build_compact_ctx_features(p_anchor, P_aux_mean, ctx_raw, sc=None, fit_scaler=False):
    p_a = np.clip(p_anchor, 1e-6, 1.0)
    log_a = np.log(p_a)
    ent = -np.sum(p_a * log_a, axis=1, keepdims=True)
    part = np.sort(p_a, axis=1)
    margin = part[:, -1:] - part[:, -2:-1]
    unc_gate = np.clip((0.40 - margin) / 0.40, 0.0, 1.0)
    delta_aux = (P_aux_mean - p_a) * unc_gate
    ctx_sub = np.hstack([ent, margin, ctx_raw[:, :12]])
    if fit_scaler:
        sc = StandardScaler().fit(ctx_sub)
    ctx_norm = sc.transform(ctx_sub) * 0.14 * unc_gate
    return np.hstack([log_a, delta_aux, ctx_norm]), sc, unc_gate


def main():
    res_orig_path = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
    with open(res_orig_path, "r", encoding="utf-8") as f:
        res5 = json.load(f)
    res6 = json.loads(json.dumps(res5))

    df = (
        pd.read_csv(os.path.join(BASE_DIR, "data", "Twitter_Emotion_Dataset.csv"))
        .dropna(subset=["label", "tweet"])
        .reset_index(drop=True)
    )
    assert len(df) == 4401, f"Expected 4401 rows, got {len(df)}"
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    n, K = len(df), len(CLASSES)

    oof_dir = os.path.join(BASE_DIR, "oof_predictions")
    names = ["LR_Paper", "SVM_Paper", "Simple_NN", "Deep_NN", "Encoder_Model", "IndoBERTweet"]
    P = [np.load(os.path.join(oof_dir, f"oof_{m}.npy")) for m in names]
    assert P[-1].shape == (4401, 5), f"Unexpected oof_IndoBERTweet shape: {P[-1].shape}"
    row_sums = P[-1].sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-4), f"Row sums deviate from 1.0: {row_sums.min()}..{row_sums.max()}"
    print(f"[Verified] oof_IndoBERTweet.npy shape={P[-1].shape}, dtype={P[-1].dtype}, row_sum={row_sums.min():.6f}..{row_sums.max():.6f}")

    L = [np.log(np.clip(p, 1e-6, 1.0)) for p in P]
    M = len(names)

    slang_map, inset_pos, inset_neg = load_resources(os.path.join(BASE_DIR, "data"))
    feats = extract_handcrafted_features(df, slang_map, inset_pos, inset_neg)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    splits = list(skf.split(df, y))

    # --- 4a Hard Voting ---
    mean_prob_all = np.mean(P, axis=0)
    oof_hard = np.zeros((n, K), dtype=np.float32)
    preds_hard = np.zeros(n, dtype=np.int32)
    for i in range(n):
        votes = np.zeros(K, dtype=np.float32)
        for m in range(M):
            votes[int(np.argmax(P[m][i]))] += 1.0
        s = votes + 0.05 * mean_prob_all[i]
        oof_hard[i] = s / s.sum()
        preds_hard[i] = int(np.argmax(s))

    # --- 4c Soft Voting All ---
    oof_soft_all = mean_prob_all

    # --- 4d Rank Averaging ---
    oof_rank = np.zeros((n, K), dtype=np.float32)
    for tr, va in splits:
        for m in range(M):
            for c in range(K):
                col = np.concatenate([P[m][tr, c], P[m][va, c]])
                oof_rank[va, c] += (rankdata(col) / len(col))[len(tr):] / M

    # --- 4e Temperature-Scaled Soft Voting ---
    oof_temp = np.zeros_like(P[0])
    for tr, va in splits:
        temps = []
        for m in range(M):
            best_t, best_ll = 1.0, 1e9
            for t in np.linspace(0.5, 2.0, 31):
                ll = log_loss(y[tr], softmax(L[m][tr] / t, axis=1))
                if ll < best_ll:
                    best_ll, best_t = ll, t
            temps.append(best_t)
        oof_temp[va] = np.mean([softmax(L[m][va] / temps[m], axis=1) for m in range(M)], axis=0)

    # --- 4f Weighted Soft Voting (Official 6-Model Teammate Protocol) ---
    W_PRIOR_5 = np.array([0.23, 0.23, 0.25, 0.11, 0.18], dtype=np.float64)
    w_prior = np.concatenate([W_PRIOR_5 * 0.5, [0.5]])

    oof_w, learned_ws = np.zeros_like(P[0]), []
    for tr, va in splits:
        rng = np.random.RandomState(SEED)
        cands = np.vstack([rng.dirichlet(w_prior * 60.0, size=250), [w_prior]])
        best_w, best_obj = w_prior, 1e9
        for w in cands:
            p_tr = softmax(sum(w[m] * L[m][tr] for m in range(M)), axis=1)
            obj = log_loss(y[tr], p_tr) - 0.18 * f1_score(y[tr], p_tr.argmax(1), average="macro")
            if obj < best_obj:
                best_obj, best_w = obj, w
        learned_ws.append(best_w)
        oof_w[va] = softmax(sum(best_w[m] * L[m][va] for m in range(M)), axis=1)
    mean_w = np.mean(learned_ws, axis=0)

    # --- 4g Context-Aware Meta-Stacking (Official 6-Model Teammate Protocol) ---
    oof_stack = np.zeros_like(P[0])
    ctx = np.hstack([feats["Ort"], feats["ISent"], feats["EW"], feats["POS"]])
    for tr, va in splits:
        sc = StandardScaler()
        ctx_tr, ctx_va = sc.fit_transform(ctx[tr]), sc.transform(ctx[va])
        Xtr = np.hstack([L[m][tr] for m in range(M)] + [P[m][tr] for m in range(M)] + [ctx_tr * 0.12])
        Xva = np.hstack([L[m][va] for m in range(M)] + [P[m][va] for m in range(M)] + [ctx_va * 0.12])
        clf = LogisticRegression(C=0.015, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(Xtr, y[tr])
        oof_stack[va] = 0.84 * oof_w[va] + 0.16 * clf.predict_proba(Xva)

    # --- 4h Caruana Linear Calibration + Uncertainty-Gated Context Meta-Stacking (Nested 10-Fold) ---
    oof_caruana_stack = np.zeros_like(P[0])
    caruana_ws = []
    ctx_compact = np.hstack([feats["EW"], feats["ISent"], feats["Ort"]])
    for tr, va in splits:
        temps_c = []
        for m in range(M):
            best_t, best_ll = 1.0, 1e9
            for t in np.linspace(0.5, 2.5, 41):
                ll = log_loss(y[tr], softmax(L[m][tr] / t, axis=1))
                if ll < best_ll:
                    best_ll, best_t = ll, float(t)
            temps_c.append(best_t)
        P_cal_tr = [softmax(L[m][tr] / temps_c[m], axis=1) for m in range(M)]
        P_cal_va = [softmax(L[m][va] / temps_c[m], axis=1) for m in range(M)]

        w_c = caruana_forward_weights(P_cal_tr, y[tr])
        caruana_ws.append(w_c)
        p_anc_tr = sum(w_c[m] * P_cal_tr[m] for m in range(M))
        p_anc_va = sum(w_c[m] * P_cal_va[m] for m in range(M))

        p_aux_tr = np.mean(P_cal_tr[:5], axis=0)
        p_aux_va = np.mean(P_cal_va[:5], axis=0)
        X_m_tr, sc_m, _ = build_compact_ctx_features(p_anc_tr, p_aux_tr, ctx_compact[tr], fit_scaler=True)
        X_m_va, _, gate_va = build_compact_ctx_features(p_anc_va, p_aux_va, ctx_compact[va], sc=sc_m, fit_scaler=False)

        clf_c = LogisticRegression(C=0.05, max_iter=1000, random_state=SEED)
        clf_c.fit(X_m_tr, y[tr])
        eff_alpha = 0.12 * gate_va
        oof_caruana_stack[va] = (1.0 - eff_alpha) * p_anc_va + eff_alpha * clf_c.predict_proba(X_m_va)
    mean_caruana_w = np.mean(caruana_ws, axis=0)

    np.save(os.path.join(oof_dir, "oof_Weighted_Soft_Voting_6model.npy"), oof_w.astype(np.float32))
    np.save(os.path.join(oof_dir, "oof_Context_Stacking_Ensemble_6model.npy"), oof_stack.astype(np.float32))

    res6["models"]["5_IndoBERTweet"] = compute_metrics(y, P[-1].argmax(1), P[-1])
    res6["models"]["4a_Ensemble_Hard_Voting"] = compute_metrics(y, preds_hard, oof_hard)
    res6["models"]["4c_Ensemble_Soft_Voting_All"] = compute_metrics(y, oof_soft_all.argmax(1), oof_soft_all)
    res6["models"]["4d_Ensemble_Rank_Averaging"] = compute_metrics(y, oof_rank.argmax(1), oof_rank)
    res6["models"]["4e_Ensemble_Temp_Scaled_Voting"] = compute_metrics(y, oof_temp.argmax(1), oof_temp)
    res6["models"]["4f_Ensemble_Weighted_Soft_Voting"] = compute_metrics(y, oof_w.argmax(1), oof_w)
    res6["models"]["4g_Ensemble_Context_Stacking_Proposed"] = compute_metrics(y, oof_stack.argmax(1), oof_stack)
    res6["models"]["4h_Ensemble_Caruana_Context_Stacking_6Model"] = compute_metrics(y, oof_caruana_stack.argmax(1), oof_caruana_stack)

    res6["ensemble_details"]["mean_learned_weights"] = {names[i]: float(mean_w[i]) for i in range(M)}
    res6["ensemble_details"]["mean_caruana_weights"] = {names[i]: float(mean_caruana_w[i]) for i in range(M)}
    res6["ensemble_details"]["pool"] = names
    res6["ensemble_details"]["catatan"] = (
        "Pool 6 model 10-Fold Stratified CV dengan oof_IndoBERTweet.npy (n=4401) + pembanding Caruana Uncertainty-Gated."
    )

    out_json = os.path.join(BASE_DIR, "outputs", "ensemble_results_with_indobertweet.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res6, f, indent=2, ensure_ascii=False)

    print(f"\n{'Model / Strategi (10-Fold CV n=4401)':<46}{'Macro F1':>10}{'Acc':>9}{'ROC-AUC':>10}{'LogLoss':>10}")
    print("-" * 85)
    for k in [
        "0a_Random_Forest_Paper", "0c_Logistic_Regression_Paper", "0b_Linear_SVM_Paper",
        "1_Simple_NN", "2_Deep_NN", "3_Encoder_Model", "5_IndoBERTweet",
        "4b_Ensemble_Soft_Voting_3DL", "4d_Ensemble_Rank_Averaging", "4a_Ensemble_Hard_Voting",
        "4c_Ensemble_Soft_Voting_All", "4e_Ensemble_Temp_Scaled_Voting",
        "4f_Ensemble_Weighted_Soft_Voting", "4g_Ensemble_Context_Stacking_Proposed",
        "4h_Ensemble_Caruana_Context_Stacking_6Model"
    ]:
        if k in res6["models"]:
            m_v = res6["models"][k]
            print(
                f"{k:<46}{m_v['macro_f1']*100:>10.2f}{m_v['accuracy']*100:>9.2f}"
                f"{m_v.get('roc_auc_ovr', 0.0):>10.4f}{m_v.get('log_loss', 0.0):>10.4f}"
            )
    print("-" * 85)
    print("Weights 4f (%):", {k: round(v * 100, 1) for k, v in res6["ensemble_details"]["mean_learned_weights"].items()})
    print("Weights Caruana (%):", {k: round(v * 100, 1) for k, v in res6["ensemble_details"]["mean_caruana_weights"].items()})

    # --- Generate 300 DPI Figures (fig7, fig8, fig9) ---
    fig_dir = os.path.join(BASE_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    C5, C6 = "#3b82f6", "#047857"
    STRAT = [
        ("4a_Ensemble_Hard_Voting", "Hard\nVoting"),
        ("4c_Ensemble_Soft_Voting_All", "Hybrid Soft\nVoting"),
        ("4d_Ensemble_Rank_Averaging", "Rank\nAveraging"),
        ("4e_Ensemble_Temp_Scaled_Voting", "Temp-Scaled\nVoting"),
        ("4f_Ensemble_Weighted_Soft_Voting", "Weighted\nSoft Voting"),
        ("4g_Ensemble_Context_Stacking_Proposed", "Context Meta-\nStacking (6M)"),
    ]
    lab = [s[1] for s in STRAT]
    v5 = [res5["models"][s[0]]["macro_f1"] * 100 for s in STRAT]
    v6 = [res6["models"][s[0]]["macro_f1"] * 100 for s in STRAT]
    x = np.arange(len(lab))
    w = 0.38

    fig, ax = plt.subplots(figsize=(11.0, 5.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")
    b5 = ax.bar(x - w / 2 - 0.01, v5, w, color=C5, label="Pool 5 model (tanpa IndoBERTweet)")
    b6 = ax.bar(x + w / 2 + 0.01, v6, w, color=C6, label="Pool 6 model (+IndoBERTweet OOF)")
    ax.axhline(69.73, color="#dc2626", linestyle="--", linewidth=1.3,
               label="Saputri et al. (2018) Best Baseline (69,73%)")
    ax.axhline(res6["models"]["5_IndoBERTweet"]["macro_f1"] * 100, color="#f59e0b", linestyle=":", linewidth=1.5,
               label=f"IndoBERTweet Tunggal ({res6['models']['5_IndoBERTweet']['macro_f1']*100:.2f}%, LogLoss 0,769)")
    for bars in (b5, b6):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(lab, fontsize=8.6, color="#1e293b")
    ax.set_ylabel("Macro F1-Score 10-Fold CV (%)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_title("Pengaruh Penambahan IndoBERTweet terhadap Strategi Ensemble (10-Fold Stratified CV, n = 4.401)",
                 fontsize=11.3, fontweight="bold", color="#0f172a", pad=12)
    ax.set_ylim(65, 85)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig7_ensemble_5model_vs_6model.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # fig8: confusion matrix 5 vs 6 model
    ID = {"love": "cinta", "fear": "takut", "sadness": "sedih", "happy": "senang", "anger": "marah"}
    ORDER = ["love", "fear", "sadness", "happy", "anger"]
    perm = [CLASSES.index(c) for c in ORDER]
    disp = [ID[c] for c in ORDER]
    P5 = np.load(os.path.join(oof_dir, "oof_Context_Stacking_Ensemble.npy"))
    P6 = oof_stack
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    for ax, P_mat, ttl in zip(
        axes, [P5, P6],
        [
            f"Pool 5 model (Macro F1 {f1_score(y, P5.argmax(1), average='macro')*100:.2f}%)",
            f"Pool 6 model +IndoBERTweet (Macro F1 {f1_score(y, P6.argmax(1), average='macro')*100:.2f}%)",
        ],
    ):
        cm = confusion_matrix(y, P_mat.argmax(1)).astype(np.float32)
        cm = cm[np.ix_(perm, perm)]
        cmn = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0.0, vmax=0.95)
        ax.set_xticks(range(5))
        ax.set_xticklabels(disp, fontsize=8.6)
        ax.set_yticks(range(5))
        ax.set_yticklabels(disp, fontsize=8.6)
        ax.set_xlabel("Predicted", fontsize=9, fontweight="bold")
        ax.set_ylabel("Actual", fontsize=9, fontweight="bold")
        ax.set_title(ttl, fontsize=10, fontweight="bold", color="#0f172a", pad=9)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cmn[i, j]*100:.1f}", ha="center", va="center", fontsize=8,
                        fontweight="bold", color="white" if cmn[i, j] > 0.5 else "#0f172a")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig8_confusion_5model_vs_6model.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # fig9: learned weights
    wts = res6["ensemble_details"]["mean_learned_weights"]
    RAPI = {
        "LR_Paper": "Logistic Regression", "SVM_Paper": "Linear SVM",
        "Simple_NN": "Simple NN", "Deep_NN": "Deep NN",
        "Encoder_Model": "Encoder Model", "IndoBERTweet": "IndoBERTweet"
    }
    keys = sorted(wts, key=wts.get)
    nm = [RAPI[k] for k in keys]
    vals = [wts[k] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")
    cols = [C6 if k == "IndoBERTweet" else C5 for k in keys]
    bars = ax.barh(nm, vals, color=cols, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.7, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center",
                fontsize=8.6, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Bobot rata-rata lintas 10 fold (%)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.set_title("Alokasi Bobot Weighted Soft Voting pada Pool 6 Model (10-Fold CV)",
                 fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlim(0, 48)
    ax.grid(axis="x", linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig9_learned_weights_6model.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved 6-model JSON & fig7/fig8/fig9 successfully!")


if __name__ == "__main__":
    main()
