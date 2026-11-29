#!/usr/bin/env python3
"""
Local GPU Runner for IndoBERTweet Fine-Tuned + Linguistic Feature Fusion
Faithfully replicates `IndoBERTweet_Fusion_FINAL.ipynb` on local NVIDIA CUDA GPU (e.g., RTX 3050 4GB)
and exports consolidated `.npy` probability matrices for BOTH Validation (n=440) and Test (n=440)
so that Soft Voting, Weighted Soft Voting, Temperature Scaling, and Context-Aware Meta-Stacking
can be trained & calibrated strictly without any test-set leakage.

Outputs saved to `indo_emotion_ensemble/indobertweet_probs/`:
  - Per-seed matrices: `probs_<config>_seed<s>.npy` & `val_probs_<config>_seed<s>.npy`  shape=(440, 5)
  - Consolidated 5-seed mean matrices (matching `README_ENSEMBLE.md`):
      * `prob_test_1_baseline.npy`, `prob_val_1_baseline.npy`
      * `prob_test_2_ortho.npy`,    `prob_val_2_ortho.npy`
      * `prob_test_3_lexicon.npy`,  `prob_val_3_lexicon.npy`
      * `prob_test_4_ortho+lex+focal.npy`, `prob_val_4_ortho+lex+focal.npy`
      * `y_val_true.npy`, `y_test_true.npy`  shape=(440,)
  - Summary metrics & training curves: `indobertweet_local_summary.json`, `ringkasan.csv`

Class order (alphabetical, matching `IndoBERTweet_Fusion_FINAL.ipynb` & `README_ENSEMBLE.md`):
  0: anger, 1: fear, 2: happy, 3: love, 4: sadness
"""
import os
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

import re
import json
import time
import copy
import random
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDONLU_DIR = os.path.join(DATA_DIR, "indonlu")
OUT_DIR = os.path.join(BASE_DIR, "indobertweet_probs")
os.makedirs(INDONLU_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

CFG = {
    "model_name":   "indolem/indobertweet-base-uncased",
    "max_len":      64,
    "batch_size":   32,
    "lr":           2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "epochs":       10,
    "patience":     3,
    "dropout":      0.1,
    "feat_hidden":  32,
    "grad_clip":    1.0,
    "focal_gamma":  2.0,
    "seeds":        [42, 43, 44, 45, 46],
}

LABELS = ["anger", "fear", "happy", "love", "sadness"]
L2I = {l: i for i, l in enumerate(LABELS)}

ORTHO_NAMES = [
    "rasio_kapital", "kata_allcaps", "n_seru", "n_tanya",
    "huruf_berulang", "n_kata", "n_karakter"
]
LEX_NAMES = ["inset_sum", "inset_mean", "n_pos", "n_neg"]


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_indonlu_splits():
    base_url = "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/emot_emotion-twitter"
    splits = {}
    for split_key, fname in [
        ("train", "train_preprocess.csv"),
        ("val", "valid_preprocess.csv"),
        ("test", "test_preprocess.csv"),
    ]:
        local_csv = os.path.join(INDONLU_DIR, fname)
        if not os.path.exists(local_csv):
            print(f"Downloading IndoNLU {fname} -> {local_csv}")
            df_dl = pd.read_csv(f"{base_url}/{fname}")
            df_dl.to_csv(local_csv, index=False, encoding="utf-8")
        df = pd.read_csv(local_csv)
        df["y"] = df["label"].map(L2I).astype(int)
        splits[split_key] = df
    return splits["train"], splits["val"], splits["test"]


def load_inset_lexicon():
    inset = {}
    pos_path = os.path.join(DATA_DIR, "inset_positive.tsv")
    neg_path = os.path.join(DATA_DIR, "inset_negative.tsv")
    if os.path.exists(pos_path) and os.path.exists(neg_path):
        for path in [pos_path, neg_path]:
            lex = pd.read_csv(path, sep="\t")
            for w, s in zip(lex["word"], lex["weight"]):
                inset[str(w).lower()] = float(s)
        print(f"Loaded local InSet lexicon: {len(inset)} words")
    else:
        for fn in ["positive.tsv", "negative.tsv"]:
            url = f"https://raw.githubusercontent.com/fajri91/InSet/master/{fn}"
            lex = pd.read_csv(url, sep="\t")
            for w, s in zip(lex["word"], lex["weight"]):
                inset[str(w).lower()] = float(s)
        print(f"Downloaded InSet lexicon: {len(inset)} words")
    return inset


def ortho_features(text: str):
    words = text.split()
    n_w = max(len(words), 1)
    letters = [c for c in text if c.isalpha()]
    caps = sum(1 for c in letters if c.isupper())
    allcaps = sum(1 for w in words if len(w) > 2 and w.isupper() and w.isalpha())
    elong = len(re.findall(r"([a-zA-Z])\1{2,}", text))
    return [
        caps / max(len(letters), 1),
        allcaps / n_w,
        text.count("!"),
        text.count("?"),
        elong,
        n_w,
        len(text),
    ]


def lex_features(text: str, inset: dict):
    if not inset:
        return [0.0, 0.0, 0.0, 0.0]
    toks = re.findall(r"[a-zA-Z']+", text.lower())
    scores = [inset[t] for t in toks if t in inset]
    if not scores:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        float(sum(scores)),
        float(sum(scores) / len(scores)),
        float(sum(1 for s in scores if s > 0)),
        float(sum(1 for s in scores if s < 0)),
    ]


def build_features(df: pd.DataFrame, use_ortho: bool, use_lex: bool, inset: dict):
    cols = []
    if use_ortho:
        cols.append(np.array([ortho_features(str(t)) for t in df["tweet"]], dtype=np.float32))
    if use_lex:
        cols.append(np.array([lex_features(str(t), inset) for t in df["tweet"]], dtype=np.float32))
    if not cols:
        return np.zeros((len(df), 0), dtype=np.float32)
    return np.concatenate(cols, axis=1)


class EmotDataset(Dataset):
    def __init__(self, enc_ids, enc_mask, feats, y):
        self.ids = enc_ids
        self.mask = enc_mask
        self.feats = torch.tensor(feats, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.ids[i], self.mask[i], self.feats[i], self.y[i]


class IndoBERTweetFusion(nn.Module):
    """IndoBERTweet fine-tuned penuh, dengan jalur fitur linguistik opsional."""
    def __init__(self, model_name: str, n_feat: int, n_classes: int = 5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, use_safetensors=False, local_files_only=True)
        hidden = self.encoder.config.hidden_size
        self.n_feat = n_feat

        if n_feat > 0:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_feat, CFG["feat_hidden"]),
                nn.ReLU(),
                nn.Dropout(CFG["dropout"]),
            )
            fused = hidden + CFG["feat_hidden"]
        else:
            fused = hidden

        self.dropout = nn.Dropout(CFG["dropout"])
        self.classifier = nn.Linear(fused, n_classes)

    def forward(self, ids, mask, feats):
        out = self.encoder(input_ids=ids, attention_mask=mask)
        cls = out.last_hidden_state[:, 0]
        if self.n_feat > 0:
            cls = torch.cat([cls, self.feat_branch(feats)], dim=1)
        return self.classifier(self.dropout(cls))


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits.float(), target, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


@torch.no_grad()
def evaluate(model, loader, device, use_amp: bool):
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    for ids, mask, feats, y in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        feats = feats.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(ids, mask, feats)
        logits_fp32 = logits.float()
        loss_sum += F.cross_entropy(logits_fp32, y, reduction="sum").item()
        n += y.size(0)
        probs.append(torch.softmax(logits_fp32, dim=-1).cpu())
        ys.append(y.cpu())
    probs = torch.cat(probs).numpy().astype(np.float32)
    ys = torch.cat(ys).numpy()
    preds = probs.argmax(1)
    return {
        "loss": float(loss_sum / n),
        "acc": float(accuracy_score(ys, preds)),
        "f1": float(f1_score(ys, preds, average="macro")),
        "probs": probs,
        "y": ys,
        "pred": preds,
    }


def run_once(
    cfg_name: str,
    model_name: str,
    tok_cache: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    inset: dict,
    use_ortho: bool,
    use_lex: bool,
    use_focal: bool,
    seed: int,
    device: torch.device,
    use_amp: bool,
    verbose: bool = False,
):
    set_seed(seed)

    Xtr = build_features(train_df, use_ortho, use_lex, inset)
    Xva = build_features(val_df, use_ortho, use_lex, inset)
    Xte = build_features(test_df, use_ortho, use_lex, inset)

    if Xtr.shape[1] > 0:
        sc = StandardScaler().fit(Xtr)
        Xtr = sc.transform(Xtr).astype(np.float32)
        Xva = sc.transform(Xva).astype(np.float32)
        Xte = sc.transform(Xte).astype(np.float32)

    g = torch.Generator()
    g.manual_seed(seed)

    tr_ds = EmotDataset(tok_cache["tr_ids"], tok_cache["tr_mask"], Xtr, train_df["y"].values)
    va_ds = EmotDataset(tok_cache["va_ids"], tok_cache["va_mask"], Xva, val_df["y"].values)
    te_ds = EmotDataset(tok_cache["te_ids"], tok_cache["te_mask"], Xte, test_df["y"].values)

    tr = DataLoader(tr_ds, batch_size=CFG["batch_size"], shuffle=True, generator=g)
    va = DataLoader(va_ds, batch_size=64, shuffle=False)
    te = DataLoader(te_ds, batch_size=64, shuffle=False)

    model = IndoBERTweetFusion(model_name=model_name, n_feat=Xtr.shape[1]).to(device)
    crit = FocalLoss(CFG["focal_gamma"]) if use_focal else nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])

    total = len(tr) * CFG["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(total * CFG["warmup_ratio"]), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, wait = -1.0, None, 0
    history = []

    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for ids, mask, feats, y in tr:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            feats = feats.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                logits = model(ids, mask, feats)
                loss = crit(logits.float(), y)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()

            tl += loss.item() * y.size(0)
            tn += y.size(0)
            tc += (logits.detach().argmax(1) == y).sum().item()

        v = evaluate(model, va, device, use_amp)
        history.append({
            "epoch": ep,
            "train_loss": float(tl / tn),
            "train_acc": float(tc / tn),
            "val_loss": v["loss"],
            "val_acc": v["acc"],
            "val_f1": v["f1"],
        })
        if verbose:
            print(
                f"    ep{ep:02d} train_loss {tl/tn:.4f} acc {tc/tn:.4f} | "
                f"val_loss {v['loss']:.4f} acc {v['acc']:.4f} f1 {v['f1']:.4f}",
                flush=True,
            )

        if v["f1"] > best_f1:
            best_f1 = v["f1"]
            best_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= CFG["patience"]:
                if verbose:
                    print(f"    early stopping at epoch {ep}", flush=True)
                break

    model.load_state_dict(best_state)
    v_best = evaluate(model, va, device, use_amp)
    t_best = evaluate(model, te, device, use_amp)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return v_best, t_best, history


def tokenize_splits(tokenizer, train_df, val_df, test_df):
    enc_tr = tokenizer(
        train_df["tweet"].astype(str).tolist(),
        padding="max_length", truncation=True, max_length=CFG["max_len"], return_tensors="pt"
    )
    enc_va = tokenizer(
        val_df["tweet"].astype(str).tolist(),
        padding="max_length", truncation=True, max_length=CFG["max_len"], return_tensors="pt"
    )
    enc_te = tokenizer(
        test_df["tweet"].astype(str).tolist(),
        padding="max_length", truncation=True, max_length=CFG["max_len"], return_tensors="pt"
    )
    return {
        "tr_ids": enc_tr["input_ids"], "tr_mask": enc_tr["attention_mask"],
        "va_ids": enc_va["input_ids"], "va_mask": enc_va["attention_mask"],
        "te_ids": enc_te["input_ids"], "te_mask": enc_te["attention_mask"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-amp", action="store_true", help="Disable FP16 mixed precision")
    parser.add_argument("--force", action="store_true", help="Re-run even if per-seed .npy already exists")
    parser.add_argument("--include-indobert", action="store_true", help="Also extract IndoBERT base-p1 5-seed probs")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name}) | FP16 AMP: {use_amp}", flush=True)

    train_df, val_df, test_df = load_indonlu_splits()
    print(f"IndoNLU Splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}", flush=True)

    # Save ground-truth arrays matching README_ENSEMBLE.md
    np.save(os.path.join(OUT_DIR, "y_val_true.npy"), val_df["y"].values.astype(np.int64))
    np.save(os.path.join(OUT_DIR, "y_test_true.npy"), test_df["y"].values.astype(np.int64))

    inset = load_inset_lexicon()

    print(f"Loading tokenizer & pre-tokenizing tweets for {CFG['model_name']}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"], local_files_only=True)
    tok_cache = tokenize_splits(tokenizer, train_df, val_df, test_df)

    # Warm-up load of base encoder weights once before timing seeds
    _ = AutoModel.from_pretrained(CFG["model_name"], use_safetensors=False, local_files_only=True)

    configs = [
        ("1_baseline",        False, False, False),
        ("2_ortho",           True,  False, False),
        ("3_lexicon",         False, True,  False),
        ("4_ortho+lex+focal", True,  True,  True),
    ]

    summary_rows = []
    histories = {}

    for name, use_o, use_l, use_f in configs:
        print(f"\n=== Configuration: {name} (ortho={use_o}, lex={use_l}, focal={use_f}) ===", flush=True)
        va_seed_probs, te_seed_probs = [], []
        va_f1s, te_f1s, te_accs = [], [], []

        for seed in CFG["seeds"]:
            p_te_path = os.path.join(OUT_DIR, f"probs_{name}_seed{seed}.npy")
            p_va_path = os.path.join(OUT_DIR, f"val_probs_{name}_seed{seed}.npy")

            if (not args.force) and os.path.exists(p_te_path) and os.path.exists(p_va_path):
                p_va_s = np.load(p_va_path)
                p_te_s = np.load(p_te_path)
                f1_va_s = float(f1_score(val_df["y"].values, p_va_s.argmax(1), average="macro"))
                f1_te_s = float(f1_score(test_df["y"].values, p_te_s.argmax(1), average="macro"))
                acc_te_s = float(accuracy_score(test_df["y"].values, p_te_s.argmax(1)))
                print(f"  [Cached] seed {seed}: val_F1={f1_va_s:.4f} | test_F1={f1_te_s:.4f}  test_acc={acc_te_s:.4f}", flush=True)
            else:
                ts = time.time()
                v_res, t_res, hist = run_once(
                    cfg_name=name,
                    model_name=CFG["model_name"],
                    tok_cache=tok_cache,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    inset=inset,
                    use_ortho=use_o,
                    use_lex=use_l,
                    use_focal=use_f,
                    seed=seed,
                    device=device,
                    use_amp=use_amp,
                    verbose=(seed == CFG["seeds"][0]),
                )
                p_va_s = v_res["probs"]
                p_te_s = t_res["probs"]
                np.save(p_va_path, p_va_s)
                np.save(p_te_path, p_te_s)
                if seed == CFG["seeds"][0]:
                    histories[name] = hist
                f1_va_s, f1_te_s, acc_te_s = v_res["f1"], t_res["f1"], t_res["acc"]
                print(
                    f"  seed {seed} ({time.time()-ts:.1f}s): val_F1={f1_va_s:.4f} | "
                    f"test_F1={f1_te_s:.4f}  test_acc={acc_te_s:.4f}",
                    flush=True,
                )

            va_seed_probs.append(p_va_s)
            te_seed_probs.append(p_te_s)
            va_f1s.append(f1_va_s)
            te_f1s.append(f1_te_s)
            te_accs.append(acc_te_s)

        # Save consolidated 5-seed mean probabilities (exact README_ENSEMBLE.md spec!)
        mean_va = np.mean(va_seed_probs, axis=0).astype(np.float32)
        mean_te = np.mean(te_seed_probs, axis=0).astype(np.float32)
        np.save(os.path.join(OUT_DIR, f"prob_val_{name}.npy"), mean_va)
        np.save(os.path.join(OUT_DIR, f"prob_test_{name}.npy"), mean_te)

        ens_seed_va_f1 = float(f1_score(val_df["y"].values, mean_va.argmax(1), average="macro"))
        ens_seed_te_f1 = float(f1_score(test_df["y"].values, mean_te.argmax(1), average="macro"))
        ens_seed_te_acc = float(accuracy_score(test_df["y"].values, mean_te.argmax(1)))

        print(
            f"  --> Consolidated 5-Seed Mean ({name}): "
            f"Single-Seed F1 = {np.mean(te_f1s)*100:.2f} ± {np.std(te_f1s)*100:.2f}% | "
            f"5-Seed Avg Prob F1 = {ens_seed_te_f1*100:.2f}% (Acc = {ens_seed_te_acc*100:.2f}%)",
            flush=True,
        )

        summary_rows.append({
            "konfigurasi": name,
            "val_f1_mean": float(np.mean(va_f1s)),
            "f1_mean": float(np.mean(te_f1s)),
            "f1_std": float(np.std(te_f1s)),
            "acc_mean": float(np.mean(te_accs)),
            "acc_std": float(np.std(te_accs)),
            "prob_avg_val_f1": ens_seed_va_f1,
            "prob_avg_test_f1": ens_seed_te_f1,
            "prob_avg_test_acc": ens_seed_te_acc,
        })

    if args.include_indobert:
        ib_name = "IndoBERT_base_p1"
        ib_hf = "indobenchmark/indobert-base-p1"
        print(f"\n=== Extra Encoder: {ib_name} ({ib_hf}) ===", flush=True)
        tok_ib = AutoTokenizer.from_pretrained(ib_hf)
        cache_ib = tokenize_splits(tok_ib, train_df, val_df, test_df)
        _ = AutoModel.from_pretrained(ib_hf, use_safetensors=False)
        va_ib, te_ib, f1_ib, acc_ib = [], [], [], []
        for seed in CFG["seeds"]:
            p_te_path = os.path.join(OUT_DIR, f"probs_{ib_name}_seed{seed}.npy")
            p_va_path = os.path.join(OUT_DIR, f"val_probs_{ib_name}_seed{seed}.npy")
            if (not args.force) and os.path.exists(p_te_path) and os.path.exists(p_va_path):
                p_va_s, p_te_s = np.load(p_va_path), np.load(p_te_path)
            else:
                ts = time.time()
                v_res, t_res, _ = run_once(
                    cfg_name=ib_name, model_name=ib_hf, tok_cache=cache_ib,
                    train_df=train_df, val_df=val_df, test_df=test_df, inset=inset,
                    use_ortho=False, use_lex=False, use_focal=False,
                    seed=seed, device=device, use_amp=use_amp, verbose=(seed == CFG["seeds"][0])
                )
                p_va_s, p_te_s = v_res["probs"], t_res["probs"]
                np.save(p_va_path, p_va_s)
                np.save(p_te_path, p_te_s)
                print(f"  seed {seed} ({time.time()-ts:.1f}s): test_F1={t_res['f1']:.4f}", flush=True)
            va_ib.append(p_va_s)
            te_ib.append(p_te_s)
            f1_ib.append(float(f1_score(test_df["y"].values, p_te_s.argmax(1), average="macro")))
            acc_ib.append(float(accuracy_score(test_df["y"].values, p_te_s.argmax(1))))
        mean_va_ib = np.mean(va_ib, axis=0).astype(np.float32)
        mean_te_ib = np.mean(te_ib, axis=0).astype(np.float32)
        np.save(os.path.join(OUT_DIR, f"prob_val_{ib_name}.npy"), mean_va_ib)
        np.save(os.path.join(OUT_DIR, f"prob_test_{ib_name}.npy"), mean_te_ib)
        summary_rows.append({
            "konfigurasi": ib_name,
            "val_f1_mean": float(f1_score(val_df["y"].values, mean_va_ib.argmax(1), average="macro")),
            "f1_mean": float(np.mean(f1_ib)),
            "f1_std": float(np.std(f1_ib)),
            "acc_mean": float(np.mean(acc_ib)),
            "acc_std": float(np.std(acc_ib)),
            "prob_avg_val_f1": float(f1_score(val_df["y"].values, mean_va_ib.argmax(1), average="macro")),
            "prob_avg_test_f1": float(f1_score(test_df["y"].values, mean_te_ib.argmax(1), average="macro")),
            "prob_avg_test_acc": float(accuracy_score(test_df["y"].values, mean_te_ib.argmax(1))),
        })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(os.path.join(OUT_DIR, "ringkasan.csv"), index=False)

    out_json = {
        "device": gpu_name,
        "fp16_amp": use_amp,
        "labels": LABELS,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": summary_rows,
        "histories": histories,
    }
    with open(os.path.join(OUT_DIR, "indobertweet_local_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    print(f"\nAll .npy probability matrices exported to: {OUT_DIR} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
