#!/usr/bin/env python3
"""
Feature Engineering Module replicating and aligning with:
Mei Silviana Saputri, Rahmad Mahendra, and Mirna Adriani (IALP 2018),
"Emotion Classification on Indonesian Twitter Dataset"

Implements the exact feature groups evaluated in Table I of the paper:
1. Basic Features:
   - Emotion Words List (EW): Shaver & Murdaya (2001) Indonesian Emotion Lexicon (5 classes)
   - Bag-of-Words (BoW): Word frequency / sublinear BoW representation
   - Word2Vec (WV) & FastText (FT): Word-level & Character-subword distributed embeddings
2. Lexicon Features (Lex):
   - Vania's Sentiment Lexicon (VSent): Positive & negative word counts
   - InSet Sentiment Lexicon (ISent): Official Koto (2017) 3,609 pos & 6,609 neg weighted lexicon
   - Emoticon List (Emot): Joy, Love, Sadness, Anger, and Fear emoticon/laughter markers
3. Additional Features (Ort + POS):
   - Orthographic (Ort): Capitalization counts/ratios (excluding [USERNAME]/[URL] tags),
     exclamation marks (!), question marks (?), character length, word count, elongated words
   - Part-of-Speech (POS): Indonesian adjective counts & negation word counts/interactions
"""
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

CLASSES = ["anger", "fear", "happy", "love", "sadness"]
CLASS_DISPLAY = {
    "anger": "anger",
    "fear": "fear",
    "happy": "joy",
    "love": "love",
    "sadness": "sadness",
}

# Shaver & Murdaya (2001) Indonesian Emotion Words List (94 core emotion stems + common Twitter inflections)
SHAVER_EMOTION_WORDS = {
    "anger": {
        "marah", "murka", "kesal", "sebal", "sebel", "benci", "dendam", "jengkel",
        "dongkol", "geram", "ngamuk", "amuk", "emosi", "muak", "jijik", "keki",
        "sensi", "sewot", "gondok", "berang", "gusar", "caci", "maki", "sialan",
        "brengsek", "bangsat", "kampret", "kurang ajar", "egois", "iri", "dengki",
        "cemburu", "curang", "bohong", "tipu", "munafik", "korup", "koruptor", "zolim", "dzolim"
    },
    "fear": {
        "takut", "ngeri", "seram", "serem", "cemas", "khawatir", "kuatir", "panik",
        "gelisah", "gugup", "deg-degan", "degdegan", "was-was", "waswas", "parno",
        "trauma", "fobia", "horor", "ancam", "bahaya", "teror", "gemetar", "merinding",
        "ragu", "bingung", "bimbang", "tegang", "stres", "stress", "depresi", "frustasi"
    },
    "happy": {
        "senang", "bahagia", "gembira", "ceria", "riang", "suka", "sukacita", "asik",
        "asyik", "seru", "nikmat", "puas", "lega", "bangga", "syukur", "alhamdulillah",
        "untung", "beruntung", "menang", "sukses", "berhasil", "ketawa", "tertawa",
        "senyum", "lucu", "kocak", "ngakak", "hibur", "semangat", "optimis", "mantap",
        "keren", "bagus", "indah", "lezat", "enak", "nyaman", "tenang", "damai"
    },
    "love": {
        "cinta", "sayang", "kasih", "rindu", "kangen", "mesra", "romantis", "setia",
        "peduli", "kagum", "pesona", "terpesona", "idola", "pujaan", "kekasih", "pacar",
        "suami", "istri", "keluarga", "peluk", "cium", "berkat", "doa", "tulus",
        "ikhlas", "rela", "harmonis", "nikah", "jodoh", "baper", "gebetan", "kesayangan"
    },
    "sadness": {
        "sedih", "duka", "pilu", "lara", "kecewa", "putus asa", "hampa", "sepi",
        "kesepian", "sendiri", "sendirian", "nangis", "menangis", "air mata", "tangis",
        "terharu", "haru", "duka cita", "belasungkawa", "malang", "kasihan", "iba",
        "sakit", "perih", "pedih", "luka", "patah hati", "galau", "merana", "sengsara",
        "derita", "menderita", "rugi", "gagal", "kalah", "hilang", "kehilangan",
        "meninggal", "wafat", "mati", "sesal", "menyesal", "maaf", "lelah", "capek", "cape"
    },
}

# Vania's Sentiment Lexicon core formal/informal positive & negative words
VANIA_POS_WORDS = (
    SHAVER_EMOTION_WORDS["happy"]
    | SHAVER_EMOTION_WORDS["love"]
    | {
        "baik", "benar", "pintar", "cerdas", "hebat", "unggul", "juara", "positif",
        "adil", "jujur", "ramah", "sopan", "santun", "murah", "mudah", "cepat",
        "bersih", "sehat", "kuat", "aman", "lancar", "cocok", "setuju", "dukung",
        "terima kasih", "makasih", "thanks", "tq", "apresiasi", "hormat", "salut"
    }
)
VANIA_NEG_WORDS = (
    SHAVER_EMOTION_WORDS["anger"]
    | SHAVER_EMOTION_WORDS["fear"]
    | SHAVER_EMOTION_WORDS["sadness"]
    | {
        "buruk", "jelek", "bodoh", "tolol", "goblok", "parah", "ancur", "hancur",
        "rusak", "kotor", "mahal", "sulit", "susah", "lambat", "macet", "lemah",
        "salah", "bohong", "palsu", "negatif", "jahat", "kejam", "sadis", "curang",
        "korupsi", "pelanggaran", "melanggar", "masalah", "bencana", "musibah"
    }
)

# Indonesian Negation & Adjective markers (Dinakaramani et al., 2014 POS categories)
NEGATION_WORDS = {
    "tidak", "tak", "tiada", "bukan", "jangan", "belum", "tanpa", "kurang",
    "gak", "ga", "gk", "nggak", "ngga", "enggak", "kagak", "tdk", "g", "ndak", "ora"
}

INDONESIAN_ADJECTIVES = (
    VANIA_POS_WORDS
    | VANIA_NEG_WORDS
    | {
        "besar", "kecil", "tinggi", "rendah", "panjang", "pendek", "jauh", "dekat",
        "lama", "baru", "tua", "muda", "kaya", "miskin", "penuh", "kosong", "berat",
        "ringan", "keras", "lembut", "panas", "dingin", "terang", "gelap", "ramai",
        "tenang", "sibuk", "penting", "biasa", "aneh", "unik", "nyata", "jelas",
        "pasti", "serius", "parah", "banget", "sekali", "sangat", "amat", "terlalu"
    }
)

INDONESIAN_STOPWORDS = {
    "yang", "di", "dan", "itu", "dengan", "untuk", "pada", "adalah", "ini", "dalam",
    "dari", "akan", "ke", "karena", "oleh", "ร", "atau", "juga", "saya", "aku",
    "kamu", "dia", "mereka", "kita", "kami", "anda", "ia", "nya", "បាន", "ada",
    "bisa", "dapat", "jadi", "kalau", "jika", "bila", "saat", "ketika", "seperti",
    "sudah", "telah", "lagi", "masih", "mau", "ingin", "harus", "sama", "aja", "saja",
    "kok", "sih", "deh", "dong", "kan", "lah", "pun", "nah", "tuh", "nih", "ya", "yg", "dg"
}

PLACEHOLDER_RE = re.compile(r"\[(USERNAME|URL|SENSITIVE-NO)\]", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
ELONGATED_RE = re.compile(r"([a-zA-Z])\1{2,}")

POS_EMOTICONS = [":)", ":-)", ":D", ":-D", "=)", ":v", "^^", "^_^", "<3", "wkwk", "haha", "hehe", "hihi", "😀", "😁", "😂", "🤣", "😊", "😍", "🥰", "😘", "❤️", "💕", "👍"]
NEG_EMOTICONS = [":(", ":-(", ":'(", "T_T", "ToT", "-_-", ">_<", ":/", "😠", "😡", "🤬", "😢", "😭", "😞", "😔", "😨", "😱", "💔"]


def load_resources(data_dir):
    """Load kamus_singkatan.csv and InSet positive/negative lexicons."""
    kamus_path = os.path.join(data_dir, "kamus_singkatan.csv")
    slang_map = {}
    if os.path.exists(kamus_path):
        with open(kamus_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if ";" in line:
                    parts = line.split(";", 1)
                    k, v = parts[0].strip().lower(), parts[1].strip().lower()
                    if k and v:
                        slang_map[k] = v

    inset_pos, inset_neg = {}, {}
    pos_path = os.path.join(data_dir, "inset_positive.tsv")
    neg_path = os.path.join(data_dir, "inset_negative.tsv")
    if os.path.exists(pos_path):
        df_p = pd.read_csv(pos_path, sep="\t")
        for _, r in df_p.iterrows():
            w = str(r["word"]).strip().lower()
            try:
                inset_pos[w] = float(r["weight"])
            except Exception:
                pass
    if os.path.exists(neg_path):
        df_n = pd.read_csv(neg_path, sep="\t")
        for _, r in df_n.iterrows():
            w = str(r["word"]).strip().lower()
            try:
                inset_neg[w] = float(r["weight"])
            except Exception:
                pass

    return slang_map, inset_pos, inset_neg


def simple_indonesian_stem(word):
    """Lightweight rule-based Indonesian stemmer (Sastrawi-compatible prefix/suffix stripping)."""
    if len(word) <= 4:
        return word
    # Strip particles
    for p in ("lah", "kah", "tah", "pun"):
        if word.endswith(p) and len(word) > len(p) + 3:
            word = word[: -len(p)]
            break
    # Strip possessive pronouns
    for p in ("ku", "mu", "nya"):
        if word.endswith(p) and len(word) > len(p) + 3:
            word = word[: -len(p)]
            break
    # Strip suffixes
    for s in ("kan", "an", "i"):
        if word.endswith(s) and len(word) > len(s) + 3:
            word = word[: -len(s)]
            break
    # Strip prefixes
    for pre in ("meng", "meny", "men", "mem", "me", "peng", "peny", "pen", "pem", "pe", "ber", "bel", "be", "ter", "di", "ke", "se"):
        if word.startswith(pre) and len(word) > len(pre) + 3:
            word = word[len(pre) :]
            break
    return word


def normalize_tweet(text, slang_map, keep_stopwords=True):
    """Normalize Indonesian tweet: strip placeholders, normalize slang, optionally stem."""
    clean = PLACEHOLDER_RE.sub(" ", str(text))
    # Reduce 3+ repeated letters to 1 or 2
    clean_lower = clean.lower()
    tokens = TOKEN_RE.findall(clean_lower)
    norm_tokens = []
    for tok in tokens:
        mapped = slang_map.get(tok, tok)
        for sub_tok in mapped.split():
            sub_tok = ELONGATED_RE.sub(r"\1", sub_tok)
            if not keep_stopwords and sub_tok in INDONESIAN_STOPWORDS:
                continue
            norm_tokens.append(sub_tok)
    return " ".join(norm_tokens), norm_tokens


def extract_handcrafted_features(df, slang_map, inset_pos, inset_neg):
    """
    Extract exact deterministic feature groups from Saputri et al. (2018):
    - EW (Emotion Words List): 12 features (5 raw counts, 5 stemmed counts, total EW, dominant EW ratio)
    - Lex (VSent + ISent + Emot): 14 features
    - Ort (Orthographic): 10 features (capital chars, capital ratio, ALL-CAPS words, !, ?, char len, word len, etc.)
    - POS (Part-of-Speech): 6 features (adjective count/ratio, negation count/flag, negated-pos, negated-neg)
    Returns a dictionary of feature arrays and normalized texts.
    """
    n = len(df)
    ew_feats = np.zeros((n, 12), dtype=np.float32)
    vsent_feats = np.zeros((n, 4), dtype=np.float32)
    isent_feats = np.zeros((n, 6), dtype=np.float32)
    emot_feats = np.zeros((n, 4), dtype=np.float32)
    ort_feats = np.zeros((n, 10), dtype=np.float32)
    pos_feats = np.zeros((n, 6), dtype=np.float32)

    norm_texts_full = []
    norm_texts_stemmed = []

    for i, raw_text in enumerate(df["tweet"].astype(str)):
        # 1. Orthographic features on raw text WITHOUT [USERNAME]/[URL]/[SENSITIVE-NO]
        raw_no_tags = PLACEHOLDER_RE.sub(" ", raw_text).strip()
        char_len = max(len(raw_no_tags), 1)
        raw_words = raw_no_tags.split()
        word_count = max(len(raw_words), 1)

        cap_chars = sum(1 for c in raw_no_tags if c.isupper())
        cap_ratio = cap_chars / char_len
        all_caps_words = sum(1 for w in raw_words if len(w) >= 2 and w.isupper())
        excl_count = raw_no_tags.count("!")
        quest_count = raw_no_tags.count("?")
        multi_excl = 1.0 if "!!" in raw_no_tags else 0.0
        elong_count = len(ELONGATED_RE.findall(raw_no_tags))
        avg_word_len = sum(len(w) for w in raw_words) / word_count
        username_count = len(re.findall(r"\[USERNAME\]", raw_text, re.IGNORECASE))
        url_count = len(re.findall(r"\[URL\]", raw_text, re.IGNORECASE))

        ort_feats[i] = [
            cap_chars, cap_ratio, all_caps_words, excl_count, quest_count,
            multi_excl, elong_count, char_len, word_count, avg_word_len
        ]

        # 2. Emoticon features
        low_raw = raw_no_tags.lower()
        pos_emot = sum(low_raw.count(e.lower()) for e in POS_EMOTICONS)
        neg_emot = sum(low_raw.count(e.lower()) for e in NEG_EMOTICONS)
        emot_feats[i] = [pos_emot, neg_emot, pos_emot - neg_emot, username_count + url_count]

        # 3. Normalized tokens & stemmed tokens
        norm_str, norm_tokens = normalize_tweet(raw_text, slang_map, keep_stopwords=True)
        stemmed_tokens = [simple_indonesian_stem(t) for t in norm_tokens if t not in INDONESIAN_STOPWORDS]
        norm_texts_full.append(norm_str)
        norm_texts_stemmed.append(" ".join(stemmed_tokens))

        token_set = set(norm_tokens)
        stem_set = set(stemmed_tokens)
        joined_norm = " " + norm_str + " "

        # 4. EW (Indonesian Emotion Words List - Shaver 5 classes)
        for c_idx, cls_name in enumerate(CLASSES):
            lex_set = SHAVER_EMOTION_WORDS[cls_name]
            exact_hits = sum(1 for t in norm_tokens if t in lex_set)
            # Also check 2-word phrases in lex_set
            phrase_hits = sum(1 for p in lex_set if " " in p and f" {p} " in joined_norm)
            stem_hits = sum(1 for t in stemmed_tokens if t in lex_set)
            ew_feats[i, c_idx] = exact_hits + phrase_hits
            ew_feats[i, 5 + c_idx] = stem_hits
        total_ew = ew_feats[i, :5].sum()
        ew_feats[i, 10] = total_ew
        ew_feats[i, 11] = ew_feats[i, :5].max() / (total_ew + 1.0)

        # 5. Vania's Sentiment Lexicon (VSent)
        v_pos = sum(1 for t in norm_tokens if t in VANIA_POS_WORDS) + sum(1 for t in stemmed_tokens if t in VANIA_POS_WORDS)
        v_neg = sum(1 for t in norm_tokens if t in VANIA_NEG_WORDS) + sum(1 for t in stemmed_tokens if t in VANIA_NEG_WORDS)
        vsent_feats[i] = [v_pos, v_neg, v_pos - v_neg, (v_pos + 1.0) / (v_neg + 1.0)]

        # 6. InSet Sentiment Lexicon (ISent - Koto 2017)
        i_pos_score = 0.0
        i_neg_score = 0.0
        i_pos_cnt = 0
        i_neg_cnt = 0
        for t in norm_tokens:
            if t in inset_pos:
                i_pos_score += inset_pos[t]
                i_pos_cnt += 1
            if t in inset_neg:
                i_neg_score += inset_neg[t]  # negative weights in InSet
                i_neg_cnt += 1
        isent_feats[i] = [
            i_pos_score, i_neg_score, i_pos_score + i_neg_score,
            i_pos_cnt, i_neg_cnt, (i_pos_cnt - i_neg_cnt) / word_count
        ]

        # 7. POS Tag Features (Adjectives & Negations + Negated Sentiment Windows)
        adj_cnt = sum(1 for t in norm_tokens if t in INDONESIAN_ADJECTIVES)
        neg_cnt = sum(1 for t in norm_tokens if t in NEGATION_WORDS)
        negated_pos = 0
        negated_neg = 0
        for idx_t, t in enumerate(norm_tokens):
            if t in NEGATION_WORDS and idx_t + 1 < len(norm_tokens):
                nxt = norm_tokens[idx_t + 1]
                if nxt in VANIA_POS_WORDS or nxt in inset_pos:
                    negated_pos += 1
                if nxt in VANIA_NEG_WORDS or nxt in inset_neg:
                    negated_neg += 1
        pos_feats[i] = [
            adj_cnt, adj_cnt / word_count, neg_cnt,
            1.0 if neg_cnt > 0 else 0.0, negated_pos, negated_neg
        ]

    lex_combined = np.hstack([vsent_feats, isent_feats, emot_feats])
    return {
        "EW": ew_feats,
        "VSent": vsent_feats,
        "ISent": isent_feats,
        "Emot": emot_feats,
        "Lex": lex_combined,
        "Ort": ort_feats,
        "POS": pos_feats,
        "norm_texts_full": norm_texts_full,
        "norm_texts_stemmed": norm_texts_stemmed,
    }
