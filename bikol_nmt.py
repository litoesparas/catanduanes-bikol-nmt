"""
bikol_nmt.py - shared code for the Catanduanes Bikol NMT capstone.

Used by the Colab notebook and train.py (CLI training).
Sections:
  1. Language registry + dialect tags
  2. Corpus reading, normalization & cleaning   (Phase 1)
  3. Quality flags & spelling-variant candidates (Phase 1)
  4. Leakage-free group split                    (Phase 1)
  5. Vocabulary statistics                       (Phase 1)
  6. Tokenization + LoRA training loop           (Phase 2)
  7. Inference engine (Translator) for sample translations

torch / transformers / peft are imported lazily so the data
utilities run anywhere with only pandas installed.
"""
from __future__ import annotations

import csv
import html
import io
import math
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Language registry
# ---------------------------------------------------------------------------
# NLLB-200 has a Central Bikol code (bcl_Latn) but no Catanduanes variants.
# Both dialects reuse bcl_Latn as the NLLB language token, and a short plain-text
# dialect tag is prepended to the source sentence so one adapter can tell the
# dialects apart (no vocabulary resize needed -> adapter stays ~10 MB).
LANGS = {
    "bcl_North": {"nllb": "bcl_Latn", "tag": "[north]", "col": "northern",
                  "name": "Northern Catanduanes Bikol (Pandan)"},
    "bcl_South": {"nllb": "bcl_Latn", "tag": "[south]", "col": "southern",
                  "name": "Southern Catanduanes Bikol"},
    "eng_Latn": {"nllb": "eng_Latn", "tag": None, "col": "english", "name": "English"},
}

DEFAULT_DIRECTIONS = [
    ("bcl_North", "eng_Latn"),
    ("bcl_South", "eng_Latn"),
    ("eng_Latn", "bcl_North"),
    ("eng_Latn", "bcl_South"),
]

BIKOL_COLS = ["southern", "northern"]
TEXT_COLS = ["english", "southern", "northern"]


def dialect_tag(src: str, tgt: str):
    """Tag naming the Bikol dialect involved (target dialect wins)."""
    return LANGS[tgt]["tag"] or LANGS[src]["tag"]


def direction_name(src: str, tgt: str) -> str:
    short = {"bcl_North": "North", "bcl_South": "South", "eng_Latn": "English"}
    return f"{short.get(src, src)}→{short.get(tgt, tgt)}"


# ---------------------------------------------------------------------------
# 2. Reading & cleaning
# ---------------------------------------------------------------------------
PUNCT_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "–": "-", "—": "-", "…": "...", " ": " ",
}
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿÑñ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿÑñ]+)*")


def read_corpus(path_or_bytes) -> tuple[pd.DataFrame, dict]:
    """Read the corpus robustly.

    The source file mixes UTF-8 and Windows-1252 lines (e.g. curly quotes saved
    from Excel), so each line is decoded on its own. Tab or comma separated.
    """
    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else open(path_or_bytes, "rb").read()
    lines, n_cp1252 = [], 0
    for b in raw.splitlines():
        try:
            lines.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            lines.append(b.decode("cp1252", errors="replace"))
            n_cp1252 += 1
    text = "\n".join(lines).lstrip("﻿")
    header = text.split("\n", 1)[0]
    sep = "\t" if header.count("\t") >= header.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                     quoting=csv.QUOTE_NONE if sep == "\t" else csv.QUOTE_MINIMAL)
    # map columns by name
    rename = {}
    for c in df.columns:
        lc = c.lower()
        if "eng" in lc:
            rename[c] = "english"
        elif "south" in lc:
            rename[c] = "southern"
        elif "north" in lc:
            rename[c] = "northern"
    df = df.rename(columns=rename)
    missing = [c for c in TEXT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Could not find columns {missing} in {list(df.columns)}")
    df = df[TEXT_COLS].copy()
    df.insert(0, "source_row", range(2, len(df) + 2))  # 1-based line number in the file
    info = {"rows_read": len(df), "separator": "TAB" if sep == "\t" else "COMMA",
            "lines_decoded_as_cp1252": n_cp1252}
    return df, info


def strip_diacritics(s: str) -> str:
    """Remove combining marks (glottal-stop circumflex etc.) but keep ñ/Ñ."""
    out = []
    for ch in unicodedata.normalize("NFD", s):
        if unicodedata.category(ch) == "Mn":
            if ch == "̃" and out and out[-1] in "nN":
                out.append(ch)
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def apply_spelling_map(s: str, mapping: dict) -> str:
    if not mapping:
        return s
    m = {k.lower(): v for k, v in mapping.items()}

    def rep(mo):
        w = mo.group(0)
        r = m.get(w.lower())
        if r is None:
            return w
        return r[:1].upper() + r[1:] if w[:1].isupper() else r

    return WORD_RE.sub(rep, s)


def normalize_text(s, strip_marks: bool = False, spelling_map: dict | None = None) -> str:
    s = "" if s is None else str(s)
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)                       # stray HTML tags
    s = re.sub(r"[\t\r\n]", " ", s)
    s = unicodedata.normalize("NFC", s)
    for k, v in PUNCT_MAP.items():
        s = s.replace(k, v)
    s = "".join(ch for ch in s if unicodedata.category(ch)[0] != "C")  # control / zero-width
    s = s.replace("�", "")
    if strip_marks:
        s = strip_diacritics(s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and s.count('"') == 2:
        s = s[1:-1].strip()                              # sentence wrapped in quotes
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)               # "daran ." -> "daran."
    s = re.sub(r"([?!])\.+$", r"\1", s)                  # "right?." -> "right?"
    s = re.sub(r"([,;:])\1+", r"\1", s)                  # ",," -> ","
    s = apply_spelling_map(s, spelling_map or {})
    return re.sub(r"\s+", " ", s).strip()


def norm_key(s: str) -> str:
    """Key used for duplicate / leakage detection (case & punctuation-insensitive)."""
    s = strip_diacritics(str(s).lower())
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def clean_corpus(df: pd.DataFrame, strip_bikol_diacritics=True, spelling_map=None):
    rep = {"rows_in": len(df)}
    out = df.copy()
    changed = {}
    for c in TEXT_COLS:
        is_bcl = c in BIKOL_COLS
        new = out[c].map(lambda x: normalize_text(
            x, strip_marks=strip_bikol_diacritics and is_bcl,
            spelling_map=spelling_map if is_bcl else None))
        changed[c] = int((new != out[c].fillna("").str.strip()).sum())
        out[c] = new
    rep["cells_modified_by_normalization"] = changed

    no_eng = out["english"] == ""
    no_bcl = (out["southern"] == "") & (out["northern"] == "")
    rep["dropped_missing_english"] = int(no_eng.sum())
    rep["dropped_missing_both_bikol"] = int((no_bcl & ~no_eng).sum())
    out = out[~no_eng & ~no_bcl]
    rep["rows_missing_southern_kept"] = int((out["southern"] == "").sum())
    rep["rows_missing_northern_kept"] = int((out["northern"] == "").sum())

    keys = out[TEXT_COLS].apply(lambda col: col.map(norm_key))
    dup = keys.duplicated()
    rep["dropped_duplicate_triples"] = int(dup.sum())
    out = out[~dup].reset_index(drop=True)
    rep["english_sentences_with_multiple_translations"] = int(
        out["english"].map(norm_key).duplicated(keep=False).sum())
    rep["rows_out"] = len(out)
    return out, rep


# ---------------------------------------------------------------------------
# 3. Quality flags & spelling variants
# ---------------------------------------------------------------------------
def words(s: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(str(s))]


def quality_flags(df: pd.DataFrame, low=0.4, high=2.5) -> pd.DataFrame:
    """Rows worth a human look. Nothing is dropped automatically."""
    flags = defaultdict(list)
    for i, r in df.iterrows():
        ne = max(len(words(r.english)), 1)
        for c in BIKOL_COLS:
            if not r[c]:
                flags[i].append(f"{c}: missing")
                continue
            ratio = len(words(r[c])) / ne
            if ratio < low or ratio > high:
                flags[i].append(f"{c}: length ratio {ratio:.2f} vs English")
            if norm_key(r[c]) == norm_key(r.english):
                flags[i].append(f"{c}: identical to English")
    # shifted alignment: Bikol line nearly repeats the previous row while English differs
    rows = df.reset_index(drop=True)
    for i in range(1, len(rows)):
        e_sim = SequenceMatcher(None, norm_key(rows.english[i - 1]), norm_key(rows.english[i])).ratio()
        for c in BIKOL_COLS:
            a, b = norm_key(rows[c][i - 1]), norm_key(rows[c][i])
            if a and b and e_sim < 0.6 and SequenceMatcher(None, a, b).ratio() > 0.85:
                flags[df.index[i]].append(f"{c}: near-copy of previous row (possible misalignment)")
    recs = [dict(df.loc[i], issues="; ".join(v)) for i, v in flags.items()]
    return pd.DataFrame(recs).sort_values("source_row") if recs else pd.DataFrame(
        columns=list(df.columns) + ["issues"])


def spelling_variant_candidates(df: pd.DataFrame, min_len=5) -> pd.DataFrame:
    """Same-column word pairs within one edit of each other (e.g. medjo/medyo).

    Dialect differences (Southern l vs Northern r) are across columns, so they
    are NOT reported here. Review the list and copy real variants into SPELLING_MAP.
    """
    recs = []
    for c in BIKOL_COLS:
        freq = Counter(w for s in df[c] for w in words(s))
        buckets = defaultdict(set)
        for w in freq:
            if len(w) < min_len:
                continue
            buckets[w].add(w)
            for k in range(len(w)):
                buckets[w[:k] + w[k + 1:]].add(w)
        seen = set()
        for group in buckets.values():
            g = sorted(group)
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    a, b = g[i], g[j]
                    if (a, b) in seen or abs(len(a) - len(b)) > 1:
                        continue
                    seen.add((a, b))
                    canon, var = (a, b) if freq[a] >= freq[b] else (b, a)
                    recs.append({"column": c, "variant": var, "variant_count": freq[var],
                                 "suggested_canonical": canon, "canonical_count": freq[canon]})
    out = pd.DataFrame(recs)
    if len(out):
        out = out.sort_values(["column", "canonical_count"], ascending=[True, False])
    return out


# ---------------------------------------------------------------------------
# 4. Leakage-free split
# ---------------------------------------------------------------------------
def group_split(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed=42) -> pd.DataFrame:
    """70/15/15 split where any two rows sharing a normalized English sentence OR a
    normalized Bikol sentence (in either dialect column) land in the same split.
    This blocks leakage across rows *and* across translation directions."""
    n = len(df)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for col in TEXT_COLS:
        space = "eng" if col == "english" else "bcl"
        for i, v in enumerate(df[col].tolist()):
            k = norm_key(v)
            if not k:
                continue
            key = (space, k)
            if key in owner:
                parent[find(i)] = find(owner[key])
            else:
                owner[key] = i
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    glist = list(groups.values())
    random.Random(seed).shuffle(glist)
    split = [""] * n
    t_train, t_val = ratios[0] * n, (ratios[0] + ratios[1]) * n
    filled = 0
    for g in glist:
        name = "train" if filled < t_train else ("val" if filled < t_val else "test")
        for i in g:
            split[i] = name
        filled += len(g)
    out = df.copy()
    out["split"] = split
    out["group_id"] = [find(i) for i in range(n)]
    return out


def leakage_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    names = ["train", "val", "test"]
    for space, cols in [("english", ["english"]), ("bikol (either dialect)", BIKOL_COLS)]:
        sets = {s: {norm_key(v) for c in cols for v in df.loc[df.split == s, c] if norm_key(v)}
                for s in names}
        for a in range(3):
            for b in range(a + 1, 3):
                rows.append({"text_space": space, "split_a": names[a], "split_b": names[b],
                             "shared_sentences": len(sets[names[a]] & sets[names[b]])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Vocabulary statistics
# ---------------------------------------------------------------------------
def vocab_stats(df: pd.DataFrame, tokenizer=None) -> pd.DataFrame:
    rows = []
    for c in TEXT_COLS:
        sents = [s for s in df[c] if s]
        toks = [w for s in sents for w in words(s)]
        lens = [len(words(s)) for s in sents]
        n, v = len(toks), len(set(toks))
        freq = Counter(toks)
        r = {"column": c, "sentences": len(sents), "tokens": n, "types": v,
             "TTR": round(v / n, 4) if n else 0,
             "root_TTR": round(v / math.sqrt(n), 2) if n else 0,
             "hapax_share_of_types": round(sum(1 for w in freq if freq[w] == 1) / v, 3) if v else 0,
             "mean_len_words": round(sum(lens) / len(lens), 2),
             "median_len_words": float(pd.Series(lens).median()),
             "max_len_words": max(lens)}
        if tokenizer is not None:
            sub = sum(len(tokenizer.tokenize(w)) for w in toks)
            r["nllb_subwords_per_word"] = round(sub / n, 3)
        rows.append(r)
    return pd.DataFrame(rows)


def vocab_overlap(a_tokens, b_tokens) -> dict:
    A, B = set(a_tokens), set(b_tokens)
    ca = Counter(a_tokens)
    return {"types_a": len(A), "types_b": len(B), "shared_types": len(A & B),
            "jaccard": round(len(A & B) / max(len(A | B), 1), 4),
            "type_coverage_of_a": round(len(A & B) / max(len(A), 1), 4),
            "token_coverage_of_a": round(sum(ca[w] for w in A & B) / max(sum(ca.values()), 1), 4)}


# ---------------------------------------------------------------------------
# 6. Training
# ---------------------------------------------------------------------------
def build_pairs(df: pd.DataFrame, directions=DEFAULT_DIRECTIONS) -> pd.DataFrame:
    recs = []
    for src, tgt in directions:
        sc, tc = LANGS[src]["col"], LANGS[tgt]["col"]
        for _, r in df.iterrows():
            if r[sc] and r[tc]:
                recs.append({"src_lang": src, "tgt_lang": tgt, "direction": direction_name(src, tgt),
                             "source": r[sc], "target": r[tc], "source_row": r.get("source_row")})
    return pd.DataFrame(recs)


def prepare_source(text: str, src: str, tgt: str, use_tags=True) -> str:
    tag = dialect_tag(src, tgt) if use_tags else None
    return f"{tag} {text}" if tag else text


def encode_pairs(tok, pairs: pd.DataFrame, max_len=128, use_tags=True) -> list[dict]:
    feats = []
    for (s, t), g in pairs.groupby(["src_lang", "tgt_lang"], sort=False):
        tok.src_lang, tok.tgt_lang = LANGS[s]["nllb"], LANGS[t]["nllb"]
        srcs = [prepare_source(x, s, t, use_tags) for x in g["source"]]
        enc = tok(srcs, text_target=g["target"].tolist(), truncation=True, max_length=max_len)
        for ids, att, lab in zip(enc["input_ids"], enc["attention_mask"], enc["labels"]):
            feats.append({"input_ids": ids, "attention_mask": att, "labels": lab})
    return feats


def make_collate(pad_id: int):
    import torch

    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        T = max(len(b["labels"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        lab = torch.full((len(batch), T), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b["input_ids"])] = torch.tensor(b["input_ids"])
            att[i, :len(b["attention_mask"])] = torch.tensor(b["attention_mask"])
            lab[i, :len(b["labels"])] = torch.tensor(b["labels"])
        return {"input_ids": ids, "attention_mask": att, "labels": lab}

    return collate


def set_seed(seed=42):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def train_lora(model, tok, train_feats, val_feats, cfg: dict, log=print):
    """LoRA fine-tuning with AdamW + linear decay/warmup, fp16 autocast,
    per-epoch train/val loss, best-validation checkpoint kept in memory.

    Returns (peft_model, history DataFrame)."""
    import torch
    from torch.utils.data import DataLoader
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import get_linear_schedule_with_warmup

    device = next(model.parameters()).device
    lcfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                      lora_dropout=cfg["lora_dropout"], target_modules=cfg["target_modules"], bias="none")
    model = get_peft_model(model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    log(f"Trainable params: {trainable:,} / {total_p:,} ({100 * trainable / total_p:.3f}%)")

    collate = make_collate(tok.pad_token_id)
    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    dl_tr = DataLoader(train_feats, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate, generator=g)
    dl_va = DataLoader(val_feats, batch_size=cfg["batch_size"] * 2, shuffle=False, collate_fn=collate)
    ga = cfg.get("grad_accum", 1)
    total_steps = math.ceil(len(dl_tr) / ga) * cfg["epochs"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01))
    sched = get_linear_schedule_with_warmup(opt, int(cfg.get("warmup_ratio", 0.06) * total_steps), total_steps)
    use_amp = device.type == "cuda" and cfg.get("fp16", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def run_eval():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in dl_va:
                b = {k: v.to(device) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = model(**b).loss
                k = int((b["labels"] != -100).sum())
                tot += loss.item() * k
                n += k
        return tot / max(n, 1)

    history, best, best_state, bad = [], float("inf"), None, 0
    patience = cfg.get("early_stopping_patience")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(dl_tr):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss
            scaler.scale(loss / ga).backward()
            k = int((b["labels"] != -100).sum())
            tot += loss.item() * k
            n += k
            if (step + 1) % ga == 0 or step + 1 == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        tr = tot / max(n, 1)
        va = run_eval()
        improved = va < best - 1e-4
        if improved:
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": round(tr, 4), "val_loss": round(va, 4),
                        "val_ppl": round(math.exp(min(va, 20)), 2), "lr": sched.get_last_lr()[0],
                        "seconds": round(time.time() - t0, 1), "best": improved})
        log(f"epoch {epoch:2d} | train {tr:.4f} | val {va:.4f} | {'*best*' if improved else ''} "
            f"| {time.time() - t0:.0f}s")
        if patience and bad >= patience:
            log(f"Early stopping (no val improvement for {patience} epochs)")
            break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
        log(f"Restored best checkpoint (val loss {best:.4f})")
    model.eval()
    return model, pd.DataFrame(history)


# ---------------------------------------------------------------------------
# 7. Inference engine
# ---------------------------------------------------------------------------
class Translator:
    """Wraps an NLLB model (plain, PEFT-wrapped, or merged) for batched translation.

    confidence = exp(length-normalised beam log-probability), i.e. the geometric
    mean probability of the generated tokens (0..1)."""

    def __init__(self, model, tokenizer, use_tags=True, num_beams=4, max_new_tokens=96):
        self.model, self.tok = model, tokenizer
        self.device = next(model.parameters()).device
        self.use_tags, self.num_beams, self.max_new_tokens = use_tags, num_beams, max_new_tokens

    @classmethod
    def load(cls, base_model: str, adapter_dir: str | None = None, device=None, fp16=True, merge=True):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
        tok = AutoTokenizer.from_pretrained(adapter_dir or base_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(base_model, torch_dtype=dtype)
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_dir)
            if merge:
                model = model.merge_and_unload()
        model.to(device).eval()
        return cls(model, tok, use_tags=bool(adapter_dir))

    def translate(self, texts, src, tgt, batch_size=32, return_scores=False):
        import torch
        if isinstance(texts, str):
            texts = [texts]
        self.tok.src_lang = LANGS[src]["nllb"]
        bos = self.tok.convert_tokens_to_ids(LANGS[tgt]["nllb"])
        outs, confs = [], []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = [prepare_source(t, src, tgt, self.use_tags) for t in texts[i:i + batch_size]]
                enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                               max_length=128).to(self.device)
                g = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=self.num_beams,
                                        max_new_tokens=self.max_new_tokens, output_scores=True,
                                        return_dict_in_generate=True)
                outs += [o.strip() for o in self.tok.batch_decode(g.sequences, skip_special_tokens=True)]
                ss = getattr(g, "sequences_scores", None)
                confs += (torch.exp(ss).float().cpu().tolist() if ss is not None
                          else [float("nan")] * len(batch))
        return (outs, confs) if return_scores else outs


def translate_pairs(engine: Translator, pairs: pd.DataFrame, batch_size=32) -> pd.DataFrame:
    out = pairs.copy()
    hyp = pd.Series(index=out.index, dtype=object)
    conf = pd.Series(index=out.index, dtype=float)
    for (s, t), g in out.groupby(["src_lang", "tgt_lang"], sort=False):
        h, c = engine.translate(g["source"].tolist(), s, t, batch_size=batch_size, return_scores=True)
        hyp.loc[g.index], conf.loc[g.index] = h, c
    out["hypothesis"], out["confidence"] = hyp, conf
    return out
