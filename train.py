"""
train.py - reproducible LoRA fine-tuning of NLLB-200 for Catanduanes Bikol.

Example (after the notebook has produced data/splits/*.csv):
    python train.py --splits data/splits --out adapter --epochs 20

Steps: load leakage-free splits -> build bidirectional pairs -> tokenize ->
LoRA (q_proj, v_proj) -> AdamW + linear warmup/decay -> keep best-val adapter.
"""
import argparse
import json
import os

import pandas as pd

import bikol_nmt as B


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="data/splits", help="folder with train.csv / val.csv")
    ap.add_argument("--out", default="adapter", help="where to save the LoRA adapter")
    ap.add_argument("--base_model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--directions", default="bcl_North-eng_Latn,bcl_South-eng_Latn,eng_Latn-bcl_North,eng_Latn-bcl_South")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--early_stopping_patience", type=int, default=0, help="0 = off")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    B.set_seed(a.seed)
    directions = [tuple(d.split("-")) for d in a.directions.split(",")]
    train_df = pd.read_csv(os.path.join(a.splits, "train.csv"), dtype=str, keep_default_na=False)
    val_df = pd.read_csv(os.path.join(a.splits, "val.csv"), dtype=str, keep_default_na=False)
    tok = AutoTokenizer.from_pretrained(a.base_model)
    tr = B.encode_pairs(tok, B.build_pairs(train_df, directions), a.max_len)
    va = B.encode_pairs(tok, B.build_pairs(val_df, directions), a.max_len)
    print(f"train examples {len(tr)} | val examples {len(va)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(a.base_model).to(device)
    cfg = dict(lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
               target_modules=["q_proj", "v_proj"], epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
               warmup_ratio=a.warmup_ratio, seed=a.seed,
               early_stopping_patience=a.early_stopping_patience or None)
    model, hist = B.train_lora(model, tok, tr, va, cfg)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    hist.to_csv(os.path.join(a.out, "training_log.csv"), index=False)
    with open(os.path.join(a.out, "train_config.json"), "w") as f:
        json.dump({**cfg, "base_model": a.base_model, "directions": directions}, f, indent=2)
    print("Saved adapter to", a.out)


if __name__ == "__main__":
    main()
