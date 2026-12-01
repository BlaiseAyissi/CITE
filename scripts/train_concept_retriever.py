"""Train the fact retriever on a pool's knowledge questions (SLAKE only). Never reads test.

    python -m scripts.train_concept_retriever --pools runs/pools/slake

Writes runs/retriever/<pool name>/retriever.npz and history.json.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from cite.pools import load_pools, train_entity_retriever
from cite.pools.concept_retriever import gold_fact_sets
from cite.vl.runtime import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--out", default=Path("runs/retriever"), type=Path)
    args = ap.parse_args()

    p = load_pools(args.pools)
    rows, facts = p["questions"], p["facts"]
    img = p["image_emb"][[r["image_index"] for r in rows]]

    def split(name):
        idx = [i for i, r in enumerate(rows) if r["split"] == name and r.get("triple")]
        return img[idx], p["question_emb"][idx], gold_fact_sets([rows[i] for i in idx], facts)

    train, val = split("train"), split("val")
    retriever, history = train_entity_retriever(train, val, p["fact_emb"], facts)
    out = args.out / args.pools.name
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(out / "retriever.npz")
    write_json(out / "history.json", {"pools": str(args.pools), "train_questions_with_gold": sum(bool(g) for g in train[2]),
                                      "val_questions_with_gold": sum(bool(g) for g in val[2]), **asdict(history)})
    print(f"wrote {out}: validation support {history.best_val_support:.3f} (zero-shot {history.zero_shot_val_support:.3f})")


if __name__ == "__main__":
    main()
