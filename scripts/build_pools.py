"""Build the evidence pools of a dataset, with facts and cases retrieved from the full image.

    python -m scripts.build_pools --dataset slake --slake-root data/slake/Slake1.0

Encodings are cached in the output folder, so a rerun that only changes the retriever takes seconds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cite.config import POOLS
from cite.data import load_slake, load_slake_image_labels, load_slake_kg, load_vqarad, load_vqarad_image_labels
from cite.pools import EntityRetriever, ZeroShotRetriever, build_pools
from cite.pools.encoders import LazyEncoder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("slake", "vqarad"), required=True)
    ap.add_argument("--slake-root", default=Path("data/slake/Slake1.0"), type=Path,
                    help="holds train.json, imgs/ and KG/ (the knowledge graph serves both datasets)")
    ap.add_argument("--vqarad-json", default=Path("data/rad-vqa.zip"), type=Path, help="release JSON, or the zip holding it")
    ap.add_argument("--vqarad-images", default=Path("data/vqarad_images"), type=Path)
    ap.add_argument("--concept-retriever", type=Path, help="retriever.npz (default: zero-shot retrieval)")
    ap.add_argument("--encoder", default=POOLS.encoder)
    ap.add_argument("--out", default=Path("runs/pools"), type=Path)
    ap.add_argument("--device")
    args = ap.parse_args()

    if args.dataset == "slake":
        questions, labels = load_slake(args.slake_root), load_slake_image_labels(args.slake_root)
    else:
        questions = load_vqarad(args.vqarad_json, args.vqarad_images)
        labels = load_vqarad_image_labels(args.vqarad_json)
    facts = load_slake_kg(args.slake_root / "KG")
    retriever = EntityRetriever.load(args.concept_retriever, facts) if args.concept_retriever else ZeroShotRetriever()
    encoder = LazyEncoder(args.encoder, args.device)
    report = build_pools(questions, facts, labels, encoder, args.out / args.dataset, retriever)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
