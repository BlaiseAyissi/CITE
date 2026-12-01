"""Rebuild a pool with facts and cases retrieved from the overview instead of the full image.

    python -m scripts.build_overview_pools --pools runs/pools/slake --image-root data/slake/Slake1.0

The pursuit may only consult what its card shows, so its retrieval reads the question and the overview.
Writes <pools>_ov/ in the same layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from cite.config import POOLS, PURSUIT, VL
from cite.data.records import Question
from cite.pools import BiomedCLIPEncoder, EntityRetriever, ZeroShotRetriever, load_pools
from cite.pools.build import ARRAYS, retrieve_and_write
from cite.vl import PoolData, VLCollator


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", required=True, type=Path, help="source pools (scripts.build_pools)")
    ap.add_argument("--image-root", type=Path)
    ap.add_argument("--concept-retriever", type=Path, help="retriever.npz trained on overview pools (default: zero-shot)")
    ap.add_argument("--encoder", default=POOLS.encoder)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device")
    args = ap.parse_args()
    t0 = time.time()

    src = load_pools(args.pools)
    meta = src["meta"]
    out = args.out or args.pools.parent / f"{args.pools.name}_ov"
    out.mkdir(parents=True, exist_ok=True)
    scale = PURSUIT.overview_scale
    key = hashlib.sha1(json.dumps([meta["encoded_key"], scale, args.encoder, VL.image_size]).encode()).hexdigest()

    old = out / "meta.json"
    if (old.exists() and json.loads(old.read_text(encoding="utf-8")).get("encoded_key") == key
            and all((out / f"{n}.npy").exists() for n in ARRAYS)):
        print("reusing the cached overview encodings")
        arrays = {n: np.load(out / f"{n}.npy") for n in ARRAYS}
    else:
        collate = VLCollator(PoolData(args.pools), image_root=args.image_root, overview_scale=scale)
        ov_dir = out / "overviews"
        ov_dir.mkdir(exist_ok=True)
        paths = []
        for i in range(len(src["images"])):
            paths.append(str(ov_dir / f"{i}.png"))
            collate.overview(i, scale).save(paths[-1])
        print(f"encoding {len(paths)} overviews at scale {scale}")
        regions, image_emb = BiomedCLIPEncoder(args.encoder, device=args.device).encode_images(paths)
        arrays = {"regions": regions.astype(np.float16), "image_emb": image_emb.astype(np.float32),
                  **{n: np.asarray(src[n]) for n in ("question_emb", "fact_emb", "case_text_emb")}}
        for n in ARRAYS:
            np.save(out / f"{n}.npy", arrays[n])

    names = {f.name for f in fields(Question)}
    questions = [Question.from_dict({k: v for k, v in r.items() if k in names}) for r in src["questions"]]
    retriever = EntityRetriever.load(args.concept_retriever, src["facts"]) if args.concept_retriever else ZeroShotRetriever()
    report = retrieve_and_write(
        out, questions, src["facts"], src["images"],
        image_index=np.array([r["image_index"] for r in src["questions"]]),
        case_idx=np.array([c["image"] for c in src["case_images"]]),
        case_labels={int(c["image"]): list(c["labels"]) for c in src["case_images"]},
        case_texts=[c["text"] for c in src["case_images"]],
        arrays=arrays, retriever=retriever, n_concepts=meta["n_concepts"], n_cases=meta["n_cases"],
        near_duplicate_cos=meta["near_duplicate_cos"],
        meta_extra={"encoder": args.encoder, "encoded_key": key, "overview_scale": scale, "source_pools": str(args.pools)},
        t0=t0)
    print(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
