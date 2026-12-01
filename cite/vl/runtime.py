"""Shared plumbing of the training and evaluation scripts."""
from __future__ import annotations

import argparse
import contextlib
import json
import random
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ..config import PURSUIT, VL, PursuitConfig
from .backbone import load_processor, load_vl, tiny_vl
from .one_shot import VLCite
from .pooldata import PoolData
from .pursuit import VLPursuit
from .teacher import VLTeacher

MODELS = Path("runs/models")
REPORTS = Path("reports")


def add_runtime_args(ap: argparse.ArgumentParser, batch_size: int, training: bool = False) -> None:
    ap.add_argument("--image-root", type=Path, help="dataset image folder, when the pools were built elsewhere")
    ap.add_argument("--backbone", default=VL.backbone if training else None,
                    help="Lingshu-7B folder or hub id" + ("" if training else " (default: the run's)"))
    if training:
        ap.add_argument("--tiny", action="store_true", help="tiny random backbone; --backbone is the processor folder")
        ap.add_argument("--seed", default=42, type=int)
    ap.add_argument("--batch-size", default=batch_size, type=int)
    ap.add_argument("--limit", type=int, help="use only the first N questions of each split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--memory-fraction", type=float, help="cap on the share of GPU memory")


def setup(args):
    """Cap the GPU memory share; return the autocast context factory for the device."""
    if not args.device.startswith("cuda"):
        return contextlib.nullcontext
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    return lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(idx, size, collate, shuffle=False, rng=None):
    idx = list(idx)
    if shuffle:
        rng.shuffle(idx)
    for a in range(0, len(idx), size):
        yield collate(idx[a : a + size])


def peak_gpu_gb(device: str) -> Optional[float]:
    return round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.startswith("cuda") else None


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recorded(default, values: Optional[dict]):
    """The settings a run recorded, over today's defaults; unknown names are ignored."""
    names = {f.name for f in fields(default)}
    return replace(default, **{k: tuple(v) if isinstance(v, list) else v
                               for k, v in (values or {}).items() if k in names})


# ---------------------------------------------------------------- checkpoints


def trainable_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def load_trainable_state(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    own = dict(model.named_parameters())
    missing = [k for k, v in own.items() if v.requires_grad and k not in state]
    unknown = [k for k in state if k not in own]
    if missing or unknown:
        raise KeyError(f"checkpoint mismatch: missing {missing[:3]}, unknown {unknown[:3]}")
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v.to(own[k].dtype))


def load_adapter(model: torch.nn.Module, ckpt: Path) -> int:
    """Copy the backbone adapter of another run's checkpoint; returns the number of tensors copied."""
    own = dict(model.named_parameters())
    src = {k: v for k, v in torch.load(ckpt, map_location="cpu").items() if k.startswith("backbone.")}
    hit = [k for k, v in src.items() if k in own and own[k].shape == v.shape]
    if not hit:
        raise SystemExit(f"{ckpt}: no adapter tensor matched")
    with torch.no_grad():
        for k in hit:
            own[k].copy_(src[k].to(own[k].dtype))
    return len(hit)


def float_trainable(model: torch.nn.Module) -> torch.nn.Module:
    """Trainable weights in fp32; the frozen backbone keeps its dtype."""
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


# ---------------------------------------------------------------- models


def load_backbone(path: str, cfg=VL, tiny: bool = False):
    if not tiny:
        return load_vl(path, cfg)
    proc = load_processor(path, cfg)
    return tiny_vl(len(proc.tokenizer), cfg), proc


def build_pursuit(backbone_path: str, data: PoolData, device: str, pcfg: PursuitConfig = PURSUIT,
                  tiny: bool = False) -> VLPursuit:
    backbone, proc = load_backbone(backbone_path, VL, tiny)
    return float_trainable(VLPursuit(backbone, proc, data.layout, VL, pcfg).to(device))


def load_pursuit(model: VLPursuit, run_dir: Path, policy: Optional[str] = None) -> None:
    """The reader's adapter from ckpt.pt, and the policy from policy_<policy>.pt when given."""
    state = torch.load(run_dir / "ckpt.pt", map_location="cpu")
    own = dict(model.named_parameters())
    need = [n for n, p in own.items() if p.requires_grad and not n.startswith("policy.")]
    missing = [k for k in need if k not in state]
    if missing or any(k not in own for k in state):
        raise KeyError(f"{run_dir / 'ckpt.pt'} does not match the reader: missing {missing[:3]}")
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v.to(own[k].dtype))
    if policy:
        model.policy.load_state_dict(torch.load(run_dir / f"policy_{policy}.pt", map_location="cpu"))


def open_pursuit(run_dir: Path, data: PoolData, device: str, policy: Optional[str] = None, backbone: Optional[str] = None):
    """(model in eval mode, the run's settings) of a trained pursuit."""
    run = read_json(run_dir / "run.json")
    model = build_pursuit(backbone or run["backbone"], data, device, recorded(PURSUIT, run.get("pursuit")),
                          run["backbone"] == "tiny")
    load_pursuit(model, run_dir, policy)
    return model.eval(), run


def open_baseline(run_dir: Path, data: PoolData, device: str, backbone: Optional[str] = None):
    """(model in eval mode, the run's settings) of a trained teacher or one-shot CITE."""
    run = read_json(run_dir / "run.json")
    cfg = recorded(VL, run["vl"])
    net, proc = load_backbone(backbone or run["backbone"], cfg, run["backbone"] == "tiny")
    if run["model_kind"] == "vl-cite":
        model = VLCite(net, proc, data.dims, len(data.answer_vocab), data.layout, cfg)
    else:
        model = VLTeacher(net, proc, data.layout, cfg)
    model = model.to(device)
    load_trainable_state(model, torch.load(run_dir / "ckpt.pt", map_location=device))
    return model.eval(), run
