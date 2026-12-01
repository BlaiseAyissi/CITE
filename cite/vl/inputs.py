"""Chat prompts, batch encoding and answer-token losses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from ..config import POOLS, VL, VLConfig

IMAGE_PAD = "<|image_pad|>"
IM_END = "<|im_end|>"


def user_text(cfg: VLConfig, question: str, facts: Sequence[str] = (), case_labels: Optional[Sequence[str]] = None) -> str:
    lines = [cfg.instruction, f"Question: {question}"]
    if facts:
        lines += ["Cited knowledge:"] + [f"- {f}" for f in facts]
    if case_labels is not None:
        lines.append("Cited similar case (second image) shows: " + (", ".join(case_labels) or POOLS.no_labels_text))
    return "\n".join(lines)


def messages(cfg: VLConfig, question: str, facts=(), case_labels=None, answer: Optional[str] = None,
             support: bool = False, n_images: int = 1) -> list:
    content = [{"type": "image"} for _ in range(n_images)]
    content.append({"type": "text", "text": user_text(cfg, question, facts, case_labels)})
    msgs = [{"role": "user", "content": content}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    if support:
        msgs.append({"role": "user", "content": [{"type": "text", "text": cfg.support_question}]})
    return msgs


@dataclass
class Item:

    msgs: list
    images: list
    answer: Optional[str] = None


def _image_tokens(img, merge: int = 2, patch: int = 14) -> int:
    w, h = img.size
    return (h // patch) * (w // patch) // (merge * merge)


def encode(proc, items: Sequence[Item], cfg: VLConfig = VL, left_pad: bool = False) -> dict:
    prompts = [proc.apply_chat_template(it.msgs, add_generation_prompt=True, tokenize=False) for it in items]
    texts = [p + it.answer + IM_END if it.answer is not None else p for p, it in zip(prompts, items)]
    images = [im for it in items for im in it.images]
    tok = proc.tokenizer
    tok.padding_side = "left" if left_pad else "right"
    enc = proc(text=texts, images=images or None, return_tensors="pt", padding=True)
    labels = torch.full_like(enc["input_ids"], -100)
    for i, (p, it) in enumerate(zip(prompts, items)):
        if it.answer is None:
            continue
        expanded = p
        for img in it.images:  # the processor expands each image pad to the image's token count
            expanded = expanded.replace(IMAGE_PAD, "\x00" * _image_tokens(img), 1)
        plen = len(tok(expanded.replace("\x00", IMAGE_PAD), add_special_tokens=False)["input_ids"])
        n = int(enc["attention_mask"][i].sum())
        start = (enc["input_ids"].size(1) - n) if left_pad else 0
        labels[i, start + plen : start + n] = enc["input_ids"][i, start + plen : start + n]
    enc["labels"] = labels
    return enc


def _target_logprobs(logits: torch.Tensor, labels: torch.Tensor):
    tgt = labels[:, 1:]
    rows, pos = (tgt != -100).nonzero(as_tuple=True)
    lp = torch.log_softmax(logits[:, :-1][rows, pos].float(), dim=-1)
    return lp.gather(-1, tgt[rows, pos].unsqueeze(-1)).squeeze(-1), rows


def per_example_lm(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    lp, rows = _target_logprobs(logits, labels)
    z = lp.new_zeros(labels.size(0))
    return -z.index_add(0, rows, lp) / z.index_add(0, rows, torch.ones_like(lp)).clamp(min=1.0)


def sum_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    lp, rows = _target_logprobs(logits, labels)
    return lp.new_zeros(labels.size(0)).index_add(0, rows, lp)


def kd_loss(logits: torch.Tensor, labels: torch.Tensor, teacher: Sequence) -> torch.Tensor:
    terms = []
    for i in range(labels.size(0)):
        if teacher[i] is None:
            continue
        pos = torch.nonzero(labels[i, 1:] != -100).squeeze(-1)
        ids, t_lp = teacher[i]
        n = min(len(pos), ids.size(0))
        if n == 0:
            continue
        s_lp = torch.log_softmax(logits[i, pos[:n]].float(), dim=-1).gather(-1, ids[:n].to(logits.device).long())
        t = torch.softmax(t_lp[:n].to(logits.device).float(), dim=-1)
        terms.append((t * (torch.log(t.clamp(min=1e-12)) - s_lp)).sum(-1))
    return torch.cat(terms).mean() if terms else logits.sum() * 0.0
