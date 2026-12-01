"""The full-image teacher: accuracy reference, distillation source and source of the attention target."""
from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Sequence

import torch

from .backbone import cell_of_rows
from .base import VLBase
from .inputs import IMAGE_PAD, Item, encode, messages, per_example_lm, sum_logprob


@contextlib.contextmanager
def eager_attention(model):
    """Run the language model with eager attention, which returns attention maps."""
    cfgs = [model.config] + [c for c in (getattr(model.config, "text_config", None),) if c is not None]
    old = [c._attn_implementation for c in cfgs]
    try:
        for c in cfgs:
            c._attn_implementation = "eager"
        yield
    finally:
        for c, o in zip(cfgs, old):
            c._attn_implementation = o


class VLTeacher(VLBase):
    def items(self, batch, answers=None) -> List[Item]:
        answers = [None] * len(batch["questions"]) if answers is None else answers
        return [Item(messages(self.vcfg, q), [img], a)
                for q, img, a in zip(batch["questions"], batch["query_images"], answers)]

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        enc = encode(self.proc, self.items(batch, batch["answers"]), self.vcfg)
        lm = per_example_lm(self.logits(enc, *self.pixels(enc)), enc["labels"].to(self.device)).mean()
        return {"loss": lm, "lm": lm.detach()}

    @torch.no_grad()
    def generate(self, batch) -> List[str]:
        enc = encode(self.proc, self.items(batch), self.vcfg, left_pad=True)
        return self.generate_text(enc, *self.pixels(enc))

    @torch.no_grad()
    def answer_topk(self, batch, k: int) -> list:
        """Per row, top-k (ids, log-probs) at each answer token: the cached distillation signal."""
        enc = encode(self.proc, self.items(batch, batch["answers"]), self.vcfg)
        logits, labels = self.logits(enc, *self.pixels(enc)), enc["labels"].to(self.device)
        out = []
        for i in range(labels.size(0)):
            pos = torch.nonzero(labels[i, 1:] != -100).squeeze(-1)
            v, ids = torch.log_softmax(logits[i, pos].float(), -1).topk(k, -1)
            out.append((ids.to(torch.int32).cpu(), v.to(torch.float16).cpu()))
        return out

    @torch.no_grad()
    def cell_saliency(self, batch, answers: Optional[Sequence[str]] = None) -> torch.Tensor:
        """[B, cells] attention from the answer-predicting positions to each cell's image tokens, averaged over
        heads and the configured layers; the sink token is dropped."""
        answers = list(batch["answers"] if answers is None else answers)
        enc = encode(self.proc, self.items(batch, answers), self.vcfg)
        ids, labels = enc["input_ids"].to(self.device), enc["labels"].to(self.device)
        pv, thw = self.pixels(enc)
        with eager_attention(self.backbone):
            attentions = self.backbone(input_ids=ids, attention_mask=enc["attention_mask"].to(self.device),
                                       pixel_values=pv, image_grid_thw=thw, output_attentions=True).attentions
        if not attentions or attentions[0] is None:
            raise RuntimeError("the backbone returned no attention maps")
        pad = self.proc.tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        tokens = []
        for layer in attentions:  # [B, heads, S, S]
            rows = []
            for i in range(ids.size(0)):
                predicting = torch.nonzero(labels[i, 1:] != -100).squeeze(-1)
                image = torch.nonzero(ids[i] == pad).squeeze(-1)
                rows.append(layer[i].float().mean(0)[predicting][:, image].mean(0))
            tokens.append(torch.stack(rows))
        tokens = torch.stack(tokens, 1)  # [B, layers, image tokens]
        tokens[..., : self.vcfg.attention_sink_tokens] = 0
        grid = self.layout.grid
        _, h, w = thw[0].tolist()
        cell = cell_of_rows(h, w, grid)[::4].to(self.device)  # merged token k covers pixel rows 4k..4k+3
        per_layer = torch.zeros(*tokens.shape[:2], grid * grid, device=self.device).index_add_(2, cell, tokens)
        hi = min(self.vcfg.attention_layers[1], per_layer.size(1))
        lo = min(self.vcfg.attention_layers[0], hi - 1)
        return per_layer[:, lo:hi].mean(1).cpu()

    def answer_logprob(self, batch, answers, keep_regions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B] log p(answer); keep_regions [B, cells] masks the other cells."""
        enc = encode(self.proc, self.items(batch, answers), self.vcfg)
        z = None if keep_regions is None else keep_regions.float()
        logits = self.logits(enc, *self.pixels(enc, z, list(range(len(answers)))))
        return sum_logprob(logits, enc["labels"].to(self.device))
