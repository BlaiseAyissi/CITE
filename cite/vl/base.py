"""What every model on the backbone shares."""
from __future__ import annotations

from typing import List, Sequence

from torch import nn

from ..config import VL, VLConfig
from ..units import UnitLayout
from .backbone import mask_query_images
from .inputs import IM_END, Item


class VLBase(nn.Module):
    def __init__(self, backbone, proc, layout: UnitLayout, cfg: VLConfig = VL):
        super().__init__()
        self.backbone, self.proc, self.layout, self.vcfg = backbone, proc, layout, cfg
        self.im_end = proc.tokenizer.convert_tokens_to_ids(IM_END)

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    @staticmethod
    def query_index(items: Sequence[Item]) -> List[int]:
        idx, n = [], 0
        for it in items:
            idx.append(n)
            n += len(it.images)
        return idx

    def pixels(self, enc, z=None, query_image=None):
        pv, thw = enc["pixel_values"].to(self.device), enc["image_grid_thw"].to(self.device)
        if z is not None:
            pv = mask_query_images(pv, thw, query_image, z.to(self.device), self.layout.grid, self.vcfg.fill)
        return pv, thw

    def logits(self, enc, pv, thw):
        return self.backbone(input_ids=enc["input_ids"].to(self.device),
                             attention_mask=enc["attention_mask"].to(self.device),
                             pixel_values=pv, image_grid_thw=thw).logits

    def generate_text(self, enc, pv, thw) -> List[str]:
        """Greedy answers."""
        ids = enc["input_ids"].to(self.device)
        out = self.backbone.generate(input_ids=ids, attention_mask=enc["attention_mask"].to(self.device),
                                     pixel_values=pv, image_grid_thw=thw, max_new_tokens=self.vcfg.max_new_tokens,
                                     do_sample=False, eos_token_id=self.im_end,
                                     pad_token_id=self.proc.tokenizer.pad_token_id)
        return [s.strip() for s in self.proc.tokenizer.batch_decode(out[:, ids.size(1):], skip_special_tokens=True)]
