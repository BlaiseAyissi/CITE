from __future__ import annotations

from typing import Optional, Sequence

import torch

from ..config import VL, VLConfig


def _transformers_version():
    import transformers

    return tuple(int(x) for x in transformers.__version__.split(".")[:2])


def load_processor(path: str, cfg: VLConfig = VL):
    from transformers import AutoProcessor

    # use_fast=False: the patch order used here is that of the slow (PIL) image processor
    proc = AutoProcessor.from_pretrained(path, min_pixels=cfg.case_image_size ** 2, max_pixels=cfg.image_size ** 2,
                                         use_fast=False)
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    return proc


def per_image_vision(model):
    """Run the vision tower one image at a time: same outputs, far less attention memory."""
    vis = next(m for n, m in model.named_modules() if n.endswith("visual"))
    if getattr(vis, "_per_image", False):
        return model
    orig = vis.forward

    def cat(outs):
        if isinstance(outs[0], torch.Tensor):  # transformers 4.x
            return torch.cat(outs, 0)
        first = outs[0]  # transformers 5.x returns an output object
        return type(first)(**{k: torch.cat([o[k] for o in outs], 0) if isinstance(first[k], torch.Tensor) else first[k]
                              for k in first.keys()})

    def forward(hidden_states, grid_thw, **kwargs):
        sizes = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
        outs, start = [], 0
        for k, s in enumerate(sizes):
            outs.append(orig(hidden_states[start : start + s], grid_thw=grid_thw[k : k + 1], **kwargs))
            start += s
        return cat(outs)

    vis.forward = forward
    vis._per_image = True
    return model


def apply_lora(model, cfg: VLConfig = VL):
    from peft import LoraConfig, get_peft_model

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                            target_modules=cfg.lora_target_regex, task_type="CAUSAL_LM"))


def load_vl(path: str, cfg: VLConfig = VL, dtype: torch.dtype = torch.bfloat16):
    """(LoRA-wrapped backbone, processor) from a local folder or a hub id."""
    from transformers import Qwen2_5_VLForConditionalGeneration

    key = "dtype" if _transformers_version() >= (4, 56) else "torch_dtype"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, attn_implementation="sdpa", **{key: dtype})
    return apply_lora(per_image_vision(model), cfg), load_processor(path, cfg)


def tiny_vl(vocab_size: int, cfg: VLConfig = VL, seed: int = 0):
    import transformers
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(seed)
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=14,
                  spatial_merge_size=2, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[1], in_channels=3)
    text = dict(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=8192,
                rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]})
    ids = dict(image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653)
    if hasattr(transformers, "Qwen2_5_VLTextConfig"):
        conf = Qwen2_5_VLConfig(text_config=text, vision_config=vision, **ids)
    else:
        conf = Qwen2_5_VLConfig(vision_config=vision, **text, **ids)
    return apply_lora(per_image_vision(Qwen2_5_VLForConditionalGeneration(conf)), cfg)


def cell_of_rows(h: int, w: int, grid: int, merge: int = 2) -> torch.Tensor:
    rows = torch.arange(h * w)
    block, inner = rows // (merge * merge), rows % (merge * merge)
    bh, bw = block // (w // merge), block % (w // merge)
    ph, pw = bh * merge + inner // merge, bw * merge + inner % merge
    return (ph // (h // grid)) * grid + pw // (w // grid)


def cell_token_index(image_size: int, grid: int, patch: int = 14, merge: int = 2) -> torch.Tensor:
    side = image_size // (patch * merge)
    per = side // grid
    if per * grid != side:
        raise ValueError(f"{side} tokens per row do not split into a {grid} x {grid} grid")
    return torch.tensor([[(r * per + i) * side + c * per + j for i in range(per) for j in range(per)]
                         for r in range(grid) for c in range(grid)])


def image_row_slices(image_grid_thw: torch.Tensor):
    sizes = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    out, start = [], 0
    for s in sizes:
        out.append(slice(start, start + s))
        start += s
    return out


def mask_query_images(pixel_values: torch.Tensor, image_grid_thw: torch.Tensor, query_image: Sequence[int],
                      z_cells: torch.Tensor, grid: int, fill: float = VL.fill, merge: int = 2,
                      fill_rows: Optional[Sequence[torch.Tensor]] = None) -> torch.Tensor:
    slices = image_row_slices(image_grid_thw)
    parts, last = [], 0
    for i, img in enumerate(query_image):
        sl = slices[img]
        _, h, w = image_grid_thw[img].tolist()
        parts.append(pixel_values[last : sl.start])
        z = z_cells[i, cell_of_rows(h, w, grid, merge).to(z_cells.device)].to(pixel_values.dtype).unsqueeze(-1)
        if fill_rows is None:
            alt = fill
        else:
            alt = fill_rows[i].to(pixel_values.device, pixel_values.dtype)
            if alt.shape != pixel_values[sl].shape:
                raise ValueError(f"fill rows {tuple(alt.shape)} do not match {tuple(pixel_values[sl].shape)}")
        parts.append(z * pixel_values[sl] + (1 - z) * alt)
        last = sl.stop
    parts.append(pixel_values[last:])
    return torch.cat(parts, dim=0)


def overview_image(img, scale: float, blank_level: int = 128):
    from PIL import Image

    w, h = img.size
    if scale <= 0:
        return Image.new("RGB", (w, h), (blank_level,) * 3)
    small = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BOX)
    return small.resize((w, h), Image.BICUBIC)
