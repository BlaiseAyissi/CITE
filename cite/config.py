"""Default settings. Every run records the values it used in its run.json."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class LayoutConfig:
    grid: int = 7  # grid x grid image cells
    n_concepts: int = 8  # facts retrieved per question
    n_cases: int = 4  # prior cases retrieved per question


@dataclass(frozen=True)
class DataConfig:
    slake_lang: str = "en"
    vqarad_val_questions: int = 190
    vqarad_val_seed: int = 0
    vqarad_json_member: str = "VQA_RAD Dataset Public.json"


@dataclass(frozen=True)
class PoolConfig:
    encoder: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    image_size: int = 224
    batch_size: int = 32
    concept_weights: Tuple[float, float] = (0.25, 1.0)  # zero-shot retriever: image and question weights
    near_duplicate_cos: float = 0.98  # training images at least this similar are never offered as cases
    no_labels_text: str = "no labeled structures"
    query_chunk: int = 1024


@dataclass(frozen=True)
class RetrieverConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 300
    eval_every: int = 10
    init_scale: float = 10.0
    alphas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # entity weight, chosen on validation
    seed: int = 0


@dataclass(frozen=True)
class VLConfig:
    """The vision-language backbone, the full-image teacher and the one-shot CITE baseline."""

    backbone: str = "lingshu-medical-mllm/Lingshu-7B"
    image_size: int = 392  # 28 x 28 patches, so each grid cell is exactly 4 x 4 patches
    case_image_size: int = 196
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_regex: str = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    gradient_checkpointing: bool = True

    instruction: str = "Answer the question about the medical image with a short phrase."
    support_question: str = "Is this answer supported by the cited evidence? Answer yes or no."
    max_new_tokens: int = 24
    fill: float = 0.0  # masked pixels in normalized space (the processor's mean color)

    # teacher saliency: attention from the answer to the image
    attention_layers: Tuple[int, int] = (16, 24)
    attention_sink_tokens: int = 1

    # one-shot CITE
    selector_dim: int = 768
    igm_heads: int = 8
    igm_ffn_mult: int = 4
    igm_steps: int = 4
    region_quota: int = 12
    fact_quota: int = 2
    case_quota: int = 1
    gate_init_std: float = 0.02
    gate_region_shift: float = 2.0 / 3.0 * math.log(0.1 / 1.1)  # hard-concrete offset of the regions' initial bias
    sample_temperature: float = 1.0
    region_scorer_dim: int = 256
    region_scorer_epochs: int = 8
    region_scorer_lr: float = 1e-3
    region_scorer_batch: int = 32
    baseline_momentum: float = 0.9
    support_every: int = 4
    support_neg_frac: float = 0.5
    support_negatives: Tuple[str, ...] = ("answer", "evidence", "delete")

    # losses
    kd_topk: int = 32
    lambda_kd: float = 1.0
    lambda_relevance: float = 1.0
    lambda_reinforce: float = 1.0
    lambda_sup: float = 0.5
    lambda_step: float = 0.1
    lambda_cons: float = 0.01

    # optimization
    lr: float = 1e-4
    selector_lr: float = 3e-4
    batch_size: int = 8
    epochs: int = 10
    cite_epochs: int = 6
    warmup_frac: float = 0.05
    patience: int = 3
    grad_clip: float = 1.0
    log_every: int = 100


@dataclass(frozen=True)
class PursuitConfig:
    """Replayable evidence pursuit."""

    overview_scale: float = 1 / 14
    blank_level: int = 128  # gray level shown when the overview scale is 0
    cells_per_round: int = 4
    max_rounds: int = 4
    n_facts: int = 2
    n_cases: int = 1

    # reader
    reader_budgets: Tuple[int, ...] = (0, 4, 8, 12, 16)
    reader_saliency_frac: float = 0.7
    saliency_eps: float = 1e-3
    reader_overview_scales: Tuple[float, ...] = (0.0, 1 / 28, 1 / 14, 1 / 8)
    reader_epochs: int = 4
    val_limit: int = 400
    val_budgets: Tuple[int, ...] = (0, 8, 16)

    # look policy
    policy_dim: int = 256
    policy_layer_frac: float = 0.7
    policy_init_std: float = 0.02
    policy_lr: float = 1e-3
    policy_epochs: int = 2
    occlusion_min_drop: float = 0.05  # nats

    grid_questions: int = 1000  # training questions behind the Learn-then-Test grid


@dataclass(frozen=True)
class FaithfulnessConfig:
    aopc_ks: Tuple[int, ...] = (1, 2, 4, 6, 8)
    region_ks: Tuple[int, ...] = (1, 2, 4, 8, 12)
    vl_batch_size: int = 8
    batch_size: int = 64
    probe_l2: float = 1e-2
    probe_max_iter: int = 500


@dataclass(frozen=True)
class DeferralConfig:
    alpha: float = 0.05  # target selective error
    delta: float = 0.10  # allowed probability that the guarantee fails
    n_thresholds: int = 200
    min_expected_answered: int = 50
    breach_level: float = 0.05
    ece_bins: int = 15


@dataclass(frozen=True)
class StatsConfig:
    n_bootstrap: int = 10_000
    confidence: float = 0.95
    power: float = 0.80


@dataclass(frozen=True)
class EvalConfig:
    h1_margin: float = 1.5  # Avg points
    chance_draws: int = 500
    hit_coverage: float = 0.25  # a cell "hits" a mask when at least this share of it is covered
    curve_points: int = 200


LAYOUT = LayoutConfig()
DATA = DataConfig()
POOLS = PoolConfig()
RETRIEVER = RetrieverConfig()
VL = VLConfig()
PURSUIT = PursuitConfig()
FAITHFULNESS = FaithfulnessConfig()
DEFERRAL = DeferralConfig()
STATS = StatsConfig()
EVAL = EvalConfig()
