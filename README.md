# Replayable evidence pursuit

A medical visual question answering model that makes every decision from the evidence it shows.

It starts from the question and a low-resolution overview of the image. In each round a reader (Lingshu-7B with LoRA)
answers from the current **evidence card**, and a look policy that reads only the reader's states on that card reveals
four more image cells at full resolution. Two facts and one prior case are retrieved from the question and the
overview. The model answers once its probability passes a threshold set by Learn-then-Test, and defers otherwise.
Where it looks, what it consults, what it answers and whether it defers can all be recomputed from the final card.

```
question + overview -> facts, case -> evidence card -> reader -> p(answer) >= lambda ?  yes: answer
                                          ^                                             no:  reveal 4 cells, again
                                          |---------------- look policy <----------------|   (after 4 rounds: defer)
```

## Layout

| Path | Contents |
|---|---|
| `cite/config.py` | every default setting |
| `cite/units.py` | the evidence units and their fixed order (49 cells, 8 facts, 4 cases) |
| `cite/data/` | SLAKE, VQA-RAD and the SLAKE knowledge graph |
| `cite/pools/` | BiomedCLIP encodings, fact retriever, prior-case retrieval |
| `cite/vl/pursuit.py` | **the method**: evidence card, reader, look policy, rollout and replay |
| `cite/vl/teacher.py` | the full-image teacher |
| `cite/vl/one_shot.py`, `selector.py` | one-shot CITE, the main baseline |
| `cite/vl/runtime.py` | checkpoints, loading, script plumbing |
| `cite/eval/` | accuracy, deferral, faithfulness, plausibility, statistics (NumPy / SciPy only) |
| `scripts/` | one entry point per step, and three run files |
| `tests/` | unit tests, including the two by-construction guarantees |

## Setup

Python 3.10 or newer. Training peaks at about 22 GB of GPU memory at batch size 8.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run everything from this folder.

- **Backbone**: download [Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B) and pass its folder.
- **SLAKE**: put the release at `data/slake/Slake1.0` (`train.json`, `validate.json`, `test.json`, `imgs/`, `KG/`, `mask.txt`).
- **VQA-RAD** (optional): `data/rad-vqa.zip` (the release's JSON) and its images in `data/vqarad_images`.
- **BiomedCLIP** is downloaded by `open_clip` the first time the pools are built. Offline, point `1_prepare.sh` at a
  local copy with `ENCODER=local-dir:/path/biomedclip`.

## Run

```bash
bash scripts/1_prepare.sh  slake data/slake/Slake1.0
bash scripts/2_train.sh    slake 42 /path/Lingshu-7B data/slake/Slake1.0
bash scripts/3_evaluate.sh slake 42 /path/Lingshu-7B data/slake/Slake1.0
```

Arguments are the dataset, the seed, the backbone folder and the image folder. Finished steps are skipped, so a run can
be resumed. GPU 0 is used unless `CUDA_VISIBLE_DEVICES` says otherwise, and `MEM_FRAC=0.45` caps its memory share.

### What each step does

| Step | Script | Output |
|---|---|---|
| Pools from the full image | `build_pools`, `train_concept_retriever` | `runs/pools/slake`, `runs/retriever/slake` |
| Pools from the overview | `build_overview_pools`, `train_concept_retriever` | `runs/pools/slake_ov`, `runs/retriever/slake_ov` |
| Teacher | `train_vl --model teacher`, `teacher_saliency_vl` | `runs/models/vl-teacher_slake_s42` |
| One-shot CITE | `train_vl --model cite`, `deferral_scores_vl` | `runs/models/vl-cite_slake_s42` |
| Reader | `train_pursuit reader` | `runs/models/vl-pursuit_slake_s42` |
| Policy target | `occlusion_target` | `cell_occlusion_{train,val}.pt` in the same folder |
| Look policy | `train_pursuit policy --target occlusion` | `policy_occlusion.pt` in the same folder |
| Rollouts | `rollout_pursuit --policy occlusion` | `rollouts_occlusion_*.jsonl` in the same folder |
| Accuracy, deferral, leakage, plausibility | `evaluate_pursuit`, `evaluate` | `reports/pursuit_*.json`, `reports/eval_*.json` |
| Card and citation faithfulness | `faithfulness_pursuit`, `faithfulness_vl` | `reports/faithfulness_*.json` |

Run one step with `python -m scripts.<name> --help`. `--policy attention` is the ablation trained on the teacher's
attention, and `--policy random` reveals cells at random with the same reader.

Checkpoints of runs made before this cleanup load unchanged. Their policy file is `policy_bootstrap.pt`, so pass
`--policy bootstrap` to the rollout and evaluation scripts.

### Smoke run on a CPU

`--tiny` replaces the backbone by a tiny random one and needs only Lingshu-7B's processor files:

```bash
python -m scripts.train_vl --model teacher --tiny --backbone /path/Lingshu-7B --pools runs/pools/slake \
    --limit 8 --epochs 1 --batch-size 2 --device cpu
```

## Results

SLAKE test, seed 42 (1,061 questions, strict exact match). Avg is the mean of open and closed accuracy. Answered and
error are at the Learn-then-Test threshold (alpha 0.05, delta 0.10). Leakage is what the pattern of shown units adds to
a probe of the answer. Sufficiency (lower is better) and comprehensiveness (higher is better) are of the shown evidence.

| Model | Open | Closed | Avg | vs teacher [95% CI] | Answered | Error | Cells | Leakage | Suff. | Comp. |
|---|---|---|---|---|---|---|---|---|---|---|
| Full-image teacher | 81.7 | 92.1 | 86.9 | | | | all | | | |
| One-shot CITE | 83.3 | 89.2 | 86.2 | -0.7 [-2.4, +1.1] | 75.7% | 3.7% | 12 | +12.6 | -0.039 | +0.045 |
| Pursuit, random looks | 78.6 | 89.2 | 83.9 | -3.0 [-5.0, -0.9] | 72.5% | 4.9% | 0.57 | -0.4 | not run | not run |
| Pursuit, attention policy | 80.2 | 90.9 | 85.5 | -1.4 [-3.3, +0.6] | 73.5% | 4.9% | 0.70 | +0.9 | -0.033 | +0.078 |
| **Pursuit, occlusion policy** | 82.3 | 90.9 | 86.6 | -0.3 [-2.1, +1.6] | 74.4% | 5.4% | 0.75 | +0.4 | -0.026 | +0.092 |

- One seed. The 1.5-point non-inferiority margin (H1) is not established: the CI's lower bound is -2.1.
- The 5.4% test error is above alpha, but 43 errors in 789 answers do not show the bound broken (p = 0.30).
- The attention policy was scored on test before the occlusion policy was developed. The occlusion target was chosen on
  validation, and the occlusion policy was scored on test once.
- The cell order of the pursuit does not match the reader's full-image occlusion on erasure (AOPC 0.023 against 0.086).
- VQA-RAD results are withheld: the teacher is far below published accuracy there and the cause is not known yet.


## Tests

```bash
CITE_PROCESSOR=/path/Lingshu-7B CITE_POOLS=runs/pools/slake CITE_IMAGES=data/slake/Slake1.0 pytest -q
```

Without those variables, the tests that need the processor or a built pool are skipped.
