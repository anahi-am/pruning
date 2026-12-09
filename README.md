# Structured pruning pipeline for Ultralytics YOLO models

Removes filters from trained YOLO checkpoints to find redundant channels and
study how accuracy recovers after fine-tuning.

## Installation

```bash
uv add ultralytics torch torchvision
```

## Quickstart

```python
from src.prune_model import prune_yolo_model

prune_yolo_model(
    model_path="yolo26n.pt",
    scope="c3k2-internal",
    ratio=0.15,
    output_path="yolo26n_c3k2_pruned_015.pt",
)
```

Defaults are `scope="c3k2-internal"`, `ratio=0.15`, and `scoring="l1"`.
The previous boundary pipeline is still available:

```python
prune_yolo_model(
    model_path="yolo26n.pt",
    scope="boundary",
    ratio=0.15,
    output_path="yolo26n_pruned.pt",
)
```

## Scoring

The ratio decides how many channels to remove per layer; the scoring method
decides which channels survive. Three methods are available:

- `l1` (default): rank filters by L1 magnitude, `|W|.sum(dim=(1, 2, 3))`. Needs
  no calibration data and is deterministic.
- `bn`: rank filters by the scale (gamma) of the BatchNorm that follows each
  convolution.
- `bn_l1`: multiply `|gamma|` by the filter L1 norm (Network Slimming).

`bn` and `bn_l1` fall back to L1 for convolutions without BatchNorm.

```python
prune_yolo_model(..., scope="boundary", scoring="bn_l1")
```

```bash
python -m src.prune_model --scope boundary --ratio 0.15 --scoring bn_l1
```

On coco8 with uniform layer ratios at ratio 0.05, L1 beat BN gamma (untuned
mAP50 0.2845 vs 0.0184) and BN-L1 (0.1658); at 0.10 all three collapsed. L1
remains the default. See docs/pruning-decisions.md for the full comparison.

## Layer Ratios

`layer_ratios` controls how the ratio is distributed across the network:

- `uniform`: apply the same ratio to every tracked output convolution.
- `depth` (default): exempt the first tracked convolution and the Detect head,
  then ramp the ratio linearly from 0 at the first tracked convolution to
  `ratio` at the deepest.

```python
prune_yolo_model(..., scope="boundary", layer_ratios="uniform")
```

```bash
python -m src.prune_model --scope boundary --ratio 0.15 --layer-ratios uniform
```

On coco8 with L1 scoring:

| ratio | layer ratios | params    | untuned mAP50 | 1-epoch mAP50 |
|-------|--------------|-----------|---------------|---------------|
| 0.05  | uniform      | 2,444,808 | 0.2845        | 0.2954        |
| 0.05  | depth        | 2,506,030 | 0.8419        | 0.8471        |
| 0.10  | uniform      | 2,332,312 | 0.0039        | 0.0045        |
| 0.10  | depth        | 2,447,937 | 0.4529        | 0.5087        |
| 0.15  | depth        | 2,391,142 | 0.3315        | —             |

`depth` is the default because it recovers far more accuracy at the same
nominal ratio, especially at 0.10. It prunes fewer parameters because it
protects early layers: at 0.10 it removes about 124k parameters (4.8%) versus
about 240k (9.3%) for `uniform`. At the current default of 0.15 it removes
about 181k parameters (7.0%, 2,572,280 to 2,391,142). The 0.15 row is the
current artifact.

The pipeline warns when effective parameter reduction exceeds 5%, not when the
nominal ratio does. The default depth 0.15 run removes 7.0% and warns, so
fine-tuning is expected. Depth 0.10 does not warn (4.8%); uniform 0.10 does
(9.3%).

`layer_ratios` applies only to `scope="boundary"`. The C3k2 internal scope uses
a uniform ratio across its selected targets.

## C3k2 Internal Pruning

`scope="c3k2-internal"` prunes only the hidden channel pair inside each
Bottleneck that is nested under a C3k2 layer. For every target it removes the
same mask from `cv1.conv` output and `cv2.conv` input, and prunes the matching
`cv1.bn`. The residual path, C3k2 outer `cv1`/`cv2`, split/concat channels, and
PSABlock attention are untouched.

The discovery walks recursively into nested C3k. On `yolo26n.pt` it finds 13
Bottleneck hidden pairs:

```bash
python -m src.prune_model --scope c3k2-internal --ratio 0.15 --dry-run
```

At `0.15`, the minimum-zero guard activates all 13 targets:

```text
Targets: 13 total, 13 active, 0 skipped
Params: 2,572,280 -> 2,514,276 (2.25% reduction)
```

The minimum-zero guard uses `floor(hidden_channels * ratio)` and skips a target
when the result is zero. At `0.05`, four targets were skipped; at `0.15`, every
target removes at least one filter.

## Project Structure

```
pruning/
├── src/
│   ├── __init__.py
│   ├── prune_model.py     # Core coordination logic
│   ├── c3k2_internal.py   # C3k2 Bottleneck hidden-channel pruning
│   ├── scoring.py         # L1, BatchNorm-gamma, and combined scoring
│   ├── dependency_graph.py# Architectural dependency mapping
│   ├── mask_generator.py  # Synchronized mask creation and layer ratios
│   ├── apply_masks.py     # Weight surgery and BatchNorm sync
│   ├── fine_tuning.py     # Modal fine-tuning pipeline
│   ├── fine_tuning_smoke.py # Colab smoke test
│   └── evaluate_model.py  # Colab-ready evaluation script
├── docs/
│   ├── project-direction.md  # Use cases and model goals
│   ├── pruning-decisions.md  # Pruning ratio and scoring decisions
│   ├── metrics.md            # Pruning and fine-tuning benchmark results
│   └── smoke-test.md         # Fine-tuning smoke test report and plan
├── demo/                     # Prune Lens browser demo (see demo/README.md)
├── pyproject.toml
└── README.md
```

## Benchmarks

See docs/metrics.md for pruning and fine-tuning results, and
docs/pruning-decisions.md for the pruning ratio decision log

## Interactive Demo

`demo/` contains Prune Lens, a browser demo that runs an uploaded video through
the unpruned, pruned, and pruned fine-tuned models with ONNX Runtime Web
(WebGPU with a WASM fallback) and shows detections and stats side by side. The
video stays on the device. See [demo/README.md](demo/README.md) for development,
testing, model export, and Vercel deployment.

## Reproducing Results

Run the evaluation in Google Colab against COCO val2017:

1. Open a new Colab notebook with a T4 GPU runtime
2. Paste the contents of `src/evaluate_model.py` and run all cells

The script pulls the original model from Ultralytics and the pruned checkpoint
from [Anahia/yolo26n_pruned](https://huggingface.co/Anahia/yolo26n_pruned) automatically.
No manual uploads required.

## Fine-Tuning on Modal

`src/fine_tuning.py` fine-tunes the pruned checkpoint on the full COCO
`train2017` split (118k images) and evaluates on the full `val2017` split
(5,000 images) on a Modal L4 GPU.

The full run started as a Kaggle script, but Kaggle needed the browser to stay
open for the whole training session, so it moved to a detached Modal job for
more reliable training.

One-time setup:

```bash
uv add --dev modal
uv run modal setup
uv run modal secret create huggingface HF_TOKEN=hf_xxx
```

Run:

```bash
uv run modal run --detach src/fine_tuning.py
```

The script:

- creates the `yolo-finetune` Modal volume and downloads COCO `train2017` and
  `val2017` into it once
- pulls `yolo26n_c3k2_pruned_015.pt` from `Anahia/yolo26n_pruned` and verifies
  its SHA256 and 2,514,276 parameter count
- trains the loaded pruned module directly, bypassing the `model.yaml` rebuild
  that would reconstruct the unpruned architecture
- trains 30 epochs with `close_mosaic=7`, `patience=15`, and explicit `AdamW`
  at `lr0=1e-4` with `warmup_epochs=1`
- uploads `last.pt` and `best.pt` to `Anahia/yolo26n_pruned_finetuned` after
  every epoch and commits the volume
- saves and uploads the final stripped model as
  `yolo26n_pruned_finetuned.pt`
- evaluates the final model on the full `val2017` split

Outputs:

- `Anahia/yolo26n_pruned_finetuned/best.pt`
- `Anahia/yolo26n_pruned_finetuned/last.pt`
- `Anahia/yolo26n_pruned_finetuned/yolo26n_pruned_finetuned.pt`
- Modal volume `yolo-finetune`: `/work/working/runs/train/pruned_finetune/`
  (curves, `results.csv`, weights) and
  `/work/working/yolo26n_pruned_finetuned.pt`

The job runs detached, so the local machine can disconnect. The function
timeout is 24h; if a run does not finish, set `RESUME=True` and rerun to
continue from `last.pt`.

Pull the training curves and metrics locally with:

```bash
uv run modal volume get yolo-finetune \
  /working/runs/train/pruned_finetune ./reports/finetune
```

### Fine-Tuning Results

Full COCO `val2017` (5,000 images, 36,335 instances), same loader for all models:

| model                         | P      | R      | mAP50  | mAP50-95 |
|-------------------------------|--------|--------|--------|----------|
| `yolo26n.pt` (unpruned)       | 0.6580 | 0.5161 | 0.5627 | 0.4024   |
| `yolo26n_c3k2_pruned_015.pt`  | 0.5576 | 0.3876 | 0.4133 | 0.2596   |
| `yolo26n_pruned_finetuned.pt` | 0.6543 | 0.5165 | 0.5565 | 0.3944   |
| change vs untuned             | +0.0967| +0.1289| +0.1432 (+34.6%) | +0.1348 (+51.9%) |

Fine-tuning recovers 98.9% of the unpruned mAP50 (0.5565 vs 0.5627) and 98.0% of
mAP50-95 (0.3944 vs 0.4024) on the same held-out split, so a small ~1 to 2%
relative gap remains.

Epoch progression on `val2017` (best checkpoint at epoch 23):

| epoch | mAP50  | mAP50-95 |
|-------|--------|----------|
| 1     | 0.5295 | 0.3686   |
| 5     | 0.5470 | 0.3858   |
| 10    | 0.5531 | 0.3913   |
| 15    | 0.5552 | 0.3929   |
| 20    | 0.5560 | 0.3937   |
| 23    | 0.5564 | 0.3942   |
| 24    | 0.5553 | 0.3936   |
| 30    | 0.5543 | 0.3930   |

Accuracy plateaus around epochs 17-23; the best checkpoint is epoch 23. Mosaic
closes for the final 7 epochs (epoch 24 onward).

COCO `test2017` has no public labels, so it cannot be scored locally; official
test scores require the COCO evaluation server. `val2017` is the standard
held-out evaluation split.

## Tests

```bash
uv run pytest -q
```

Integration tests use the real `yolo26n.pt` weights and are marked `integration`.
