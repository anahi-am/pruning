# Structured pruning pipeline for Ultralytics YOLO models

Removes filters from trained YOLO checkpoints to produce physically smaller,
faster models with minimal accuracy loss.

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
│   ├── fine_tuning.py     # Kaggle fine-tuning script
│   ├── fine_tuning_smoke.py # Colab smoke test
│   └── evaluate_model.py  # Colab-ready evaluation script
├── docs/
│   ├── project-direction.md  # Use cases and model goals
│   ├── pruning-decisions.md  # Pruning ratio and scoring decisions
│   └── smoke-test.md         # Fine-tuning smoke test report and plan
├── pyproject.toml
└── README.md
```

## Benchmarks

See docs/pruning-decisions.md for the pruning ratio decision log

## Reproducing Results

Run the evaluation in Google Colab against COCO val2017:

1. Open a new Colab notebook with a T4 GPU runtime
2. Paste the contents of `src/evaluate_model.py` and run all cells

The script pulls the original model from Ultralytics and the pruned checkpoint
from [Anahia/yolo26n_pruned](https://huggingface.co/Anahia/yolo26n_pruned) automatically.
No manual uploads required.

## Fine-Tuning on Kaggle

The pruned checkpoint can be fine-tuned on full COCO with `src/fine_tuning.py`.

1. Create a Kaggle notebook with a GPU accelerator and Internet enabled
2. Add the dataset `alifshahariar/ms-coco-2017-dataset-yolo-format` via Add Input
3. Add a Kaggle secret named `HF_TOKEN` with write access to Hugging Face
4. Paste the contents of `src/fine_tuning.py` into the notebook and run the cells in order

The dataset is already in YOLO format and mounts at
`/kaggle/input/datasets/alifshahariar/ms-coco-2017-dataset-yolo-format/coco`:

```
train/
  images/
  labels/
val/
  images/
  labels/
```

The script:

- builds `/kaggle/working/coco_finetune.yaml` from the dataset layout
- validates sampled labels (5 fields, class IDs 0 to 79) before training
- redirects Ultralytics label caches to `/kaggle/working/label_caches` so
  `/kaggle/input` is never written to
- pulls `yolo26n_c3k2_pruned_015.pt` from `Anahia/yolo26n_pruned` and verifies its SHA and parameter count
- trains the loaded pruned module directly, bypassing the `model.yaml` rebuild
  that would otherwise reconstruct the unpruned architecture
- trains for `EPOCHS` epochs in `SESSION_EPOCHS` chunks and writes
  `/kaggle/working/yolo26n_pruned_finetuned.pt`
- uploads `last.pt` and `best.pt` to `Anahia/yolo26n_pruned_finetuned` after
  each epoch
- runs `val()` on the fine-tuned checkpoint

Outputs:

- `/kaggle/working/runs/train/pruned_finetune/weights/last.pt`
- `/kaggle/working/runs/train/pruned_finetune/weights/best.pt`
- `/kaggle/working/yolo26n_pruned_finetuned.pt`
- `Anahia/yolo26n_pruned_finetuned/last.pt`
- `Anahia/yolo26n_pruned_finetuned/best.pt`

Notes:

- `/kaggle/input` is read only. The script redirects Ultralytics label caches to
  `/kaggle/working/label_caches` so labels are scanned once and reused
- the run targets 30 epochs total with `close_mosaic=7` and `patience=15`
- training uses explicit `AdamW` at `lr0=1e-4` with `warmup_epochs=1`; `optimizer="auto"` is avoided because on full COCO it switches to `MuSGD` at lr=0.01 and ignores `lr0`
- each session stops after `SESSION_EPOCHS=10` epochs, so the run fits in three
  Kaggle sessions
- the first session uses `RESUME=False`. On later sessions set `RESUME=True` so
  the script downloads `last.pt` from Hugging Face and continues the same run
- if the HF secret or upload is unavailable, set `UPLOAD_CHECKPOINTS=False` for
  a local-only run
- if the label check fails, the dataset class IDs do not match the 80 class COCO order

## Tests

```bash
uv run pytest -q
```

Integration tests use the real `yolo26n.pt` weights and are marked `integration`.
