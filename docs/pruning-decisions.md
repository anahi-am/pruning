# Pruning Ratio — Decision Log

## Initial default: 0.30

The pipeline launched with `DEFAULT_RATIO = 0.30`, removing 30% of tracked output channels per layer. Evaluation on coco8 after pruning (no fine-tuning) produced mAP50 = 0.0 across all tested configurations. The model emitted bounding boxes but all confidence scores were in the range 0.001–0.004, below NMS threshold, functionally equivalent to training from scratch with random weights.

Investigation identified two compounding causes:

-The primary cause was a structural bug: SPPF (layer 9) had a residual connection (`add=True`) that performs element-wise addition of its output `y` and its input `x`.
The pipeline was generating output masks for cv2 independently of the input mask, producing masks with equal channel counts but different indices. PyTorch accepted the addition without error because shapes matched, but the channels being summed were
semantically misaligned, corrupting all features from layer 9 onward — the entire neck and detection head.

-The secondary cause was that 30% structured pruning of a nano model with minimal redundancy destroys representational capacity even after the bug fix; the ratio sweep confirmed mAP50 remains near zero at ratio=0.10 without fine-tuning.

## A note on coco8

All evaluation figures in this document use coco8, the 8-image Ultralytics sanity dataset (`coco8.yaml`). It was chosen purely for speed — a full coco8 val run takes seconds on CPU, making it practical for ratio sweeps and quick checks during development. The numbers are not representative of real-world performance; they are
only used to confirm whether a pruned model is functional (mAP > 0) or collapsed (mAP ≈ 0).

Fine-tuning uses full COCO. coco8 appears in the fine-tuning
notebook only as a pre-train sanity check: if the loaded checkpoint scores below mAP50 = 0.001 on coco8, the run aborts immediately rather than wasting GPU hours on a broken model. The threshold is intentionally low — a 10% uniformly pruned model scores ~0.004 untuned, while the default depth allocation scores ~0.45, but both still reject a fully collapsed checkpoint (mAP50 = 0.0), such as one
produced by the SPPF bug.

## Ratio sweep after bug fix (coco8, untuned, uniform layer ratios)

| Ratio | mAP50 before fix | mAP50 after fix |
|-------|-----------------|-----------------|
| 0.01  | 0.58            | 0.86            |
| 0.05  | 0.037           | 0.28            |
| 0.10  | 0.0004          | 0.0039          |
| 0.30  | 0.0             | 0.0             |

## Default history: 0.10 then 0.15

The pipeline originally used 0.10. With depth allocation that removed 124,343 parameters (4.83%, 2,572,280 to 2,447,937) and left the model at 5.3 GFLOPs. That was too small to count as a meaningful compression result.

`DEFAULT_RATIO` is now 0.15. Only the deep cap changed; `layer_ratios="depth"` and its protection of early layers are unchanged. At 0.15 the model removes 181,138 parameters (7.04%) and drops to 5.2 GFLOPs. The untuned coco8 mAP50 is 0.3315, so the model is damaged but structurally intact. Fine-tuning is mandatory.

Current artifact, same filename `yolo26n_pruned.pt`:

- unfused params: 2,391,142
- fused params: 2,242,841
- GFLOPs: 5.2
- untuned coco8 mAP50: 0.3315
- HF commit: f2deafe
- sha256: d823c7b5cc2ff01c96a3f6f55339f0a782f0eb71b18ade2b8e6553840b2079c0

The 0.10 depth configuration remains the safer fallback (4.83%, mAP50 0.4529). At ratio=0.30 recovery requires significantly more epochs and may not reach original accuracy on a nano model.

`DEFAULT_LAYER_RATIOS` remains `depth`. A warning is emitted when effective parameter reduction exceeds 5%; the default 0.15 run now triggers it, so fine-tuning is expected. The pipeline does not perform fine-tuning itself; that is handled by the separate Modal run. The full training started as a Kaggle script, but Kaggle needed the browser kept open for the whole session, so it moved to a detached Modal job for more reliable training.

## Scoring methods

The mask generator keeps the top `(1 - ratio)` channels per output conv. Three
scoring methods are available via `scoring=` or `--scoring`:

- `l1` (default): `|W|.sum(dim=(1, 2, 3))` per filter. No calibration data.
- `bn`: `|gamma|` of the BatchNorm that follows the conv.
- `bn_l1`: `|gamma| * |W|.sum(dim=(1, 2, 3))` (Network Slimming).

`bn` and `bn_l1` fall back to L1 when the conv has no BatchNorm (for example the
bare convolutions in `Detect`).

A/B on coco8 with uniform layer ratios (4 train and 4 val images, 1 epoch
fine-tune, CPU):

| ratio | method | params    | untuned mAP50 | 1-epoch mAP50 |
|-------|--------|-----------|---------------|---------------|
| 0.05  | l1     | 2,444,808 | 0.2845        | 0.2954        |
| 0.05  | bn     | 2,444,808 | 0.0184        | 0.0332        |
| 0.05  | bn_l1  | 2,444,808 | 0.1658        | 0.1658        |
| 0.10  | l1     | 2,332,312 | 0.0039        | 0.0045        |
| 0.10  | bn     | 2,332,312 | 0.0079        | 0.0069        |
| 0.10  | bn_l1  | 2,332,312 | 0.0000        | 0.0000        |

L1 beats both alternatives at ratio 0.05, where the model is still functional.
At ratio 0.10 all three collapse under uniform allocation, so the difference
there is not meaningful. Parameter counts are identical per ratio because all
methods keep the same number of channels; only the selection differs.

Decision: keep `l1` as the default. `bn` and `bn_l1` stay available behind the
flag for further experiments, but neither is a demonstrated improvement on this
test.

## Layer ratio allocation

`layer_ratios` controls how the ratio is distributed across the network:

- `uniform`: apply the same ratio to every tracked output convolution.
- `depth`: exempt the first tracked convolution and the Detect head, then ramp
  the ratio linearly from 0 at the first tracked convolution to `ratio` at the
  deepest.

A/B on coco8 with L1 scoring (4 train and 4 val images, 1 epoch fine-tune, CPU):

| ratio | layer ratios | params    | untuned mAP50 | 1-epoch mAP50 |
|-------|--------------|-----------|---------------|---------------|
| 0.05  | uniform      | 2,444,808 | 0.2845        | 0.2954        |
| 0.05  | depth        | 2,506,030 | 0.8419        | 0.8471        |
| 0.10  | uniform      | 2,332,312 | 0.0039        | 0.0045        |
| 0.10  | depth        | 2,447,937 | 0.4529        | 0.5087        |

`depth` is a large win at both ratios. At 0.10 it lifts untuned mAP50 from
0.0039 to 0.4529 and the 1-epoch result from 0.0045 to 0.5087. `bn_l1` with
`depth` also lost to L1 (untuned 0.4800 at 0.05, 0.1826 at 0.10), so the scorer
decision is independent of the layer-ratio mode.

Tradeoff: `depth` prunes fewer parameters because it protects early layers. At
0.10 it removes about 124k parameters (4.8%, 2,572,280 to 2,447,937) versus
about 240k (9.3%) for `uniform` (to 2,332,312). The accuracy gain is much
larger than the extra parameters kept.

Decision: set `DEFAULT_LAYER_RATIOS = "depth"`. `uniform` stays available via
`--layer-ratios uniform`. coco8 is tiny and one epoch is a weak fine-tune, so
this is a directional result, not a final benchmark.

## Warning threshold

The original 0.05 threshold was a nominal ratio calibrated on uniform pruning.
`depth` changes the mapping between nominal ratio and capacity removed, so the
warning now uses effective parameter reduction instead. The threshold is 5%
effective reduction.

Depth sweep on coco8 with L1 scoring (untuned):

| ratio | params    | reduction | untuned mAP50 |
|-------|-----------|-----------|---------------|
| 0.10  | 2,447,937 | 4.8%      | 0.4529        |
| 0.15  | 2,391,142 | 7.0%      | 0.3315        |
| 0.20  | 2,335,597 | 9.2%      | 0.1233        |
| 0.25  | 2,280,443 | 11.3%     | 0.0519        |
| 0.30  | 2,228,836 | 13.4%     | 0.0325        |

The 5% threshold preserves the old uniform behavior (0.05 uniform = 4.96%, no
warning; 0.10 uniform = 9.3%, warning). It does not exempt the current default:
depth 0.15 = 7.0% and warns. Depth 0.10 = 4.8% does not warn. The warning is
intentional at 0.15 because the reduction is large enough to require fine-tuning.

Decision: set `DEFAULT_RATIO = 0.15` and regenerate the artifact at 0.15 under
the existing `yolo26n_pruned.pt` filename. 0.10 remains available with
`--ratio 0.10`.

## C3k2 compression headroom

The current pipeline prunes only outer boundary convolutions. C3k2 internals are
untouched, and they are the largest remaining pool: 16.65% of total parameters,
428,176 parameters across 13 Bottleneck hidden pairs. The PSABlock attention
inside layer 22 adds 117,632 parameters (4.57%) but is excluded from the first
implementation. The C3k2 outer `cv1`/`cv2` pair is 22.2% of total parameters and
is partially touched by boundary pruning, but the hidden path is not.

Stage A is pruning the Bottleneck hidden channels: `cv1` output and the matching
`cv2` input. This path has no residual coupling, does not change the outer C3k2
channel counts, and does not require extending the full dependency graph. It is
the next structural step.

Stage B is pruning the C3k2 residual, split, and concat channels. It requires
submodule-level graph edges and coupling groups: Bottleneck residual masks,
C3k2 `cv1` split alignment, final `cv2` concat alignment, nested C3k masks, and
grouped-convolution validity. Stage B is deferred.

## C3k2 Stage A implementation

Branch `c3k2` makes `scope="c3k2-internal"` the default and now uses ratio
`0.15`. The boundary pipeline remains available with
`--scope boundary --ratio 0.15`.

Discovery walks every C3k2 recursively, including nested C3k Bottlenecks. On
`yolo26n.pt` it finds 13 hidden pairs. For each target, the same mask is applied
to `cv1.conv` output and `cv2.conv` input, and `cv1.bn` is pruned. The residual
path, C3k2 outer convolutions, split/concat channels, and PSABlock attention are
untouched.

The minimum-zero guard uses `num_to_remove = floor(hidden_channels * ratio)` and
skips the target when the result is zero. At `0.15`:

```text
Targets: 13 total, 13 active, 0 skipped
Params: 2,572,280 -> 2,514,276 (2.25% reduction)
```

The earlier `0.05` gate had 9 active and 4 skipped targets, removing 17,310
parameters (0.67%). At `0.15`, every target removes at least one filter. Dry-run
must be reviewed before applying masks because integer rounding changes the
effective ratio on small blocks.

Next validation is a short val2017 smoke fine-tune of the Stage A `0.15`
artifact. It must run before any full COCO run.

## Next decision: establish the 0.15 held-out baseline first

Run the full Modal fine-tune on the 0.15 artifact before adding more pruning
variables. The run uses 30 epochs across 10-epoch sessions, `close_mosaic=7`,
`patience=15`, explicit `AdamW` with `lr0=1e-4` and `warmup_epochs=1`, and
held-out val2017. This establishes a clean
baseline for the current pipeline. C3k2 Stage A should be evaluated against that
baseline, not mixed into the first full run.
