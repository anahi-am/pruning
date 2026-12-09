# Project Direction — C3k2 Internal Pruning

## Starting point: boundary pruning at 0.15

The first path pruned boundary convolutions at ratio 0.15, producing
`yolo26n_pruned.pt` with 2,391,142 parameters, a 7.04% reduction. Untuned coco8 mAP50 was 0.3315, well below the 0.9427 baseline, so it required fine-tuning.
The reduction was not meaningful enough to justify the accuracy cost as the main direction, so the project moved to C3k2 internal Bottleneck pruning.

## Current direction: C3k2 Stage A at 0.15

`scope="c3k2-internal"` prunes the hidden channel pair inside Bottleneck blocks
nested under C3k2. The same mask is applied to `cv1.conv` output and `cv2.conv`
input, and `cv1.bn` is pruned. Residual paths, outer C3k2 convolutions,
split/concat channels, and PSABlock attention stay intact.

Stage A uses ratio 0.15 and a floor-based minimum-zero guard. On `yolo26n.pt`
it finds 13 targets and all 13 are active. The artifact has 2,514,276
parameters, down 58,004 (2.25%) from 2,572,280.

The artifact is `yolo26n_c3k2_pruned_015.pt` in `Anahia/yolo26n_pruned`.
Untuned coco8 validation gives mAP50 0.7881 and mAP50-95 0.5494, versus 0.9427
and 0.6693 for the original model. Coco8 has only 4 validation images and 17
instances, so these numbers are a sanity check, not a generalization result.

The earlier 0.05 gate had 9 active and 4 skipped targets, 2,554,970 parameters
(0.67% reduction), and untuned coco8 mAP50 0.9261. It was too small a change to
justify a full training run.

## Status

The 0.15 recoverability gate passed: the 5-epoch val2017 smoke (train=val) scored
mAP50 0.5567 and mAP50-95 0.3850, and the full 30-epoch Modal run on held-out
val2017 then reached mAP50 0.5565 and mAP50-95 0.3944, up from 0.4133 and 0.2596
untuned. See docs/metrics.md for the full protocol and epoch curve.

## Next step

- Compare normal fine-tuning with distillation on the 0.15 artifact.
- If distillation does not help, run a full COCO internal ratio sweep (0.05,
  0.10, 0.15, 0.20) to rank operating points on held-out data.
- Do not claim an Ångström-class model until a pruned model both reduces size
  meaningfully and recovers accuracy on held-out COCO val.

The 0.15 boundary run remains a reference baseline, not the primary path.

## Long-term goal

The long-term goal is still an Ångström-class model: one size below yolo26n with
accuracy recovered close to baseline. The project does not claim that
designation until a pruned model both reduces size meaningfully and recovers
accuracy on held-out COCO val.

## Open questions

- Does C3k2 0.15 recover after the smoke fine-tune?
- Does distillation recover more than normal fine tuning at 0.15?
- How high can the internal ratio go before the minimum-zero guard skips too
  many targets?
- Does internal pruning give better accuracy per parameter than boundary
  pruning?
- Should the boundary path be retired or kept as a fallback?
