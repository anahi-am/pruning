# Project Direction — C3k2 Internal Pruning

## Starting point: boundary pruning at 0.15

The first path pruned boundary convolutions at ratio 0.15, producing
`yolo26n_pruned.pt` with 2,391,142 parameters, a 7.04% reduction. Untuned coco8 mAP50 was 0.3315, well below the 0.9427 baseline, so it required fine-tuning.
The reduction was not meaningful enough to justify the accuracy cost as the main direction, so the project moved to C3k2 internal Bottleneck pruning.

## Current direction: C3k2 Stage A at 0.05

`scope="c3k2-internal"` prunes the hidden channel pair inside Bottleneck blocks
nested under C3k2. The same mask is applied to `cv1.conv` output and `cv2.conv`
input, and `cv1.bn` is pruned. Residual paths, outer C3k2 convolutions,
split/concat channels, and PSABlock attention stay intact.

Stage A uses ratio 0.05 and a floor-based minimum-zero guard. On `yolo26n.pt`
it finds 13 targets; 9 are active and 4 are skipped because their hidden width
is too small. The artifact has 2,554,970 parameters, down 17,310 (0.67%) from
2,572,280. The small reduction is intentional: Stage A tests correctness and
recoverability, not final compression.

The artifact is `yolo26n_c3k2_pruned_005.pt` in `Anahia/yolo26n_pruned`.
Untuned coco8 validation gives mAP50 0.9261 and mAP50-95 0.6294, versus 0.9427
and 0.6693 for the original model. Coco8 has only 4 validation images and 17
instances, so these numbers are a sanity check, not a generalization result.
Precision rose and recall fell; localization at mAP75 degraded.

## Next step

Run the 5-epoch val2017 smoke fine-tune on the C3k2 0.05 artifact with
`src/fine_tuning_smoke.py`. This is the recoverability gate before any full COCO
run.

- If recovery is healthy, sweep the ratio upward and compare accuracy per
  parameter against the boundary path.
- If recovery fails, stop the ratio sweep and diagnose which targets are
  sensitive.
- Do not run a full COCO C3k2 run until the smoke result passes.

The 0.15 boundary run remains a reference baseline, not the primary path.

## Long-term goal

The long-term goal is still an Ångström-class model: one size below yolo26n with
accuracy recovered close to baseline. The project does not claim that
designation until a pruned model both reduces size meaningfully and recovers
accuracy on held-out COCO val.

## Open questions

- Does C3k2 0.05 recover after the smoke fine-tune?
- How high can the internal ratio go before the minimum-zero guard skips too
  many targets?
- Does internal pruning give better accuracy per parameter than boundary
  pruning?
- Should the boundary path be retired or kept as a fallback?
