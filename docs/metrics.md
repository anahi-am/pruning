# Metrics — Pruning and Fine-Tuning

This file collects the evaluation numbers for the pruning pipeline and the full
fine-tuning run. Two evaluation sets appear here and they are not directly
comparable:

- **coco8** (8 images, 4 used for validation) is a fast sanity check. It is used
  for pruning sweeps because a run takes seconds. These numbers are not
  generalization results.
- **COCO val2017** (5,000 images, 36,335 instances) is the held-out benchmark
  used for the final fine-tuned model.

Unless a row says otherwise, pruning metrics are untuned and measured on coco8.

## Final model on full COCO val2017

Protocol: 30 epochs on `train2017` (118k images), held-out `val2017`,
`close_mosaic=7`, `patience=15`, explicit `AdamW` at `lr0=1e-4`,
`warmup_epochs=1`, batch 16, imgsz 640, one Modal L4.

| model                              | params (unfused) | P      | R      | mAP50  | mAP50-95 |
|------------------------------------|------------------|--------|--------|--------|----------|
| `yolo26n.pt` (unpruned)            | 2,572,280        | 0.6580 | 0.5161 | 0.5627 | 0.4024   |
| `yolo26n_c3k2_pruned_015.pt`       | 2,514,276        | 0.5576 | 0.3876 | 0.4133 | 0.2596   |
| `yolo26n_pruned_finetuned.pt`      | 2,514,276        | 0.6543 | 0.5165 | 0.5565 | 0.3944   |
| change vs untuned                  | 0                | +0.0967| +0.1289| +0.1432 (+34.6%) | +0.1348 (+51.9%) |

The unpruned row is the reference evaluated on the same held-out `val2017` split
with the same loader, so it is directly comparable. Fine-tuning improves every
aggregate metric over the untuned model. Relative to the unpruned baseline, the
fine-tuned model recovers 98.9% of mAP50 (0.5565 vs 0.5627) and 98.0% of
mAP50-95 (0.3944 vs 0.4024), leaving a small ~1 to 2% relative gap rather than
zero loss. mAP50-95 improves the most over the untuned model in relative terms
(+51.9%), which means the boxes are also better localized, not just easier to
detect at IoU 0.5.

Fused size for the fine-tuned model is 2,350,986 parameters and 5.4 GFLOPs.

## Epoch progression

Best checkpoint is epoch 23. Evaluated on held-out `val2017` every epoch.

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

Most of the gain arrives by epoch 10-16, then the curve plateaus. Mosaic is
disabled for the final 7 epochs (`close_mosaic=7`), which is the small step back
at epoch 24; this is expected and does not undo the best checkpoint. `best.pt`
is from epoch 23.

Full per-epoch rows, curves, and confusion matrices are in
`reports/finetune/pruned_finetune/` and in the Modal volume at
`/work/working/runs/train/pruned_finetune/`.

## Parameter and compute reduction

There are two parameter counts, and they differ:

- **Unfused** is what the pruning code measures; the reduction percentages
  elsewhere in this file use it.
- **Fused** folds batch-norm into the neighboring convolutions. It is the size
  the exported checkpoint and the runtime actually use, and GFLOPs are measured
  on the fused model at 640x640.

| artifact | scope | ratio | unfused params | fused params | removed (unfused) | reduction (unfused) | GFLOPs |
|---|---|---|---|---|---|---|---|
| `yolo26n.pt` (original) | none | 0 | 2,572,280 | 2,408,932 | — | 0% | 5.5 |
| `yolo26n_pruned.pt` | boundary | 0.15 | 2,391,142 | 2,242,841 | 181,138 | 7.04% | 5.2 |
| C3k2 Stage A | c3k2 | 0.05 | 2,554,970 | 2,391,637 | 17,310 | 0.67% | 5.5 |
| `yolo26n_c3k2_pruned_015.pt` | c3k2 | 0.15 | 2,514,276 | 2,350,986 | 58,004 | 2.25% | 5.4 |

Measured against the fused original, the compute saving is smaller than the
parameter saving:

| artifact | fused params removed | fused reduction | GFLOPs |
|---|---|---|---|
| boundary 0.15 | 166,091 | 6.90% | 5.48 to 5.19 (-5.3%) |
| C3k2 0.05 | 17,295 | 0.72% | 5.48 to 5.46 (-0.4%) |
| C3k2 0.15 | 57,946 | 2.41% | 5.48 to 5.40 (-1.5%) |

What this means:

- Boundary 0.15 is the only configuration that removes a meaningful amount of
  compute (about 5%), and it pays for that with the coco8 accuracy collapse
  (0.3315 untuned).
- C3k2 0.15 is a small compression: about 2.4% of fused parameters and 1.5% of
  GFLOPs. Its value is accuracy retained per parameter removed, not raw size.
- C3k2 0.05 barely changes the fused model (0.7% parameters, 0.4% GFLOPs), so it
  is effectively a control.

## Comparison with boundary (external) pruning

Boundary pruning (`scope="boundary"`) prunes outer convolutions. C3k2 internal
pruning (`scope="c3k2-internal"`, the current default) prunes the hidden channel
pair inside Bottleneck blocks. The trade-off is compression versus retained
accuracy.

| artifact                    | scope    | ratio | params (unfused) | reduction | untuned coco8 mAP50 | untuned coco8 mAP50-95 |
|-----------------------------|----------|-------|------------------|-----------|---------------------|------------------------|
| `yolo26n.pt` (original)     | none     | 0     | 2,572,280        | 0%        | 0.9427              | 0.6693                 |
| `yolo26n_pruned.pt`         | boundary | 0.15  | 2,391,142        | 7.04%     | 0.3315              | —                      |
| C3k2 Stage A                | c3k2     | 0.05  | 2,554,970        | 0.67%     | 0.9261              | —                      |
| `yolo26n_c3k2_pruned_015.pt`| c3k2     | 0.15  | 2,514,276        | 2.25%     | 0.7881              | 0.5494                 |

Read this as a compression/accuracy frontier:

- Boundary 0.15 removes the most parameters (7.04%) but leaves the model badly
  damaged on coco8 (mAP50 0.3315).
- C3k2 0.15 removes only 2.25% but keeps coco8 mAP50 at 0.7881, about 2.4x the
  boundary result, while keeping 123,134 more parameters.
- C3k2 0.05 removes almost nothing (0.67%) and stays close to the original on
  coco8 (0.9261), so it is a very safe but weak compression point.

The fairest single comparison is at the aggressive end: C3k2 0.15 keeps more
accuracy than boundary 0.10 (0.7881 vs 0.4529), even though boundary 0.10
removes 66,339 more parameters (4.8% vs 2.25%). Internal pruning is therefore a
higher-accuracy, lower-compression strategy; boundary pruning is the opposite.

Important limitation: the final held-out full COCO run exists only for C3k2
0.15. Boundary pruning was never evaluated on full COCO `val2017` with held-out
data, so there is no direct full-COCO boundary versus internal comparison. The
boundary numbers above are coco8 sanity checks.

## Does this prove C3k2 0.15 is the best configuration?

No. The evidence supports C3k2 0.15 as a safe, fully validated operating point,
not as a proven optimum:

- It is the only configuration evaluated end to end on held-out full COCO
  `val2017`, and it is healthy after fine-tuning (0.5565 mAP50, 0.3944 mAP50-95).
- On coco8 it retains far more accuracy than boundary pruning at a comparable or
  smaller parameter reduction (0.7881 versus 0.3315 untuned at 0.15; 0.7881
  versus 0.4529 against boundary 0.10), which is why internal pruning replaced
  boundary pruning.
- But internal ratios 0.05 and 0.10 were not run on full COCO, and boundary was
  not run on held-out full COCO at all. So internal 0.05, 0.10, and 0.15 cannot
  be ranked by held-out accuracy, and boundary versus internal cannot be
  compared on the same held-out benchmark.

Proving the best betting point requires a full-COCO internal sweep (0.05, 0.10,
0.15, 0.20) plus at least one boundary arm on the same held-out protocol, ranked
by accuracy per fused parameter or per GFLOP. Until then, 0.15 is a defensible
choice backed by coco8 screening and one strong held-out result, not a
demonstrated optimum.

## Pruning sweep on coco8

These runs exist to confirm the pruned model is functional, not to rank final
accuracy.

### Ratio (uniform, L1, untuned)

| ratio | mAP50 before SPPF fix | mAP50 after SPPF fix |
|-------|-----------------------|----------------------|
| 0.01  | 0.58                  | 0.86                 |
| 0.05  | 0.037                 | 0.28                 |
| 0.10  | 0.0004                | 0.0039               |
| 0.30  | 0.0                   | 0.0                 |

Uniform pruning collapses quickly above ratio 0.05. This is why `depth` layer
allocation and internal pruning became the focus.

### Scoring (uniform, 1-epoch fine-tune, 4 train and 4 val images)

| ratio | method | params    | untuned mAP50 | 1-epoch mAP50 |
|-------|--------|-----------|---------------|---------------|
| 0.05  | l1     | 2,444,808 | 0.2845        | 0.2954        |
| 0.05  | bn     | 2,444,808 | 0.0184        | 0.0332        |
| 0.05  | bn_l1  | 2,444,808 | 0.1658        | 0.1658        |
| 0.10  | l1     | 2,332,312 | 0.0039        | 0.0045        |
| 0.10  | bn     | 2,332,312 | 0.0079        | 0.0069        |
| 0.10  | bn_l1  | 2,332,312 | 0.0000        | 0.0000        |

L1 wins wherever the model is still functional. At 0.10 all methods collapse, so
that row does not discriminate.

### Layer allocation (L1, 1-epoch fine-tune)

| ratio | layer ratios | params    | untuned mAP50 | 1-epoch mAP50 |
|-------|--------------|-----------|---------------|---------------|
| 0.05  | uniform      | 2,444,808 | 0.2845        | 0.2954        |
| 0.05  | depth        | 2,506,030 | 0.8419        | 0.8471        |
| 0.10  | uniform      | 2,332,312 | 0.0039        | 0.0045        |
| 0.10  | depth        | 2,447,937 | 0.4529        | 0.5087        |

Protecting early layers (`depth`) is a large win at the same nominal ratio.
Depth also removes fewer parameters, which is the cost of that protection.

### Depth ratio sweep (untuned)

| ratio | params    | reduction | untuned coco8 mAP50 |
|-------|-----------|-----------|---------------------|
| 0.10  | 2,447,937 | 4.8%      | 0.4529              |
| 0.15  | 2,391,142 | 7.0%      | 0.3315              |
| 0.20  | 2,335,597 | 9.2%      | 0.1233              |
| 0.25  | 2,280,443 | 11.3%     | 0.0519              |
| 0.30  | 2,228,836 | 13.4%     | 0.0325              |

The 5% effective-reduction warning threshold separates safe (0.10) from
fine-tune-required (0.15 and above).

## Boundary 0.15 smoke fine-tune

Historical reference only. Config: 5 epochs, `val2017` used as both train and
val, Tesla T4, Ultralytics 8.4.223. Not held-out, no seed, so these are not
generalization numbers.

| artifact   | fused params | GFLOPs | P     | R     | mAP50  | mAP50-95 |
|------------|--------------|--------|-------|-------|--------|----------|
| depth 0.10 | 2,294,859    | 5.3    | 0.667 | 0.524 | 0.568  | 0.398    |
| depth 0.15 | 2,242,841    | 5.2    | 0.672 | 0.507 | 0.5567 | 0.3850   |

The 5-epoch boundary 0.15 mAP50 (0.5567) is numerically close to the final C3k2
0.15 held-out mAP50 (0.5565), but the protocols are different (train=val versus
held-out, 5 versus 30 epochs, different Ultralytics version), so they should not
be compared.

## Experiment coverage

Every experiment with recorded numbers appears above. This table also lists the
gaps, so the claims are not read as broader than the evidence.

| experiment | run | evaluation set |
|---|---|---|
| Uniform ratio sweep (0.01, 0.05, 0.10, 0.30), L1, before/after SPPF fix | yes | coco8, untuned |
| Scoring comparison (l1, bn, bn_l1) at 0.05 and 0.10 | yes | coco8, 1-epoch |
| Layer allocation (uniform vs depth) at 0.05 and 0.10 | yes | coco8, 1-epoch |
| Depth ratio sweep (0.10, 0.15, 0.20, 0.25, 0.30) | yes | coco8, untuned |
| Boundary 0.15 smoke fine-tune, 5 epochs, train=val | yes (historical) | val2017, train=val |
| Uniform-artifact 5-epoch smoke before the trainer bypass (invalid, mAP50 0.00192) | yes (historical) | val2017, train=val |
| C3k2 internal 0.05 | yes | coco8 only |
| C3k2 internal 0.15 | yes | coco8 + held-out full COCO (30 epochs) |
| C3k2 internal 0.10 | no | — |
| C3k2 internal ratio sweep on full COCO | no (only 0.15) | — |
| Boundary on held-out full COCO | no | — |
| Original unpruned `yolo26n.pt` on full COCO `val2017` | yes | val2017, held-out |
| From-scratch control (same architecture, 30 epochs) | no | — |
| Larger internal cut with a long fine-tune | no | — |
| Distillation recovery | no | — |

## What these numbers do and do not show

- The final C3k2 0.15 model is healthy after fine-tuning: 0.5565 mAP50 and
  0.3944 mAP50-95 on held-out `val2017`, up from 0.4133 and 0.2596 untuned.
- The original unpruned `yolo26n.pt` scores 0.5627 mAP50 and 0.4024 mAP50-95 on
  the same held-out `val2017` split. The fine-tuned model recovers 98.9% and
  98.0% of those values, so a small ~1 to 2% relative gap remains.
- The safe removal was small (2.25%). A larger 7% cut (boundary 0.15) hurt
  accuracy before fine-tuning (coco8 mAP50 0.3315). Larger internal cuts were not
  tested with a long fine-tune, and there is no from-scratch control, so this does
  not show that larger cuts cannot recover.
- coco8 numbers are not comparable to COCO `val2017` numbers. coco8 has 4
  validation images and 17 instances, so it overstates accuracy for every model.
- COCO `test2017` has no public labels and cannot be scored locally. Official
  test scores require the COCO evaluation server, so `val2017` is the standard
  held-out split here.

## Open questions

- Does distillation recover more than normal fine-tuning at C3k2 0.15?
- How high can the internal ratio go before the minimum-zero guard skips too
  many targets, and where does the accuracy cliff sit on full COCO?
- Which is better per parameter: boundary or internal pruning? Needs a held-out
  full-COCO boundary run to answer fairly.
- Should the boundary path be retired or kept as a fallback?
