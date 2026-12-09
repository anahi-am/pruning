# Fine-Tuning Smoke Test — Report and Plan

## Summary

This report includes the earlier uniform-artifact failure. The 0.15 smoke
result is in “0.15 smoke result” below. The project has since moved to C3k2
internal pruning; the next smoke target is the C3k2 0.15 artifact.

The original smoke test ran end-to-end (5 epochs, val2017 used as both train and val) and the training loop is healthy: losses decreased and mAP50 rose monotonically every epoch.

However, the run did **not** train the pruned model. `YOLO.train()` rebuilds the network from `model.yaml`, which still describes the original architecture, so it reconstructed the unpruned 2,572,280-parameter network and transferred only 572/708 tensors. The fine-tuned artifact was therefore the original architecture with 136 randomly initialized layers, which is why mAP stayed near zero.

The HuggingFace artifact used for the original smoke test was correct: it is byte-identical to the local file (sha256 `70dc0ac4…`), loads at 2,180,062 fused parameters, and scores mAP50 0.0039 on coco8. The upload was not the problem.

## Current artifact

Both fine-tuning scripts now pull the C3k2 Stage A artifact, `yolo26n_c3k2_pruned_015.pt`, from `Anahia/yolo26n_pruned`. It has 2,514,276 unfused parameters, a 2.25% reduction, and SHA256 `2b8916e7…625e`. Untuned coco8 mAP50 is 0.7881 and mAP50-95 is 0.5494. Coco8 has only 4 validation images and 17 instances, so this is a sanity check, not a generalization result.

`src/fine_tuning_smoke.py` writes `/content/yolo26n_c3k2_pruned_015_smoke_finetuned.pt` and runs 10 epochs. `src/fine_tuning.py` runs the 30-epoch Modal plan as a single detached job. The full run started as a Kaggle script, but Kaggle required the browser to stay open for the whole training session, so it moved to Modal for more reliable training. The earlier boundary 0.15 smoke result below remains a reference baseline.

## 0.15 smoke result

Config: 5 epochs, val2017 as both train and val, Tesla T4, Ultralytics 8.4.223.
The loaded checkpoint reported 2,242,841 fused parameters, so the 0.15 artifact
was the one trained. The final saved model still reported 2,242,841 fused
parameters, confirming the `DetectionTrainer` bypass kept the pruned
architecture.

| Artifact   | fused params | GFLOPs | P     | R     | mAP50  | mAP50-95 |
|------------|--------------|--------|-------|-------|--------|----------|
| depth 0.10 | 2,294,859    | 5.3    | 0.667 | 0.524 | 0.568  | 0.398    |
| depth 0.15 | 2,242,841    | 5.2    | 0.672 | 0.507 | 0.5567 | 0.3850   |

The difference is noise-level: mAP50 is 0.0113 lower and mAP50-95 is 0.0130
lower, from a single 5-epoch train=val run with no seed. The 0.15 artifact is
healthy and trains end-to-end. These are not generalization numbers; the full
run uses held-out val2017.

## Colab sync

There is no tracked `.ipynb`; `src/fine_tuning_smoke.py` is the source of truth. Before rerunning, replace the Colab notebook cells with the current file. The current file uses `DetectionTrainer` and assigns `trainer.model = model.model`; it does not call `model.train(...)`. Its output path is `/content/yolo26n_c3k2_pruned_015_smoke_finetuned.pt`.

The rebuild is bypassed in the current scripts, so extra epochs now train the pruned model.

## Historical smoke test results (uniform artifact, before bypass)

Config: 5 epochs, 5,000 val2017 images as train and val, batch 16, imgsz 640, Tesla T4, ~10.5 minutes. Ultralytics selected `AdamW(lr=0.000119)` via `optimizer=auto` (the configured `lr0=0.001` was ignored).

| Epoch | box_loss | cls_loss | l1_loss | mAP50 |
|-------|----------|----------|---------|-------|
| 1     | 3.469    | 6.726    | 0.0461  | 0.00012 |
| 2     | 3.063    | 5.620    | 0.0358  | 0.00036 |
| 3     | 2.882    | 5.431    | 0.0311  | 0.00073 |
| 4     | 2.757    | 5.330    | 0.0289  | 0.00142 |
| 5     | 2.692    | 5.277    | 0.0274  | 0.00192 |

Final `best.pt`: mAP50 0.00191, mAP50-95 0.00063.

The trend is monotonically upward, but the gain decelerates (3.0x, 2.0x, 1.9x, 1.35x per epoch) and the absolute level is near zero even though train and val are the same images. The loop learns; the model is wrong.

## Root cause

`model.yaml` stores the original channel widths (64/128/256/512/1024), while the pruned convs are 14/28/57/115/230. The checkpoint carries the pruned module, so `.val()` works, but training does not use it.

`YOLO.train()` at `ultralytics/engine/model.py:895` does:

```python
self.trainer.model = self.trainer.get_model(weights=self.model, cfg=self.model.yaml)
```

`DetectionTrainer.get_model` builds `DetectionModel(cfg)` from the original yaml and then `load()`s the pruned weights, intersecting only matching shapes (`ultralytics/nn/tasks.py:379`).

Evidence:

- pruned module: 2,332,312 parameters (uniform artifact used in the original run)
- rebuilt from `model.yaml`: 2,572,280 parameters
- `Transferred 572/708 items from pretrained weights`

## Verified bypass

Assigning the loaded module to the trainer before training keeps the pruned architecture. `DetectionTrainer.setup_model` returns early when `self.model` is an `nn.Module` (`ultralytics/engine/trainer.py:897`):

```python
trainer = DetectionTrainer(overrides={...})
trainer.model = model.model
trainer.train()
```

Verified at setup with the uniform artifact: the trainer keeps a `DetectionModel` with 2,332,312 parameters.

## Progress

- Step 1 (trainer bypass) implemented in `src/fine_tuning.py` and `src/fine_tuning_smoke.py`.
- Step 2 (parameter-count guard) implemented: both scripts assert the trainer kept the loaded pruned model.
- Step 3 (1-epoch coco8 check) passed on CPU with the earlier uniform artifact: the trainer kept 2,332,312 parameters, training completed, and `best.pt` validated as 2,180,062 fused parameters.
- Step 4 (5-epoch val2017 smoke) passed on the 0.15 artifact: final mAP50 0.5567, mAP50-95 0.3850, fused 2,242,841; the bypass kept the pruned architecture.
- Step 5 (optimizer): `optimizer="auto"` was replaced with explicit `AdamW`, `lr0=1e-4`, `warmup_epochs=1`, and `patience=15`. On full COCO the `auto` heuristic flips from AdamW (~1.2e-4) to MuSGD at lr=0.01 once iterations exceed 10,000, so it is unsafe for this run.
- Step 6 (C3k2 smoke) and step 7 (full C3k2 decision and final numbers) remain.
- Note: pretrained Ultralytics checkpoints load with `requires_grad=False` (`yolo26n.pt` is 0/366); the scripts now call `requires_grad_(True)` before training to avoid the trainer re-enabling every layer with a warning.

## Plan

1. Done: `DetectionTrainer` bypass in `src/fine_tuning.py` and `src/fine_tuning_smoke.py`.
2. Done: parameter-count guard so a future yaml rebuild fails fast.
3. Done: 5-epoch val2017 smoke on the 0.15 boundary artifact.
4. Done: use explicit `AdamW` with `lr0=1e-4` instead of `optimizer="auto"`. The `auto` heuristic only returns the conservative AdamW rate for runs under 10,000 iterations; full COCO is 54,990 iterations, so it selects MuSGD at lr=0.01 and ignores `lr0`, which made losses climb and mAP regress to the epoch-1 result.
5. Next: run the 5-epoch val2017 smoke on the C3k2 0.15 artifact with `src/fine_tuning_smoke.py`.
6. If recovery passes, compare normal fine tuning with distillation on the 0.15 artifact.
7. If recovery fails, diagnose sensitive targets before changing the pruning scope.
8. Record final numbers in `docs/pruning-decisions.md`.

## Decision

The 0.15 boundary run was the starting point, but its 7.04% reduction was not
meaningful enough to justify the accuracy cost as the primary path. The project
moved to C3k2 internal Bottleneck pruning. The next gate is the 5-epoch val2017
smoke on the C3k2 0.15 artifact. No full COCO C3k2 run until that smoke passes.

## Open questions

- Does C3k2 0.15 recover after the smoke fine-tune?
- Does distillation recover more than normal fine tuning at 0.15?
- How high can the internal ratio go before the minimum-zero guard skips too many targets?
- Does internal pruning give better accuracy per parameter than boundary pruning?
- Keep the trainer bypass as the supported fine-tuning path, or also make the pruning pipeline emit a pruned `model.yaml`? The latter is unreliable because C3k2 internal channels are pruned arbitrarily and cannot be reconstructed from the yaml alone.
- The pre-training sanity check (coco8, threshold 0.001) does not catch architecture/weight mismatch; keep the parameter-count assertion.
