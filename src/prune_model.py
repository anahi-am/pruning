import argparse
import copy
import warnings

import torch
from torch import nn
from ultralytics import YOLO

from src.apply_masks import apply_masks
from src.c3k2_internal import (
    DEFAULT_C3K2_RATIO,
    apply_c3k2_internal_masks,
    find_c3k2_internal_targets,
    generate_c3k2_internal_masks,
    report_c3k2_internal_dry_run,
)
from src.dependency_graph import DependencyGraph
from src.mask_generator import (
    DEFAULT_LAYER_RATIOS,
    LAYER_RATIO_MODES,
    generate_pruning_masks,
)
from src.scoring import DEFAULT_SCORING, SCORING_METHODS

DEFAULT_MODEL = "yolo26n.pt"
DEFAULT_SCOPE = "c3k2-internal"
SCOPES = ("boundary", "c3k2-internal")
DEFAULT_RATIO = DEFAULT_C3K2_RATIO
DEFAULT_OUTPUT = "yolo26n_c3k2_pruned_015.pt"
BOUNDARY_DEFAULT_RATIO = 0.15
BOUNDARY_DEFAULT_OUTPUT = "yolo26n_pruned.pt"
DEFAULT_IMAGE_SIZE = 640
EFFECTIVE_REDUCTION_WARNING_THRESHOLD = 0.05


def prune_yolo_model(
    model_path: str = DEFAULT_MODEL,
    ratio: float | None = None,
    output_path: str | None = None,
    dry_run: bool = False,
    scoring: str = DEFAULT_SCORING,
    layer_ratios: str = DEFAULT_LAYER_RATIOS,
    scope: str = DEFAULT_SCOPE,
) -> YOLO:
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; choose from {SCOPES}")
    if ratio is None:
        ratio = BOUNDARY_DEFAULT_RATIO if scope == "boundary" else DEFAULT_RATIO
    if output_path is None:
        output_path = BOUNDARY_DEFAULT_OUTPUT if scope == "boundary" else DEFAULT_OUTPUT

    model = YOLO(model_path)
    detection_model = model.model

    if not isinstance(detection_model, nn.Module):
        raise TypeError("Model backbone is not loaded or is invalid")

    if scope == "c3k2-internal":
        targets = find_c3k2_internal_targets(detection_model)
        masks = generate_c3k2_internal_masks(model, targets, ratio, scoring)

        if dry_run:
            report_c3k2_internal_dry_run(
                detection_model, targets, masks, ratio, DEFAULT_IMAGE_SIZE
            )
            return model

        before = sum(p.numel() for p in detection_model.parameters())
        apply_c3k2_internal_masks(detection_model, targets, masks)
    else:
        graph = DependencyGraph(detection_model)
        masks = generate_pruning_masks(model, ratio, graph, scoring, layer_ratios)

        if dry_run:
            _report_dry_run(detection_model, graph, masks, ratio)
            return model

        before = sum(p.numel() for p in detection_model.parameters())
        apply_masks(detection_model, masks, graph)

    after = sum(p.numel() for p in detection_model.parameters())
    _warn_if_large_reduction(before, after)
    _validate_forward(detection_model)

    model.save(output_path)
    print(f"Pruned model saved to {output_path}")

    return YOLO(output_path)


def _warn_if_large_reduction(before: int, after: int) -> None:
    reduction = (before - after) / before
    if reduction > EFFECTIVE_REDUCTION_WARNING_THRESHOLD:
        warnings.warn(
            f"Effective parameter reduction {reduction:.1%} exceeds "
            f"{EFFECTIVE_REDUCTION_WARNING_THRESHOLD:.0%}; untuned mAP may drop "
            "substantially and fine tuning is recommended",
            stacklevel=2,
        )


def _validate_forward(detection_model: nn.Module) -> None:
    detection_model.eval()
    with torch.no_grad():
        detection_model(torch.zeros(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))


def _report_dry_run(
    detection_model: nn.Module,
    graph: DependencyGraph,
    masks: dict[str, torch.BoolTensor],
    ratio: float,
) -> None:
    print(f"Dry run: ratio={ratio}")
    print(
        f"{'layer':>5} {'type':<12} {'output conv':<28} "
        f"{'orig':>6} {'kept':>6} {'removed':>8}"
    )

    for idx in range(len(graph.layers)):
        conv_name = graph.get_output_conv_name(idx)
        if conv_name is None or conv_name not in masks:
            continue
        mask = masks[conv_name]
        original = int(mask.numel())
        kept = int(mask.sum())
        removed = 100.0 * (original - kept) / original
        print(
            f"{idx:>5} {type(graph.layers[idx]).__name__:<12} {conv_name:<28} "
            f"{original:>6} {kept:>6} {removed:>7.1f}%"
        )

    before = sum(p.numel() for p in detection_model.parameters())
    trial = copy.deepcopy(detection_model)
    try:
        apply_masks(trial, masks, DependencyGraph(trial))
        _validate_forward(trial)
    except Exception as exc:
        print(f"Dry run failed: {exc}")
        raise SystemExit(1) from exc

    after = sum(p.numel() for p in trial.parameters())
    _warn_if_large_reduction(before, after)
    reduction = 100.0 * (before - after) / before
    print(f"Params: {before:,} -> {after:,} ({reduction:.2f}% reduction)")
    print("Dry run passed: masks are structurally consistent")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Structured pruning for Ultralytics YOLO models"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--scope", choices=SCOPES, default=DEFAULT_SCOPE)
    parser.add_argument("--ratio", type=float, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scoring", choices=SCORING_METHODS, default=DEFAULT_SCORING)
    parser.add_argument(
        "--layer-ratios", choices=LAYER_RATIO_MODES, default=DEFAULT_LAYER_RATIOS
    )
    args = parser.parse_args()

    prune_yolo_model(
        model_path=args.model,
        ratio=args.ratio,
        output_path=args.output,
        dry_run=args.dry_run,
        scoring=args.scoring,
        layer_ratios=args.layer_ratios,
        scope=args.scope,
    )


if __name__ == "__main__":
    main()
