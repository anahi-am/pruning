import copy
from dataclasses import dataclass

import torch
from torch import nn
from ultralytics import YOLO

from src.apply_masks import _prune_conv_input, _prune_conv_output
from src.scoring import DEFAULT_SCORING, compute_scores

C3K2_LAYER_TYPE = "C3k2"
BOTTLENECK_LAYER_TYPE = "Bottleneck"
DEFAULT_C3K2_RATIO = 0.15


@dataclass(frozen=True)
class C3k2InternalTarget:
    layer_idx: int
    block_path: str
    cv1_name: str
    cv2_name: str
    hidden_channels: int


def _detection_model(model: YOLO | nn.Module) -> nn.Module:
    return model.model if isinstance(model, YOLO) else model


def _is_supported_conv_pair(cv1: nn.Conv2d, cv2: nn.Conv2d) -> bool:
    return cv1.out_channels == cv2.in_channels and cv1.groups == 1 and cv2.groups == 1


def find_c3k2_internal_targets(
    model: YOLO | nn.Module,
) -> list[C3k2InternalTarget]:
    detection_model = _detection_model(model)
    targets = []

    for layer_idx, layer in enumerate(detection_model.model):
        if type(layer).__name__ != C3K2_LAYER_TYPE:
            continue

        for block_path, block in layer.named_modules():
            if type(block).__name__ != BOTTLENECK_LAYER_TYPE:
                continue

            cv1 = getattr(block, "cv1", None)
            cv2 = getattr(block, "cv2", None)
            cv1_conv = getattr(cv1, "conv", None)
            cv2_conv = getattr(cv2, "conv", None)
            if not isinstance(cv1_conv, nn.Conv2d) or not isinstance(
                cv2_conv, nn.Conv2d
            ):
                continue
            if not _is_supported_conv_pair(cv1_conv, cv2_conv):
                continue

            full_block_path = (
                f"model.{layer_idx}.{block_path}"
                if block_path
                else f"model.{layer_idx}"
            )
            targets.append(
                C3k2InternalTarget(
                    layer_idx=layer_idx,
                    block_path=full_block_path,
                    cv1_name=f"{full_block_path}.cv1.conv",
                    cv2_name=f"{full_block_path}.cv2.conv",
                    hidden_channels=cv1_conv.out_channels,
                )
            )

    return targets


def generate_c3k2_internal_masks(
    model: YOLO,
    targets: list[C3k2InternalTarget],
    ratio: float = DEFAULT_C3K2_RATIO,
    scoring: str = DEFAULT_SCORING,
) -> dict[str, torch.BoolTensor]:
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1")

    scores = compute_scores(model, scoring)
    masks: dict[str, torch.BoolTensor] = {}

    for target in targets:
        score = scores.get(target.cv1_name)
        if score is None:
            raise ValueError(f"Missing score for {target.cv1_name}")
        if score.shape[0] != target.hidden_channels:
            raise ValueError(
                f"Score length {score.shape[0]} does not match hidden channels "
                f"{target.hidden_channels} for {target.cv1_name}"
            )

        num_to_remove = int(target.hidden_channels * ratio)
        if num_to_remove == 0:
            continue

        num_to_keep = target.hidden_channels - num_to_remove
        _, top_indices = torch.topk(score, num_to_keep, largest=True)
        mask = torch.zeros(target.hidden_channels, dtype=torch.bool)
        mask[top_indices] = True
        masks[target.cv1_name] = mask

    if not masks:
        raise ValueError(f"No C3k2 internal targets selected at ratio {ratio}")

    return masks


def apply_c3k2_internal_masks(
    model: YOLO | nn.Module,
    targets: list[C3k2InternalTarget],
    masks: dict[str, torch.BoolTensor],
) -> nn.Module:
    detection_model = _detection_model(model)

    for target in targets:
        mask = masks.get(target.cv1_name)
        if mask is None:
            continue

        cv1 = detection_model.get_submodule(target.cv1_name)
        cv2 = detection_model.get_submodule(target.cv2_name)
        if not isinstance(cv1, nn.Conv2d) or not isinstance(cv2, nn.Conv2d):
            raise TypeError(
                f"Expected Conv2d pair at {target.cv1_name} and {target.cv2_name}"
            )

        _prune_conv_output(detection_model, target.cv1_name, cv1, mask)
        _prune_conv_input(cv2, mask)

    return detection_model


def report_c3k2_internal_dry_run(
    model: YOLO | nn.Module,
    targets: list[C3k2InternalTarget],
    masks: dict[str, torch.BoolTensor],
    ratio: float,
    image_size: int,
) -> None:
    detection_model = _detection_model(model)
    print(f"Dry run: scope=c3k2-internal ratio={ratio}")
    print(
        f"{'layer':>5} {'block':<28} {'hidden':>6} {'remove':>7} "
        f"{'actual':>7} {'status':<8}"
    )

    active = 0
    skipped = 0
    for target in targets:
        requested = int(target.hidden_channels * ratio)
        mask = masks.get(target.cv1_name)
        if mask is None:
            skipped += 1
            print(
                f"{target.layer_idx:>5} {target.block_path:<28} "
                f"{target.hidden_channels:>6} {requested:>7} {'0.0%':>7} "
                f"{'skipped':<8}"
            )
            continue

        active += 1
        removed = target.hidden_channels - int(mask.sum())
        actual = 100.0 * removed / target.hidden_channels
        print(
            f"{target.layer_idx:>5} {target.block_path:<28} "
            f"{target.hidden_channels:>6} {requested:>7} {actual:>6.1f}% "
            f"{'active':<8}"
        )

    before = sum(p.numel() for p in detection_model.parameters())
    trial = copy.deepcopy(detection_model)
    try:
        apply_c3k2_internal_masks(trial, targets, masks)
        trial.eval()
        with torch.no_grad():
            trial(torch.zeros(1, 3, image_size, image_size))
    except Exception as exc:
        print(f"Dry run failed: {exc}")
        raise SystemExit(1) from exc

    after = sum(p.numel() for p in trial.parameters())
    reduction = 100.0 * (before - after) / before
    print(f"Targets: {len(targets)} total, {active} active, {skipped} skipped")
    print(f"Params: {before:,} -> {after:,} ({reduction:.2f}% reduction)")
    print("Dry run passed: C3k2 internal masks are structurally consistent")
