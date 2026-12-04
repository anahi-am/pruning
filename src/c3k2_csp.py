import copy
from dataclasses import dataclass

import torch
from torch import nn
from ultralytics import YOLO

from src.apply_masks import _prune_conv_input, _prune_conv_output
from src.c3k2_internal import BOTTLENECK_LAYER_TYPE, C3K2_LAYER_TYPE
from src.scoring import DEFAULT_SCORING, compute_scores

C3K_LAYER_TYPE = "C3k"
DEFAULT_C3K2_CSP_RATIO = 0.10


@dataclass(frozen=True)
class C3k2CspTarget:
    layer_idx: int
    layer_path: str
    csp_channels: int
    block_paths: tuple[str, ...]
    block_kinds: tuple[str, ...]
    cv1_name: str
    cv2_name: str


def _detection_model(model: YOLO | nn.Module) -> nn.Module:
    return model.model if isinstance(model, YOLO) else model


def _conv(module: nn.Module, name: str) -> nn.Conv2d | None:
    conv = getattr(getattr(module, name, None), "conv", None)
    return conv if isinstance(conv, nn.Conv2d) else None


def _is_supported_bottleneck(block: nn.Module, channels: int) -> bool:
    cv1 = _conv(block, "cv1")
    cv2 = _conv(block, "cv2")
    return (
        cv1 is not None
        and cv2 is not None
        and cv1.in_channels == channels
        and cv1.out_channels == cv2.in_channels
        and cv2.out_channels == channels
        and cv1.groups == 1
        and cv2.groups == 1
    )


def _is_supported_c3k(block: nn.Module, channels: int) -> bool:
    cv1 = _conv(block, "cv1")
    cv2 = _conv(block, "cv2")
    cv3 = _conv(block, "cv3")
    return (
        cv1 is not None
        and cv2 is not None
        and cv3 is not None
        and cv1.in_channels == channels
        and cv2.in_channels == channels
        and cv1.out_channels == cv2.out_channels
        and cv3.in_channels == cv1.out_channels + cv2.out_channels
        and cv3.out_channels == channels
        and cv1.groups == 1
        and cv2.groups == 1
        and cv3.groups == 1
    )


def _is_supported_block(block: nn.Module, channels: int) -> bool:
    kind = type(block).__name__
    if kind == BOTTLENECK_LAYER_TYPE:
        return _is_supported_bottleneck(block, channels)
    if kind == C3K_LAYER_TYPE:
        return _is_supported_c3k(block, channels)
    return False


def find_c3k2_csp_targets(
    model: YOLO | nn.Module,
) -> list[C3k2CspTarget]:
    detection_model = _detection_model(model)
    targets = []

    for layer_idx, layer in enumerate(detection_model.model):
        if type(layer).__name__ != C3K2_LAYER_TYPE:
            continue

        channels = getattr(layer, "c", None)
        cv1 = _conv(layer, "cv1")
        cv2 = _conv(layer, "cv2")
        blocks = list(getattr(layer, "m", []))
        if (
            not isinstance(channels, int)
            or channels <= 0
            or cv1 is None
            or cv2 is None
            or cv1.out_channels != 2 * channels
            or cv2.in_channels != (2 + len(blocks)) * channels
            or cv1.groups != 1
            or cv2.groups != 1
        ):
            continue
        if not all(_is_supported_block(block, channels) for block in blocks):
            continue

        layer_path = f"model.{layer_idx}"
        block_paths = tuple(
            f"{layer_path}.m.{block_idx}" for block_idx in range(len(blocks))
        )
        targets.append(
            C3k2CspTarget(
                layer_idx=layer_idx,
                layer_path=layer_path,
                csp_channels=channels,
                block_paths=block_paths,
                block_kinds=tuple(type(block).__name__ for block in blocks),
                cv1_name=f"{layer_path}.cv1.conv",
                cv2_name=f"{layer_path}.cv2.conv",
            )
        )

    return targets


def _block_output_name(block_path: str, block_kind: str) -> str:
    if block_kind == BOTTLENECK_LAYER_TYPE:
        return f"{block_path}.cv2.conv"
    if block_kind == C3K_LAYER_TYPE:
        return f"{block_path}.cv3.conv"
    raise ValueError(f"Unsupported block kind {block_kind!r} at {block_path}")


def _csp_scores(
    scores: dict[str, torch.Tensor],
    target: C3k2CspTarget,
) -> torch.Tensor:
    cv1_score = scores.get(target.cv1_name)
    if cv1_score is None:
        raise ValueError(f"Missing score for {target.cv1_name}")

    channels = target.csp_channels
    if cv1_score.numel() != 2 * channels:
        raise ValueError(
            f"Score length {cv1_score.numel()} does not match "
            f"{2 * channels} for {target.cv1_name}"
        )

    score = cv1_score.reshape(2, channels).sum(dim=0)
    for block_path, block_kind in zip(
        target.block_paths, target.block_kinds, strict=True
    ):
        output_name = _block_output_name(block_path, block_kind)
        output_score = scores.get(output_name)
        if output_score is None:
            raise ValueError(f"Missing score for {output_name}")
        if output_score.numel() != channels:
            raise ValueError(
                f"Score length {output_score.numel()} does not match "
                f"{channels} for {output_name}"
            )
        score = score + output_score

    return score


def generate_c3k2_csp_masks(
    model: YOLO,
    targets: list[C3k2CspTarget],
    ratio: float = DEFAULT_C3K2_CSP_RATIO,
    scoring: str = DEFAULT_SCORING,
) -> dict[str, torch.BoolTensor]:
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1")

    scores = compute_scores(model, scoring)
    masks: dict[str, torch.BoolTensor] = {}

    for target in targets:
        score = _csp_scores(scores, target)
        num_to_remove = int(target.csp_channels * ratio)
        if num_to_remove == 0:
            continue

        num_to_keep = target.csp_channels - num_to_remove
        _, top_indices = torch.topk(score, num_to_keep, largest=True)
        mask = torch.zeros(target.csp_channels, dtype=torch.bool, device=score.device)
        mask[top_indices] = True
        masks[target.layer_path] = mask

    if not masks:
        raise ValueError(f"No C3k2 CSP targets selected at ratio {ratio}")

    return masks


def _get_conv(model: nn.Module, name: str) -> nn.Conv2d:
    module = model.get_submodule(name)
    if not isinstance(module, nn.Conv2d):
        raise TypeError(f"{name} is not a Conv2d")
    return module


def apply_c3k2_csp_masks(
    model: YOLO | nn.Module,
    targets: list[C3k2CspTarget],
    masks: dict[str, torch.BoolTensor],
) -> nn.Module:
    detection_model = _detection_model(model)

    for target in targets:
        c_mask = masks.get(target.layer_path)
        if c_mask is None:
            continue
        if c_mask.numel() != target.csp_channels:
            raise ValueError(
                f"Mask length {c_mask.numel()} does not match "
                f"{target.csp_channels} for {target.layer_path}"
            )

        num_blocks = len(target.block_paths)
        _prune_conv_output(
            detection_model,
            target.cv1_name,
            _get_conv(detection_model, target.cv1_name),
            c_mask.repeat(2),
        )
        _prune_conv_input(
            _get_conv(detection_model, target.cv2_name),
            c_mask.repeat(2 + num_blocks),
        )

        for block_path, block_kind in zip(
            target.block_paths, target.block_kinds, strict=True
        ):
            if block_kind == BOTTLENECK_LAYER_TYPE:
                cv1_name = f"{block_path}.cv1.conv"
                cv2_name = f"{block_path}.cv2.conv"
                _prune_conv_input(
                    _get_conv(detection_model, cv1_name),
                    c_mask,
                )
                _prune_conv_output(
                    detection_model,
                    cv2_name,
                    _get_conv(detection_model, cv2_name),
                    c_mask,
                )
                continue

            if block_kind == C3K_LAYER_TYPE:
                cv1_name = f"{block_path}.cv1.conv"
                cv2_name = f"{block_path}.cv2.conv"
                cv3_name = f"{block_path}.cv3.conv"
                _prune_conv_input(
                    _get_conv(detection_model, cv1_name),
                    c_mask,
                )
                _prune_conv_input(
                    _get_conv(detection_model, cv2_name),
                    c_mask,
                )
                _prune_conv_output(
                    detection_model,
                    cv3_name,
                    _get_conv(detection_model, cv3_name),
                    c_mask,
                )
                continue

            raise ValueError(f"Unsupported block kind {block_kind!r} at {block_path}")

    return detection_model


def report_c3k2_csp_dry_run(
    model: YOLO | nn.Module,
    targets: list[C3k2CspTarget],
    masks: dict[str, torch.BoolTensor],
    ratio: float,
    image_size: int,
) -> None:
    detection_model = _detection_model(model)
    print(f"Dry run: scope=c3k2-csp ratio={ratio}")
    print(
        f"{'layer':>5} {'csp':>5} {'blocks':>6} {'remove':>7} "
        f"{'actual':>7} {'status':<8}"
    )

    active = 0
    skipped = 0
    for target in targets:
        requested = int(target.csp_channels * ratio)
        mask = masks.get(target.layer_path)
        if mask is None:
            skipped += 1
            print(
                f"{target.layer_idx:>5} {target.csp_channels:>5} "
                f"{len(target.block_paths):>6} {requested:>7} {'0.0%':>7} "
                f"{'skipped':<8}"
            )
            continue

        active += 1
        removed = target.csp_channels - int(mask.sum())
        actual = 100.0 * removed / target.csp_channels
        print(
            f"{target.layer_idx:>5} {target.csp_channels:>5} "
            f"{len(target.block_paths):>6} {requested:>7} {actual:>6.1f}% "
            f"{'active':<8}"
        )

    before = sum(p.numel() for p in detection_model.parameters())
    trial = copy.deepcopy(detection_model)
    try:
        apply_c3k2_csp_masks(trial, targets, masks)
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
    print("Dry run passed: C3k2 CSP masks are structurally consistent")
