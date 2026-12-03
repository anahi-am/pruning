import pytest
import torch
from ultralytics import YOLO

from src.c3k2_internal import (
    apply_c3k2_internal_masks,
    find_c3k2_internal_targets,
    generate_c3k2_internal_masks,
)
from tests.helpers import C3k2, FakeYOLO, TinyModel

EXPECTED_REAL_TARGETS = [
    "model.2.m.0",
    "model.4.m.0",
    "model.6.m.0.m.0",
    "model.6.m.0.m.1",
    "model.8.m.0.m.0",
    "model.8.m.0.m.1",
    "model.13.m.0.m.0",
    "model.13.m.0.m.1",
    "model.16.m.0.m.0",
    "model.16.m.0.m.1",
    "model.19.m.0.m.0",
    "model.19.m.0.m.1",
    "model.22.m.0.0",
]


def test_find_targets_recurses_into_nested_c3k() -> None:
    model = TinyModel([C3k2(4, 8, 4, nested=True)])

    targets = find_c3k2_internal_targets(model)

    assert [target.block_path for target in targets] == [
        "model.0.m.0.m.0",
        "model.0.m.0.m.1",
    ]


def test_find_targets_handles_direct_bottleneck() -> None:
    model = TinyModel([C3k2(4, 8, 4)])

    targets = find_c3k2_internal_targets(model)

    assert [target.block_path for target in targets] == ["model.0.m.0"]


def test_generate_masks_skips_zero_removal_target() -> None:
    model = TinyModel([C3k2(4, 8, 8)])

    with pytest.raises(ValueError, match="No C3k2 internal targets selected"):
        generate_c3k2_internal_masks(
            FakeYOLO(model), find_c3k2_internal_targets(model), ratio=0.05
        )


def test_generate_masks_uses_floor_removal_count() -> None:
    model = TinyModel([C3k2(4, 32, 32)])
    targets = find_c3k2_internal_targets(model)

    masks = generate_c3k2_internal_masks(FakeYOLO(model), targets, ratio=0.05)

    assert set(masks) == {"model.0.m.0.cv1.conv"}
    assert int(masks["model.0.m.0.cv1.conv"].sum()) == 31


def test_apply_masks_preserves_outer_c3k2_and_residual() -> None:
    model = TinyModel([C3k2(4, 8, 4)])
    targets = find_c3k2_internal_targets(model)
    masks = generate_c3k2_internal_masks(FakeYOLO(model), targets, ratio=0.5)

    apply_c3k2_internal_masks(model, targets, masks)

    block = model.model[0].m[0]
    assert block.cv1.conv.out_channels == 2
    assert block.cv1.bn.num_features == 2
    assert block.cv2.conv.in_channels == 2
    assert model.model[0].cv1.conv.out_channels == 8
    assert model.model[0].cv2.conv.in_channels == 16

    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 4, 8, 8))
    assert output.shape == (1, 8, 8, 8)


def test_apply_masks_handles_nested_c3k_bottlenecks() -> None:
    model = TinyModel([C3k2(4, 8, 4, nested=True)])
    targets = find_c3k2_internal_targets(model)
    masks = generate_c3k2_internal_masks(FakeYOLO(model), targets, ratio=0.5)

    apply_c3k2_internal_masks(model, targets, masks)

    nested = model.model[0].m[0]
    assert nested.m[0].cv1.conv.out_channels == 2
    assert nested.m[1].cv2.conv.in_channels == 2

    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 4, 8, 8))
    assert output.shape == (1, 8, 8, 8)


@pytest.mark.integration
def test_real_model_discovers_all_thirteen_targets() -> None:
    model = YOLO("yolo26n.pt")

    targets = find_c3k2_internal_targets(model.model)

    assert [target.block_path for target in targets] == EXPECTED_REAL_TARGETS


@pytest.mark.integration
def test_real_model_has_nine_active_targets_at_005() -> None:
    model = YOLO("yolo26n.pt")
    targets = find_c3k2_internal_targets(model.model)

    masks = generate_c3k2_internal_masks(model, targets, ratio=0.05)

    assert len(masks) == 9
    assert "model.2.m.0.cv1.conv" not in masks
    assert "model.4.m.0.cv1.conv" not in masks
    assert "model.16.m.0.m.0.cv1.conv" not in masks
    assert "model.16.m.0.m.1.cv1.conv" not in masks


@pytest.mark.integration
def test_real_model_apply_at_005_forward() -> None:
    model = YOLO("yolo26n.pt")
    targets = find_c3k2_internal_targets(model.model)
    masks = generate_c3k2_internal_masks(model, targets, ratio=0.05)

    before = sum(p.numel() for p in model.model.parameters())
    apply_c3k2_internal_masks(model.model, targets, masks)
    after = sum(p.numel() for p in model.model.parameters())

    assert after == before - 17310
    model.model.eval()
    with torch.no_grad():
        model.model(torch.zeros(1, 3, 640, 640))
