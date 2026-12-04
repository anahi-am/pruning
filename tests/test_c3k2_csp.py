import pytest
import torch
from torch import nn
from ultralytics import YOLO

from src.c3k2_csp import (
    apply_c3k2_csp_masks,
    find_c3k2_csp_targets,
    generate_c3k2_csp_masks,
)
from tests.helpers import Bottleneck, FakeYOLO, TinyC3k, TinyConv, TinyModel

EXPECTED_REAL_LAYERS = [2, 4, 6, 8, 13, 16, 19]


class C3k(TinyC3k):
    pass


class C3k2(nn.Module):
    def __init__(self, in_channels: int, channels: int, block_kinds: list[str]) -> None:
        super().__init__()
        self.c = channels
        self.cv1 = TinyConv(in_channels, 2 * channels)
        self.cv2 = TinyConv((2 + len(block_kinds)) * channels, in_channels)
        blocks = []
        for block_kind in block_kinds:
            if block_kind == "Bottleneck":
                blocks.append(Bottleneck(channels, channels // 2))
            elif block_kind == "C3k":
                blocks.append(C3k(channels, channels // 2))
            else:
                blocks.append(nn.Sequential(Bottleneck(channels, channels // 2)))
        self.m = nn.ModuleList(blocks)
        self.f = -1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0, y1 = self.cv1(x).chunk(2, dim=1)
        outputs = [y0, y1]
        for block in self.m:
            outputs.append(block(outputs[-1]))
        return self.cv2(torch.cat(outputs, dim=1))


def test_find_targets_supports_bottleneck_and_c3k() -> None:
    model = TinyModel([C3k2(4, 8, ["Bottleneck", "C3k"])])

    targets = find_c3k2_csp_targets(model)

    assert len(targets) == 1
    target = targets[0]
    assert target.layer_path == "model.0"
    assert target.csp_channels == 8
    assert target.block_paths == ("model.0.m.0", "model.0.m.1")
    assert target.block_kinds == ("Bottleneck", "C3k")
    assert target.cv1_name == "model.0.cv1.conv"
    assert target.cv2_name == "model.0.cv2.conv"


def test_find_targets_skips_unsupported_block() -> None:
    model = TinyModel([C3k2(4, 8, ["PSABlock"])])

    assert find_c3k2_csp_targets(model) == []


def test_generate_masks_skips_zero_removal() -> None:
    model = TinyModel(
        [
            C3k2(4, 8, ["Bottleneck"]),
            C3k2(4, 4, ["Bottleneck"]),
        ]
    )
    targets = find_c3k2_csp_targets(model)

    masks = generate_c3k2_csp_masks(FakeYOLO(model), targets, ratio=0.2)

    assert set(masks) == {"model.0"}
    assert int(masks["model.0"].sum()) == 7


def test_generate_masks_raises_when_nothing_selected() -> None:
    model = TinyModel([C3k2(4, 4, ["Bottleneck"])])
    targets = find_c3k2_csp_targets(model)

    with pytest.raises(ValueError, match="No C3k2 CSP targets selected"):
        generate_c3k2_csp_masks(FakeYOLO(model), targets, ratio=0.1)


def test_apply_masks_prunes_csp_and_blocks() -> None:
    model = TinyModel([C3k2(4, 8, ["Bottleneck", "C3k"])])
    targets = find_c3k2_csp_targets(model)
    masks = generate_c3k2_csp_masks(FakeYOLO(model), targets, ratio=0.5)

    apply_c3k2_csp_masks(model, targets, masks)

    layer = model.model[0]
    assert layer.cv1.conv.out_channels == 8
    assert layer.cv1.bn.num_features == 8
    assert layer.cv2.conv.in_channels == 16

    bottleneck = layer.m[0]
    assert bottleneck.cv1.conv.in_channels == 4
    assert bottleneck.cv2.conv.out_channels == 4
    assert bottleneck.cv2.bn.num_features == 4

    nested = layer.m[1]
    assert nested.cv1.conv.in_channels == 4
    assert nested.cv2.conv.in_channels == 4
    assert nested.cv3.conv.out_channels == 4
    assert nested.cv3.bn.num_features == 4

    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 4, 8, 8))
    assert output.shape == (1, 4, 8, 8)


@pytest.mark.integration
def test_real_model_csp_targets_and_forward() -> None:
    model = YOLO("yolo26n.pt")
    targets = find_c3k2_csp_targets(model)

    assert [target.layer_idx for target in targets] == EXPECTED_REAL_LAYERS
    assert all(target.layer_idx != 22 for target in targets)

    masks = generate_c3k2_csp_masks(model, targets, ratio=0.10)
    before = sum(p.numel() for p in model.model.parameters())
    apply_c3k2_csp_masks(model.model, targets, masks)
    after = sum(p.numel() for p in model.model.parameters())

    assert after < before
    model.model.eval()
    with torch.no_grad():
        model.model(torch.zeros(1, 3, 640, 640))
