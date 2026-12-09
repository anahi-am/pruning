from pathlib import Path

from ultralytics import YOLO

IMGSZ = 640
OPSET = 17

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "demo" / "export" / "weights"
OUT = ROOT / "demo" / "public" / "models"

MODELS = {
    "unpruned": ROOT / "yolo26n.pt",
    "pruned-untuned": WEIGHTS / "yolo26n_c3k2_pruned_015.pt",
    "pruned-finetuned": WEIGHTS / "yolo26n_pruned_finetuned.pt",
}


def export(name: str, weights: Path) -> Path:
    exported = Path(
        YOLO(str(weights)).export(
            format="onnx",
            imgsz=IMGSZ,
            opset=OPSET,
            simplify=True,
            dynamic=False,
            half=False,
        )
    )
    target = OUT / f"{name}.onnx"
    exported.replace(target)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, weights in MODELS.items():
        target = export(name, weights)
        size_mb = target.stat().st_size / 1e6
        print(f"{name}: {target.relative_to(ROOT)} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
