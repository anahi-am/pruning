import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMGSZ = 640
CONF = 0.25
IOU = 0.45

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "demo" / "public" / "models"
IMAGE = ROOT / "demo" / "export" / "assets" / "bus.jpg"
FIXTURES = ROOT / "demo" / "export" / "fixtures"

IDS = ["unpruned", "pruned-untuned", "pruned-finetuned"]


def js_round(value: float) -> int:
    return int(math.floor(value + 0.5))


def letterbox_params(width: int, height: int) -> tuple[float, int, int, int, int]:
    ratio = min(IMGSZ / width, IMGSZ / height)
    new_w, new_h = js_round(width * ratio), js_round(height * ratio)
    return ratio, new_w, new_h, js_round((IMGSZ - new_w) / 2), js_round((IMGSZ - new_h) / 2)


def preprocess(image: np.ndarray, params: tuple[float, int, int, int, int]) -> np.ndarray:
    _, new_w, new_h, pad_x, pad_y = params
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((IMGSZ, IMGSZ, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    rgb = canvas[:, :, ::-1]
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)[None] / 255.0


def decode_nms(output: np.ndarray, params: tuple[float, int, int, int, int]) -> list[dict]:
    ratio, _, _, pad_x, pad_y = params
    pred = output[0].T
    scores = pred[:, 4:]
    conf = scores.max(axis=1)
    cls = scores.argmax(axis=1)
    keep = conf >= CONF
    pred, conf, cls = pred[keep], conf[keep], cls[keep]
    xywh = pred[:, :4]
    xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
    xyxy[:, [0, 2]] -= pad_x
    xyxy[:, [1, 3]] -= pad_y
    xyxy /= ratio

    kept = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        order = idx[np.argsort(-conf[idx])]
        while order.size:
            i = order[0]
            kept.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
            yy1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
            xx2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
            yy2 = np.minimum(xyxy[i, 3], xyxy[rest, 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
            area_o = (xyxy[rest, 2] - xyxy[rest, 0]) * (xyxy[rest, 3] - xyxy[rest, 1])
            overlap = inter / (area_i + area_o - inter + 1e-9)
            order = rest[overlap <= IOU]

    return [
        {
            "classId": int(cls[i]),
            "score": float(conf[i]),
            "x1": float(xyxy[i, 0]),
            "y1": float(xyxy[i, 1]),
            "x2": float(xyxy[i, 2]),
            "y2": float(xyxy[i, 3]),
        }
        for i in kept
    ]


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(IMAGE))
    height, width = image.shape[:2]
    params = letterbox_params(width, height)
    tensor = preprocess(image, params)

    for model_id in IDS:
        session = ort.InferenceSession(
            str(MODELS / f"{model_id}.onnx"), providers=["CPUExecutionProvider"]
        )
        raw = session.run(None, {session.get_inputs()[0].name: tensor})[0]

        (FIXTURES / f"{model_id}.f32").write_bytes(raw.astype(np.float32).tobytes())
        meta = {
            "origW": width,
            "origH": height,
            "ratio": params[0],
            "width": params[1],
            "height": params[2],
            "padX": params[3],
            "padY": params[4],
            "detections": decode_nms(raw, params),
        }
        (FIXTURES / f"{model_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"{model_id}: {len(meta['detections'])} detections -> fixtures")


if __name__ == "__main__":
    main()
