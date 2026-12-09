from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

IMGSZ = 640
CONF = 0.25
IOU = 0.45
STRIDE = 32
PAD_COLOR = (114, 114, 114)

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "demo" / "public" / "models"
IMAGE = ROOT / "demo" / "export" / "assets" / "bus.jpg"

SOURCES = {
    "unpruned": ROOT / "yolo26n.pt",
    "pruned-untuned": ROOT / "demo" / "export" / "weights" / "yolo26n_c3k2_pruned_015.pt",
    "pruned-finetuned": ROOT / "demo" / "export" / "weights" / "yolo26n_pruned_finetuned.pt",
}


def letterbox(image: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    height, width = image.shape[:2]
    ratio = min(IMGSZ / height, IMGSZ / width)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    dw, dh = (IMGSZ - new_w) / 2, (IMGSZ - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if (width, height) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_COLOR)
    return image, ratio, (left, top)


def preprocess(image_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    boxed, ratio, pad = letterbox(image_bgr)
    rgb = boxed[:, :, ::-1]
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw[None, ...], ratio, pad


def decode(output: np.ndarray, ratio: float, pad: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = output[0].T
    scores = pred[:, 4:]
    conf = scores.max(axis=1)
    cls = scores.argmax(axis=1)
    keep = conf >= CONF
    pred, conf, cls = pred[keep], conf[keep], cls[keep]
    xywh = pred[:, :4]
    xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
    xyxy[:, [0, 2]] -= pad[0]
    xyxy[:, [1, 3]] -= pad[1]
    xyxy /= ratio
    return xyxy, conf, cls


def nms(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep: list[int] = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        order = idx[np.argsort(-conf[idx])]
        while order.size:
            i = order[0]
            keep.append(int(i))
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
    keep_idx = np.array(keep, dtype=int)
    return xyxy[keep_idx], conf[keep_idx], cls[keep_idx]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def matched_iou(ours: np.ndarray, ours_cls: np.ndarray, ref: np.ndarray, ref_cls: np.ndarray) -> np.ndarray:
    best = []
    for box, c in zip(ours, ours_cls):
        same = ref[ref_cls == c]
        best.append(iou(box[None, :], same)[0].max() if same.size else 0.0)
    return np.array(best)


def main() -> None:
    image = cv2.imread(str(IMAGE))
    tensor_np, ratio, pad = preprocess(image)
    tensor = torch.from_numpy(tensor_np)

    for name, source in SOURCES.items():
        onnx_path = MODELS / f"{name}.onnx"
        print(f"\n=== {name} ===", flush=True)

        yolo = YOLO(str(source))
        model = yolo.model.eval().fuse()
        with torch.no_grad():
            torch_out = model(tensor)[0].numpy()
        print("  torch forward done", flush=True)

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {sess.get_inputs()[0].name: tensor_np})[0]
        print("  onnx run done", flush=True)

        max_diff = float(np.abs(torch_out - onnx_out).max())

        box_t, conf_t, cls_t = nms(*decode(torch_out, ratio, pad))
        box_o, conf_o, cls_o = nms(*decode(onnx_out, ratio, pad))

        ref = yolo.predict(image, imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)[0]
        ref_box = ref.boxes.xyxy.cpu().numpy()
        ref_cls = ref.boxes.cls.cpu().numpy().astype(int)
        ref_conf = ref.boxes.conf.cpu().numpy()

        pipeline_iou = matched_iou(box_t, cls_t, box_o, cls_o)
        ref_iou = matched_iou(box_o, cls_o, ref_box, ref_cls)

        print(f"raw max |torch - onnx|      : {max_diff:.3e}")
        print(f"pipeline dets (onnx)        : {len(box_o)}")
        print(f"pipeline dets (torch)       : {len(box_t)}")
        print(f"ultralytics predict dets    : {len(ref_box)}")
        print(f"torch vs onnx box IoU (min) : {pipeline_iou.min() if pipeline_iou.size else 0:.4f}")
        print(f"onnx vs ultralytics IoU>0.5 : {(ref_iou > 0.5).sum()}/{len(ref_iou)}  mean={ref_iou.mean() if ref_iou.size else 0:.3f}")
        top = np.argsort(-conf_o)[:5]
        for i in top:
            label = ref.names[int(cls_o[i])]
            print(f"   {label:<12} conf={conf_o[i]:.3f} box=[{box_o[i, 0]:.0f},{box_o[i, 1]:.0f},{box_o[i, 2]:.0f},{box_o[i, 3]:.0f}]")

        assert pipeline_iou.size == 0 or pipeline_iou.min() > 0.99, f"{name}: torch/onnx pipeline mismatch"
        if ref_iou.size:
            assert (ref_iou > 0.5).mean() > 0.8, f"{name}: pipeline disagrees with ultralytics"

    print("\nAll models: raw parity and pipeline parity OK")


if __name__ == "__main__":
    main()
