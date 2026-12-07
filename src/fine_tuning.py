# %% [markdown]
# # Fine-Tuning the Pruned YOLO Model on Full COCO with Modal
# Run this as a Modal app with a GPU: `uv run modal run --detach src/fine_tuning.py`.
#
# The workflow:
# 1. create the Modal secret `huggingface` containing an HF_TOKEN
# 2. download COCO once into the `/work` volume and build the YOLO layout
# 3. load the pruned checkpoint, sanity check, and train for 30 epochs
# 4. upload last.pt and best.pt to Hugging Face after every epoch
#
# A single Modal function runs all 30 epochs (24h max). If it hits the timeout,
# set RESUME=True to continue from the last.pt stored in the Hugging Face repo.

# %%
import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import modal
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import load_checkpoint

try:
    from ultralytics.utils import ASSETS_URL
except ImportError:
    from ultralytics.utils.downloads import ASSETS_URL
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.downloads import download

MODAL_ROOT = Path("/work")
INPUT_ROOT = MODAL_ROOT / "datasets"
WORKING_DIR = MODAL_ROOT / "working"
COCO_INPUT_DIR = INPUT_ROOT / "coco"

WORK_DATASET_DIR = WORKING_DIR / "datasets/coco"
COCO_YAML = WORKING_DIR / "coco_finetune.yaml"
OUTPUT_PATH = WORKING_DIR / "yolo26n_pruned_finetuned.pt"
RUN_PROJECT = WORKING_DIR / "runs/train"
RUN_NAME = "pruned_finetune"

MODEL_REPO_ID = "Anahia/yolo26n_pruned"
MODEL_FILENAME = "yolo26n_c3k2_pruned_015.pt"
EXPECTED_PARAMS = 2_514_276
EXPECTED_SHA256 = "2b8916e7f936069d9b9cf6ac9e5af097ab9f5100cf6d17f99edcb16f121d625e"
HF_CHECKPOINT_REPO_ID = "Anahia/yolo26n_pruned_finetuned"
HF_CHECKPOINT_PRIVATE = True
HF_TOKEN_SECRET = "HF_TOKEN"
CHECKPOINT_LAST = "last.pt"
CHECKPOINT_BEST = "best.pt"

MODAL_APP_NAME = "yolo-finetune"
MODAL_VOLUME_NAME = "yolo-finetune"
MODAL_SECRET_NAME = "huggingface"
MODAL_GPU = "L4"
MODAL_TIMEOUT = 86_400
MODAL_CPU = 8
MODAL_MEMORY = 32_768
MODAL_PYTHON_VERSION = "3.12"
MODAL_ULTRALYTICS_VERSION = "8.4.215"

RESUME = False
UPLOAD_CHECKPOINTS = True
CHECKPOINT_UPLOAD_PERIOD = 1
EPOCHS = 30
CLOSE_MOSAIC = 7
IMAGE_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 2
LR0 = 1e-4
LRF = 0.01
OPTIMIZER = "AdamW"
WARMUP_EPOCHS = 1
WARMUP_BIAS_LR = 0.0
PATIENCE = 15
AMP = True

EXPECTED_CLASSES = 80
LABEL_SAMPLE_SIZE = 200
SANITY_DATA = "coco8.yaml"
SANITY_MIN_MAP50 = 0.5
SPLITS = ("train", "val")
ULTRALYTICS_SPLITS = ("train2017", "val2017")


@dataclass(frozen=True)
class DatasetLayout:
    data_root: Path
    train_entry: str
    val_entry: str
    label_dirs: dict[str, Path]
    uses_input: bool


def find_split_dir(root: Path, split: str) -> Path | None:
    candidates = [
        root / split,
        root / "images" / split,
        root / "coco2017" / split,
        root / "coco2017" / "images" / split,
        root / "coco" / split,
        root / "coco" / "images" / split,
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate
    for candidate in root.rglob(split):
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate
    return None


def find_label_dir(root: Path, split: str) -> Path | None:
    candidates = [
        root / "labels" / split,
        root / split / "labels",
        root / "coco" / "labels" / split,
        root / "coco2017" / "labels" / split,
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    for candidate in root.rglob(f"labels/{split}"):
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    for candidate in root.rglob(f"{split}/labels"):
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    return None


def resolve_dataset_layout(input_dir: Path, work_dir: Path) -> DatasetLayout:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {input_dir}")

    direct = all(
        (input_dir / split / "images").is_dir()
        and (input_dir / split / "labels").is_dir()
        for split in SPLITS
    )
    if direct:
        return DatasetLayout(
            data_root=input_dir,
            train_entry="train/images",
            val_entry="val/images",
            label_dirs={split: input_dir / split / "labels" for split in SPLITS},
            uses_input=True,
        )

    image_dirs = {
        split: find_split_dir(input_dir, split) for split in ULTRALYTICS_SPLITS
    }
    missing_images = [split for split, path in image_dirs.items() if path is None]
    if missing_images:
        raise FileNotFoundError(
            f"Could not find images for {missing_images} under {input_dir}. "
            "Update COCO_INPUT_DIR to the mounted COCO dataset root"
        )
    image_dirs = {split: path for split, path in image_dirs.items() if path is not None}

    label_dirs = {
        split: find_label_dir(input_dir, ultra)
        for split, ultra in zip(SPLITS, ULTRALYTICS_SPLITS)
    }
    if all(path is not None for path in label_dirs.values()):
        label_dirs = {
            split: path for split, path in label_dirs.items() if path is not None
        }
        return DatasetLayout(
            data_root=input_dir,
            train_entry=image_dirs[ULTRALYTICS_SPLITS[0]]
            .relative_to(input_dir)
            .as_posix(),
            val_entry=image_dirs[ULTRALYTICS_SPLITS[1]]
            .relative_to(input_dir)
            .as_posix(),
            label_dirs=label_dirs,
            uses_input=True,
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    download(f"{ASSETS_URL}/coco2017labels.zip", dir=work_dir.parent, delete=True)
    downloaded_labels = {
        split: work_dir / "labels" / ultra
        for split, ultra in zip(SPLITS, ULTRALYTICS_SPLITS)
    }
    missing_labels = [
        split for split, path in downloaded_labels.items() if not path.is_dir()
    ]
    if missing_labels:
        raise FileNotFoundError(f"Downloaded labels are missing for {missing_labels}")

    for split, ultra in zip(SPLITS, ULTRALYTICS_SPLITS):
        images_link = work_dir / "images" / ultra
        labels_link = work_dir / "labels" / ultra
        images_link.parent.mkdir(parents=True, exist_ok=True)
        labels_link.parent.mkdir(parents=True, exist_ok=True)
        if not images_link.is_symlink() and not images_link.exists():
            images_link.symlink_to(image_dirs[ultra], target_is_directory=True)
        if not labels_link.is_symlink() and not labels_link.exists():
            labels_link.symlink_to(downloaded_labels[split], target_is_directory=True)

    return DatasetLayout(
        data_root=work_dir,
        train_entry=f"images/{ULTRALYTICS_SPLITS[0]}",
        val_entry=f"images/{ULTRALYTICS_SPLITS[1]}",
        label_dirs=downloaded_labels,
        uses_input=False,
    )


def ensure_coco_dataset() -> None:
    images = {ultra: COCO_INPUT_DIR / "images" / ultra for ultra in ULTRALYTICS_SPLITS}
    labels = {ultra: COCO_INPUT_DIR / "labels" / ultra for ultra in ULTRALYTICS_SPLITS}

    missing_images = [ultra for ultra, path in images.items() if not path.is_dir()]
    missing_labels = [ultra for ultra, path in labels.items() if not path.is_dir()]
    if missing_images or missing_labels:
        COCO_INPUT_DIR.mkdir(parents=True, exist_ok=True)
        if missing_labels:
            download(
                [f"{ASSETS_URL}/coco2017labels.zip"],
                dir=COCO_INPUT_DIR.parent,
                delete=True,
                exist_ok=True,
            )
        if missing_images:
            image_urls = {
                "train2017": "http://images.cocodataset.org/zips/train2017.zip",
                "val2017": "http://images.cocodataset.org/zips/val2017.zip",
            }
            download(
                [image_urls[ultra] for ultra in missing_images],
                dir=COCO_INPUT_DIR / "images",
                threads=3,
                delete=True,
                exist_ok=True,
            )

    for split, ultra in zip(SPLITS, ULTRALYTICS_SPLITS):
        images_link = COCO_INPUT_DIR / split / "images"
        labels_link = COCO_INPUT_DIR / split / "labels"
        images_link.parent.mkdir(parents=True, exist_ok=True)
        for link, target in (
            (images_link, images[ultra]),
            (labels_link, labels[ultra]),
        ):
            if link.is_symlink():
                link.unlink()
            if not link.exists():
                link.symlink_to(target, target_is_directory=True)

    volume.commit()


def validate_labels(label_dir: Path, split: str) -> tuple[int, int]:
    files = list(label_dir.glob("*.txt"))[:LABEL_SAMPLE_SIZE]
    if not files:
        raise FileNotFoundError(f"No label files found in {label_dir}")

    min_class = EXPECTED_CLASSES
    max_class = -1
    non_empty = 0
    for path in files:
        has_annotation = False
        for line in path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            has_annotation = True
            if len(parts) != 5:
                raise ValueError(
                    f"{path} has {len(parts)} fields, expected 5 for detection boxes"
                )
            class_id = int(parts[0])
            min_class = min(min_class, class_id)
            max_class = max(max_class, class_id)
        if has_annotation:
            non_empty += 1

    if non_empty == 0:
        raise ValueError(f"No annotations found in sampled {split} label files")

    if min_class < 0 or max_class >= EXPECTED_CLASSES:
        raise ValueError(
            f"{split} class ids range {min_class} to {max_class}, "
            f"expected 0 to {EXPECTED_CLASSES - 1}"
        )
    return min_class, max_class


def build_dataset_config(
    data_root: Path,
    train_entry: str,
    val_entry: str,
    output_path: Path,
) -> dict:
    config = YAML.load(check_yaml("coco.yaml"))
    config["path"] = str(data_root)
    config["train"] = train_entry
    config["val"] = val_entry
    config.pop("test", None)
    config.pop("download", None)
    YAML.save(output_path, config)
    return config


def sanity_check_model(model: YOLO) -> float:
    metrics = model.val(
        data=SANITY_DATA,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        verbose=False,
    )
    map50 = float(metrics.box.map50)
    if map50 < SANITY_MIN_MAP50:
        raise RuntimeError(
            f"Sanity check failed: mAP50 {map50:.3f} on {SANITY_DATA} is below "
            f"{SANITY_MIN_MAP50:.2f}; the loaded checkpoint is likely broken"
        )
    return map50


def _hf_token() -> str | None:
    return os.environ.get(HF_TOKEN_SECRET)


def _hf_api():
    from huggingface_hub import HfApi

    token = _hf_token()
    if not token:
        raise RuntimeError(
            f"HF_TOKEN is required to upload checkpoints. "
            f"Add the Modal secret {MODAL_SECRET_NAME}"
        )
    api = HfApi(token=token)
    api.create_repo(
        repo_id=HF_CHECKPOINT_REPO_ID,
        repo_type="model",
        private=HF_CHECKPOINT_PRIVATE,
        exist_ok=True,
    )
    return api


def _download_checkpoint(
    repo_id: str, filename: str, force_download: bool = False
) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                token=_hf_token(),
                force_download=force_download,
            )
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {filename} from {repo_id}: {exc}"
        ) from exc


def _prepare_resume_checkpoints() -> Path:
    weights_dir = RUN_PROJECT / RUN_NAME / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    last_source = _download_checkpoint(
        HF_CHECKPOINT_REPO_ID, CHECKPOINT_LAST, force_download=True
    )
    last_path = weights_dir / CHECKPOINT_LAST
    shutil.copy2(last_source, last_path)

    try:
        best_source = _download_checkpoint(
            HF_CHECKPOINT_REPO_ID, CHECKPOINT_BEST, force_download=True
        )
    except RuntimeError:
        pass
    else:
        shutil.copy2(best_source, weights_dir / CHECKPOINT_BEST)

    return last_path


def _upload_checkpoint(api, path: Path, filename: str) -> None:
    if not path.exists():
        return
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=filename,
        repo_id=HF_CHECKPOINT_REPO_ID,
    )


def _upload_checkpoints(api, trainer) -> None:
    if not UPLOAD_CHECKPOINTS or api is None:
        return
    if CHECKPOINT_UPLOAD_PERIOD <= 0:
        return
    if (trainer.epoch + 1) % CHECKPOINT_UPLOAD_PERIOD != 0:
        return
    for path, filename in (
        (trainer.last, CHECKPOINT_LAST),
        (trainer.best, CHECKPOINT_BEST),
    ):
        try:
            _upload_checkpoint(api, path, filename)
        except Exception as exc:  # noqa: BLE001
            print(f"Checkpoint upload failed for {filename}: {exc}")


class PrunedDetectionTrainer(DetectionTrainer):
    def setup_model(self):
        if isinstance(self.model, torch.nn.Module):
            return None
        if not self.resume:
            return super().setup_model()
        checkpoint_path = self.model
        weights, ckpt = load_checkpoint(checkpoint_path)
        self.model = weights
        return ckpt


# %%
def run_fine_tuning() -> None:
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    ensure_coco_dataset()

    layout = resolve_dataset_layout(COCO_INPUT_DIR, WORK_DATASET_DIR)
    print(f"Using dataset root {layout.data_root}")

    build_dataset_config(
        layout.data_root, layout.train_entry, layout.val_entry, COCO_YAML
    )
    print(f"Wrote dataset config to {COCO_YAML}")

    for split in SPLITS:
        lowest, highest = validate_labels(layout.label_dirs[split], split)
        print(f"{split} class ids: {lowest} to {highest}")

    hf_api = _hf_api() if UPLOAD_CHECKPOINTS else None

    if RESUME:
        model_path = str(_prepare_resume_checkpoints())
        print(f"Resuming from {model_path}")
    else:
        model_path = str(_download_checkpoint(MODEL_REPO_ID, MODEL_FILENAME))
        actual_sha256 = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
        if actual_sha256 != EXPECTED_SHA256:
            raise RuntimeError(
                f"Artifact SHA256 mismatch: got {actual_sha256}, "
                f"expected {EXPECTED_SHA256}"
            )
        print(f"Loaded pruned model from {model_path}")

    model = YOLO(model_path)
    loaded_params = sum(p.numel() for p in model.model.parameters())
    if loaded_params != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Artifact parameter mismatch: got {loaded_params:,}, "
            f"expected {EXPECTED_PARAMS:,}"
        )
    print(f"Parameters: {loaded_params:,}")

    model.model.eval()
    with torch.no_grad():
        model.model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    print("Dummy forward pass succeeded")

    sanity_map50 = sanity_check_model(model)
    print(f"Sanity check passed: mAP50 {sanity_map50:.3f} on {SANITY_DATA}")

    trainer = PrunedDetectionTrainer(
        overrides={
            "model": model_path,
            "data": str(COCO_YAML),
            "epochs": EPOCHS,
            "close_mosaic": CLOSE_MOSAIC,
            "imgsz": IMAGE_SIZE,
            "batch": BATCH,
            "device": DEVICE,
            "workers": WORKERS,
            "lr0": LR0,
            "lrf": LRF,
            "optimizer": OPTIMIZER,
            "warmup_epochs": WARMUP_EPOCHS,
            "warmup_bias_lr": WARMUP_BIAS_LR,
            "patience": PATIENCE,
            "amp": AMP,
            "project": str(RUN_PROJECT),
            "name": RUN_NAME,
            "exist_ok": True,
            "resume": model_path if RESUME else False,
        }
    )
    trainer.add_callback(
        "on_model_save",
        lambda t: (_upload_checkpoints(hf_api, t), volume.commit()),
    )

    if RESUME:
        trainer.train()
    else:
        expected_params = sum(p.numel() for p in model.model.parameters())
        model.model.requires_grad_(True)
        trainer.model = model.model
        actual_params = sum(p.numel() for p in trainer.model.parameters())
        if actual_params != expected_params:
            raise RuntimeError(
                f"Trainer rebuilt the model from model.yaml: {actual_params:,} "
                f"parameters, expected the pruned {expected_params:,}"
            )
        trainer.train()

    last_path = RUN_PROJECT / RUN_NAME / "weights" / "last.pt"
    best_path = RUN_PROJECT / RUN_NAME / "weights" / "best.pt"
    source_path = best_path if best_path.exists() else last_path
    if not source_path.exists():
        raise FileNotFoundError(f"No checkpoint found at {source_path}")

    best_model = YOLO(str(source_path))
    best_model.save(str(OUTPUT_PATH))

    reloaded = YOLO(str(OUTPUT_PATH))
    reloaded.model.eval()
    with torch.no_grad():
        reloaded.model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    print(f"Saved fine-tuned model to {OUTPUT_PATH}")
    print("Post-training reload verified")

    if UPLOAD_CHECKPOINTS and hf_api is not None:
        try:
            _upload_checkpoint(hf_api, OUTPUT_PATH, OUTPUT_PATH.name)
        except Exception as exc:  # noqa: BLE001
            print(f"Checkpoint upload failed for {OUTPUT_PATH.name}: {exc}")

    metrics = YOLO(str(OUTPUT_PATH)).val(
        data=str(COCO_YAML),
        imgsz=IMAGE_SIZE,
        batch=BATCH,
        device=DEVICE,
    )
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50_95: {metrics.box.map:.4f}")


app = modal.App(MODAL_APP_NAME)

image = (
    modal.Image.debian_slim(python_version=MODAL_PYTHON_VERSION)
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .uv_pip_install(
        "torch",
        "torchvision",
        f"ultralytics=={MODAL_ULTRALYTICS_VERSION}",
        "huggingface_hub",
    )
    .env(
        {
            "YOLO_CONFIG_DIR": str(MODAL_ROOT / "working" / "ultralytics"),
            "MPLBACKEND": "Agg",
        }
    )
)

volume = modal.Volume.from_name(
    MODAL_VOLUME_NAME, create_if_missing=True, version=2
)


@app.function(
    image=image,
    gpu=MODAL_GPU,
    timeout=MODAL_TIMEOUT,
    volumes={str(MODAL_ROOT): volume},
    secrets=[modal.Secret.from_name(MODAL_SECRET_NAME)],
    cpu=MODAL_CPU,
    memory=MODAL_MEMORY,
)
def train() -> None:
    run_fine_tuning()
    volume.commit()


@app.local_entrypoint()
def main() -> None:
    print(f"Training run spawned: {train.spawn().object_id}")
