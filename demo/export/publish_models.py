import json
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "Anahia/yolo26n-onnx"

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "demo" / "public" / "models"
MANIFEST = MODELS_DIR / "models.json"

MODELS = [
    {
        "id": "unpruned",
        "label": "Unpruned",
        "file": "unpruned.onnx",
        "params": 2_572_280,
        "fused_params": 2_408_932,
        "gflops": 5.5,
    },
    {
        "id": "pruned-untuned",
        "label": "Pruned · untuned",
        "file": "pruned-untuned.onnx",
        "params": 2_514_276,
        "fused_params": 2_350_986,
        "gflops": 5.4,
    },
    {
        "id": "pruned-finetuned",
        "label": "Pruned · fine-tuned",
        "file": "pruned-finetuned.onnx",
        "params": 2_514_276,
        "fused_params": 2_350_986,
        "gflops": 5.4,
    },
]


def load_token() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("HF_TOKEN not found in .env")


def main() -> None:
    api = HfApi(token=load_token())
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)

    for model in MODELS:
        api.upload_file(
            path_or_fileobj=str(MODELS_DIR / model["file"]),
            path_in_repo=model["file"],
            repo_id=REPO_ID,
            repo_type="model",
        )
        print(f"uploaded {model['file']}")

    revision = api.repo_info(repo_id=REPO_ID, repo_type="model").sha
    base = f"https://huggingface.co/{REPO_ID}/resolve/{revision}"

    manifest = {
        "repository": REPO_ID,
        "revision": revision,
        "models": [
            {
                "id": model["id"],
                "label": model["label"],
                "url": f"{base}/{model['file']}",
                "params": model["params"],
                "fusedParams": model["fused_params"],
                "gflops": model["gflops"],
                "sizeBytes": (MODELS_DIR / model["file"]).stat().st_size,
            }
            for model in MODELS
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"revision {revision}")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
