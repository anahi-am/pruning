# Prune Lens

A static web demo that runs an uploaded video through three YOLO26n variants in
the browser and shows detections and per-model stats side by side. Inference
uses ONNX Runtime Web with WebGPU and falls back to WASM. The video never leaves
the device.

## What it does

- Samples the uploaded video at about 6 fps for up to 10 seconds.
- Runs the same frames through the unpruned model, the pruned model, and the
  pruned fine-tuned model.
- Draws boxes per model and reports detections, people, person confidence range,
  ms per frame, FPS, and missed or extra detections against the unpruned model.
- Confidence and IoU sliders re-filter cached pre-NMS candidates, so changing
  them does not re-run the models.
- Includes a Show differences toggle, playback, and a timeline scrubber.

## Models

All three models are fetched at runtime from
[`Anahia/yolo26n-onnx`](https://huggingface.co/Anahia/yolo26n-onnx) at a pinned
revision recorded in [`public/models/models.json`](public/models/models.json).

| id | UI name | params | fused params | GFLOPs |
|---|---|---|---|---|
| `unpruned` | YOLO26n | 2,572,280 | 2,408,932 | 5.5 |
| `pruned-untuned` | YOLO26n-Pruned | 2,514,276 | 2,350,986 | 5.4 |
| `pruned-finetuned` | YOLO26n-Pruned-Fine-Tuned | 2,514,276 | 2,350,986 | 5.4 |

The two pruned models have the same architecture; only the weights differ, so
the difference is fine-tuning rather than size.

## How it works

- `src/inference.ts` loads ONNX Runtime Web. It requests `webgpu` when
  `navigator.gpu` exists and falls back to `wasm`, both per session and at the
  execution-provider level.
- Sessions are created sequentially. ONNX Runtime rejects concurrent WebGPU
  session creation with "another WebGPU EP inference session is being created",
  and parallel creation silently falls back to WASM. Serializing creation keeps
  the demo on WebGPU.
- `src/detection.ts` letterboxes to 640, decodes the `[1, 84, N]` YOLO output,
  keeps candidates above a 0.02 floor, applies class-wise NMS, and uses defaults
  of 0.25 confidence and 0.45 IoU.
- `src/video.ts` seeks to evenly spaced times (`SAMPLE_FPS = 6`,
  `MAX_SECONDS = 10`) and reads each frame once.
- `src/stats.ts` uses `unpruned` as the baseline, class 0 as person, and IoU 0.5
  for matching. Missed counts baseline detections with no match; extra counts
  model detections with no match.
- `scripts/copy-ort.mjs` copies the ONNX Runtime wasm and mjs assets from
  `node_modules` into `public/ort` before `dev` and `build`.

## Develop

Requires [Bun](https://bun.sh) and Node. From this `demo/` directory:

```bash
bun install
bun run dev
```

Other scripts:

```bash
bun run build      # copy ORT assets, type-check, and build to dist/
bun run preview    # serve the production build
bun run lint       # oxlint
```

## Test

```bash
bun run check:decode   # TS decode against Python ground-truth fixtures
bun run e2e            # build, serve dist, run Playwright shell checks
```

`check:decode` reads fixtures from `export/fixtures/`, which is gitignored.
Generate them with `uv run python demo/export/make_fixture.py` after exporting
the models. `e2e` launches Google Chrome via the `chrome` channel, so Chrome must
be installed. The shell e2e checks the page, upload affordance, and console
errors; it does not process a video.

For a full manual check, upload a short clip and confirm all three cards reach
Done, then move the sliders and the timeline.

## WebGPU and WASM

- WebGPU needs a secure context. `http://localhost` and HTTPS qualify; a plain
  HTTP LAN address does not and uses WASM.
- The first run downloads the ONNX files from Hugging Face and compiles the
  WebGPU pipelines, so it is slower than later runs.
- If WebGPU is unavailable or a session fails, the app falls back to WASM
  automatically.

## Export models (optional)

The exported `.onnx` files and the decode fixtures are gitignored; only the
manifest and a sample image are tracked. To regenerate them:

1. Install the Python tools with `uv add ultralytics onnxruntime opencv-python`.
2. Put `yolo26n.pt` at the repo root and the two pruned checkpoints in
   `demo/export/weights/`.
3. Export: `uv run python demo/export/export_onnx.py` writes
   `public/models/*.onnx`.
4. Publish: `uv run python demo/export/publish_models.py` uploads to Hugging
   Face using `HF_TOKEN` from the repo root `.env` and rewrites
   `public/models/models.json` with the new pinned revision.
5. Fixtures: `uv run python demo/export/make_fixture.py` writes
   `export/fixtures/` for `check:decode`.
6. Verify: `uv run python demo/export/verify_onnx.py` compares ONNX output
   against the PyTorch checkpoints.

## Deploy on Vercel

The build is a static site, so any static host works. On Vercel:

- Root Directory: `demo`
- Framework Preset: Vite
- Install Command: `bun install`
- Build Command: `bun run build`
- Output Directory: `dist`

`vite.config.ts` uses `base: './'` and the ORT wasm path is resolved relative to
`document.baseURI`, so the build works at a domain root or a subpath. Models are
loaded from Hugging Face at runtime, so no server or model hosting is required.
Vercel serves over HTTPS, which satisfies the WebGPU secure-context requirement.

## Layout

```
demo/
├── src/
│   ├── App.tsx, usePruneLens.ts     # composition and pipeline hook
│   ├── inference.ts, detection.ts   # ORT sessions, decode and NMS
│   ├── video.ts, stats.ts, draw.ts  # sampling, stats, canvas drawing
│   ├── types.ts, data.ts, cocoClasses.ts
│   └── components/                  # InputCard, ControlsBar, ResultCard
├── public/models/models.json        # pinned model manifest
├── scripts/                         # copy-ort, decode check, e2e
├── export/                          # export, publish, fixture, verify tools
└── index.html, vite.config.ts
```
