import { useCallback, useEffect, useState } from 'react'
import { Dropzone } from './components/Dropzone'
import { ModelCard } from './components/ModelCard'
import { ResultPanel } from './components/ResultPanel'
import { loadManifest } from './data'
import { loadImage, runModel, type InferenceResult } from './inference'
import type { Manifest, ModelInfo } from './types'

type StatusMap = Record<string, { pending: boolean; error?: string }>

export default function App() {
  const [manifest, setManifest] = useState<Manifest | null>(null)
  const [manifestError, setManifestError] = useState<string | null>(null)
  const [image, setImage] = useState<HTMLImageElement | null>(null)
  const [fileName, setFileName] = useState<string | null>(null)
  const [results, setResults] = useState<Record<string, InferenceResult>>({})
  const [status, setStatus] = useState<StatusMap>({})

  useEffect(() => {
    loadManifest()
      .then(setManifest)
      .catch((cause: unknown) => setManifestError(String(cause)))
  }, [])

  const runAll = useCallback(async (target: HTMLImageElement, models: ModelInfo[]) => {
    setResults({})
    setStatus(Object.fromEntries(models.map((model) => [model.id, { pending: true }])))
    await Promise.all(
      models.map(async (model) => {
        try {
          const result = await runModel(model.url, target)
          setResults((previous) => ({ ...previous, [model.id]: result }))
          setStatus((previous) => ({ ...previous, [model.id]: { pending: false } }))
        } catch (cause) {
          setStatus((previous) => ({
            ...previous,
            [model.id]: { pending: false, error: String(cause) },
          }))
        }
      }),
    )
  }, [])

  useEffect(() => {
    if (image && manifest) void runAll(image, manifest.models)
  }, [image, manifest, runAll])

  const showImage = async (source: string | File, name: string) => {
    setFileName(name)
    try {
      setImage(await loadImage(source))
    } catch (cause) {
      setFileName(`Failed to load image: ${String(cause)}`)
    }
  }

  return (
    <main className="app">
      <header className="app-header">
        <p className="eyebrow">YOLO26n · structured pruning</p>
        <h1>Unpruned vs pruned vs fine-tuned</h1>
        <p className="subtitle">
          One image, three models, detections drawn side by side. Inference runs entirely in your
          browser with ONNX Runtime Web.
        </p>
      </header>

      <section className="models" aria-label="Models">
        {manifestError && <p className="status error">{manifestError}</p>}
        {!manifest && !manifestError && <p className="status">Loading manifest…</p>}
        {manifest?.models.map((model) => <ModelCard key={model.id} model={model} />)}
      </section>

      <section className="image-section" aria-label="Image">
        <div className="upload-row">
          <Dropzone onFile={(file) => void showImage(file, file.name)} />
          <button
            type="button"
            className="sample-button"
            onClick={() => void showImage(`${import.meta.env.BASE_URL}sample.jpg`, 'bus.jpg (sample)')}
          >
            Try the sample image
          </button>
        </div>
        {fileName && <p className="status">{fileName}</p>}
      </section>

      {image && manifest && (
        <section className="results" aria-label="Detections">
          {manifest.models.map((model) => (
            <ResultPanel
              key={model.id}
              model={model}
              image={image}
              result={results[model.id]}
              pending={status[model.id]?.pending ?? false}
              error={status[model.id]?.error}
            />
          ))}
        </section>
      )}

      <footer className="app-footer">
        {manifest ? (
          <span>
            {manifest.models.length} models pinned to {manifest.repository} @{' '}
            <code>{manifest.revision.slice(0, 7)}</code>
          </span>
        ) : (
          <span>Manifest pending</span>
        )}
      </footer>
    </main>
  )
}
