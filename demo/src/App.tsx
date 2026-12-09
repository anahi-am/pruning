import { useEffect, useState } from 'react'
import { Dropzone } from './components/Dropzone'
import { ModelCard } from './components/ModelCard'
import { loadManifest } from './data'
import type { Manifest } from './types'

interface Preview {
  url: string
  name: string
}

export default function App() {
  const [manifest, setManifest] = useState<Manifest | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [preview, setPreview] = useState<Preview | null>(null)

  useEffect(() => {
    loadManifest().then(setManifest).catch((cause: unknown) => setError(String(cause)))
  }, [])

  const handleFile = (file: File) => {
    setPreview((previous) => {
      if (previous) URL.revokeObjectURL(previous.url)
      return { url: URL.createObjectURL(file), name: file.name }
    })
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
        {error && <p className="status error">{error}</p>}
        {!manifest && !error && <p className="status">Loading manifest…</p>}
        {manifest?.models.map((model) => <ModelCard key={model.id} model={model} />)}
      </section>

      <section className="image-section" aria-label="Image">
        <Dropzone onFile={handleFile} />
        {preview && (
          <figure className="preview">
            <img src={preview.url} alt={preview.name} />
            <figcaption>{preview.name}</figcaption>
          </figure>
        )}
      </section>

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
