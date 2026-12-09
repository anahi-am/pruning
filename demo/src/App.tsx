import { useCallback, useEffect, useRef, useState } from 'react'
import { ControlsBar } from './components/ControlsBar'
import { InputCard } from './components/InputCard'
import { ResultCard } from './components/ResultCard'
import { loadManifest } from './data'
import type { Manifest } from './types'
import { usePruneLens } from './usePruneLens'

export default function App() {
  const [manifest, setManifest] = useState<Manifest | null>(null)
  const [manifestError, setManifestError] = useState<string | null>(null)
  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null)
  const [fileName, setFileName] = useState<string | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [videoReady, setVideoReady] = useState(false)
  const [runId, setRunId] = useState(0)
  const urlRef = useRef<string | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)

  const bindVideo = useCallback((node: HTMLVideoElement | null) => {
    videoRef.current = node
    setVideoEl(node)
  }, [])

  useEffect(() => {
    loadManifest()
      .then(setManifest)
      .catch((cause: unknown) => setManifestError(String(cause)))
  }, [])

  useEffect(
    () => () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    },
    [],
  )

  const onFile = (file: File) => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    const url = URL.createObjectURL(file)
    urlRef.current = url
    setFileError(null)
    setVideoReady(false)
    setVideoUrl(url)
    setFileName(file.name)
    setRunId((value) => value + 1)
  }

  const lens = usePruneLens(videoEl, manifest, videoReady, runId)
  const ready = lens.samples.length > 0
  const showResults = videoUrl !== null && manifest !== null

  return (
    <main className="app">
      <header className="surface hero">
        <h1>Prune Lens</h1>
        <p className="subtitle">YOLO26n before and after structured pruning and fine-tuning</p>
      </header>

      {manifestError && <p className="surface error-banner">{manifestError}</p>}

      <InputCard fileName={fileName} onFile={onFile} onError={setFileError} />
      {fileError && <p className="error-text">{fileError}</p>}

      {videoUrl && (
        <video
          ref={bindVideo}
          className="source-video"
          src={videoUrl}
          muted
          playsInline
          preload="auto"
          onLoadedData={() => setVideoReady(true)}
          onError={() => setFileError('Could not load this video')}
        />
      )}

      {showResults && manifest && (
        <>
          <ControlsBar
            video={videoEl}
            ready={ready}
            conf={lens.conf}
            onConf={lens.setConf}
            iou={lens.iou}
            onIou={lens.setIou}
            showDiff={lens.showDiff}
            onShowDiff={lens.setShowDiff}
            onSeek={(time) => {
              const video = videoRef.current
              if (video) video.currentTime = time
            }}
          />
          <section className="results" aria-label="Results">
            <div className="results-head">
              <h2>Results</h2>
              <p>Three models, same frames.</p>
            </div>
            {manifest.models.map((model) => (
              <ResultCard
                key={model.id}
                model={model}
                video={videoEl}
                samples={lens.samples}
                conf={lens.conf}
                iou={lens.iou}
                status={lens.status[model.id] ?? 'waiting'}
                error={lens.errors[model.id]}
                progress={lens.progress}
                stats={lens.stats[model.id]}
                showDiff={lens.showDiff}
              />
            ))}
          </section>
        </>
      )}
    </main>
  )
}
