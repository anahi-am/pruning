import { useEffect, useRef } from 'react'
import { applyDetections } from '../detection'
import { drawFrame } from '../draw'
import type { FrameSample, ModelStats } from '../stats'
import { displayName, type ModelInfo, type ModelStatus } from '../types'
import { nearestSampleIndex } from '../video'

interface ResultCardProps {
  model: ModelInfo
  video: HTMLVideoElement | null
  samples: FrameSample[]
  conf: number
  iou: number
  status: ModelStatus
  error?: string
  progress: number
  stats?: ModelStats
  showDiff: boolean
}

const STATUS_LABEL: Record<ModelStatus, string> = {
  waiting: 'Waiting',
  processing: 'Processing',
  done: 'Done',
  error: 'Error',
}

function formatParams(model: ModelInfo): string {
  return `${(model.params / 1e6).toFixed(2)}M params`
}

function formatConfidence(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : value.toFixed(2)
}

function formatMs(value: number | undefined): string {
  return value === undefined || value <= 0 ? '—' : value.toFixed(0)
}

function Stat({ label, value, wide = false }: { label: string; value: string; wide?: boolean }) {
  return (
    <div className={wide ? 'stat stat-wide' : 'stat'}>
      <dt>{label}</dt>
      <dd className="stat-value">{value}</dd>
    </div>
  )
}

export function ResultCard({
  model,
  video,
  samples,
  conf,
  iou,
  status,
  error,
  progress,
  stats,
  showDiff,
}: ResultCardProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    let raf = 0
    const loop = () => {
      raf = requestAnimationFrame(loop)
      const canvas = canvasRef.current
      if (!canvas || !video || video.readyState < 2 || samples.length === 0) return
      const index = nearestSampleIndex(samples, video.currentTime)
      const candidates = samples[index].candidates[model.id] ?? []
      drawFrame(canvas, video, applyDetections(candidates, conf, iou))
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [video, samples, conf, iou, model.id])

  const fill = status === 'done' ? 1 : status === 'processing' ? progress : 0
  const placeholder =
    status === 'error'
      ? 'Inference failed'
      : status === 'waiting'
        ? 'Loading model'
        : 'Processing frames'

  return (
    <article className="surface result-card">
      <header className="result-head">
        <div>
          <h3>{displayName(model)}</h3>
          <p className="descriptor">
            {formatParams(model)} · {model.gflops.toFixed(1)} GFLOPs
          </p>
        </div>
        <span className={`pill pill-${status}`}>{STATUS_LABEL[status]}</span>
      </header>
      <div className="result-body">
        <dl className="result-stats">
          <Stat label="Detections" value={stats ? String(stats.detections) : '—'} />
          <Stat label="People" value={stats ? String(stats.people) : '—'} />
          <Stat label="Lowest person conf" value={formatConfidence(stats?.minPersonConf)} />
          <Stat label="Highest person conf" value={formatConfidence(stats?.maxPersonConf)} />
          <Stat label="Ms per frame" value={formatMs(stats?.msPerFrame)} />
          <Stat label="FPS" value={stats && stats.fps > 0 ? stats.fps.toFixed(1) : '—'} />
          {showDiff && (
            <Stat
              label="Difference vs YOLO26n"
              value={stats ? `${stats.missed} missed, ${stats.extra} extra` : '—'}
              wide
            />
          )}
        </dl>
        <div className="result-frame">
          <canvas ref={canvasRef} />
          {samples.length === 0 && <span className="frame-placeholder">{placeholder}</span>}
        </div>
      </div>
      {error && <p className="result-error">{error}</p>}
      <div className="progress-track" aria-hidden="true">
        <div className="progress-fill" style={{ width: `${Math.round(fill * 100)}%` }} />
      </div>
    </article>
  )
}
