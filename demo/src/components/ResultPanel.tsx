import { useEffect, useRef } from 'react'
import { COCO_CLASSES } from '../cocoClasses'
import type { InferenceResult } from '../inference'
import type { ModelInfo } from '../types'

const PALETTE = ['#6ea8fe', '#ffb454', '#7ee787', '#ff7b72', '#d2a8ff', '#79c0ff', '#ffa657', '#56d364']

interface ResultPanelProps {
  model: ModelInfo
  image: HTMLImageElement
  result?: InferenceResult
  pending: boolean
  error?: string
}

export function ResultPanel({ model, image, result, pending, error }: ResultPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !result) return
    canvas.width = image.naturalWidth
    canvas.height = image.naturalHeight
    const context = canvas.getContext('2d')
    if (!context) return
    context.drawImage(image, 0, 0)
    const scale = Math.max(2, image.naturalWidth / 320)
    const fontSize = Math.max(12, scale * 5)
    context.lineWidth = scale
    context.font = `${fontSize}px ui-monospace, monospace`
    context.textBaseline = 'top'
    for (const detection of result.detections) {
      const color = PALETTE[detection.classId % PALETTE.length]
      context.strokeStyle = color
      context.strokeRect(
        detection.x1,
        detection.y1,
        detection.x2 - detection.x1,
        detection.y2 - detection.y1,
      )
      const label = `${COCO_CLASSES[detection.classId]} ${detection.score.toFixed(2)}`
      const pad = scale * 1.5
      const textWidth = context.measureText(label).width
      const labelY = Math.max(0, detection.y1 - fontSize - pad * 2)
      context.fillStyle = color
      context.fillRect(detection.x1, labelY, textWidth + pad * 2, fontSize + pad)
      context.fillStyle = '#0b0d12'
      context.fillText(label, detection.x1 + pad, labelY + pad / 2)
    }
  }, [image, result])

  return (
    <article className="result">
      <header className="result-head">
        <h3>{model.label}</h3>
        {pending && <span className="badge">running…</span>}
        {error && <span className="badge danger">error</span>}
        {result && (
          <span className="badge">
            {result.detections.length} dets · {result.ms.toFixed(0)} ms
          </span>
        )}
      </header>
      <div className="result-canvas">
        <canvas ref={canvasRef} />
        {!result && !pending && !error && <span className="placeholder">No result yet</span>}
        {!result && pending && <span className="placeholder">Loading model…</span>}
      </div>
      {error && <p className="result-error">{error}</p>}
    </article>
  )
}
