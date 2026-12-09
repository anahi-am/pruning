import { COCO_CLASSES } from './cocoClasses'
import type { Detection } from './detection'

const PALETTE = ['#5b7cfa', '#f2a33c', '#2f9e63', '#d6534e', '#8a63d2', '#3a92c9', '#c9772e', '#3f8d6b']

export function drawFrame(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  detections: Detection[],
): void {
  const width = video.videoWidth
  const height = video.videoHeight
  if (width === 0 || height === 0) return
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  const context = canvas.getContext('2d')
  if (!context) return
  context.drawImage(video, 0, 0, width, height)
  const scale = Math.max(1.5, width / 480)
  const fontSize = Math.round(scale * 7)
  context.lineWidth = Math.max(1.5, scale * 0.9)
  context.font = `600 ${fontSize}px 'DM Sans', system-ui, sans-serif`
  context.textBaseline = 'top'
  for (const detection of detections) {
    const color = PALETTE[detection.classId % PALETTE.length]
    context.strokeStyle = color
    context.strokeRect(detection.x1, detection.y1, detection.x2 - detection.x1, detection.y2 - detection.y1)
    const label = `${COCO_CLASSES[detection.classId] ?? detection.classId} ${detection.score.toFixed(2)}`
    const padX = fontSize * 0.4
    const padY = fontSize * 0.2
    const textWidth = context.measureText(label).width
    const labelY = Math.max(0, detection.y1 - fontSize - padY * 2)
    context.fillStyle = color
    context.fillRect(detection.x1, labelY, textWidth + padX * 2, fontSize + padY * 2)
    context.fillStyle = '#ffffff'
    context.fillText(label, detection.x1 + padX, labelY + padY)
  }
}
