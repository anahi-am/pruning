export const MODEL_INPUT = 640
export const NUM_CLASSES = 80
export const DEFAULT_CONF = 0.25
export const DEFAULT_IOU = 0.45
export const CANDIDATE_FLOOR = 0.02

export interface Letterbox {
  ratio: number
  padX: number
  padY: number
  width: number
  height: number
}

export interface Detection {
  x1: number
  y1: number
  x2: number
  y2: number
  score: number
  classId: number
}

export function letterbox(sourceWidth: number, sourceHeight: number, size = MODEL_INPUT): Letterbox {
  const ratio = Math.min(size / sourceWidth, size / sourceHeight)
  const width = Math.round(sourceWidth * ratio)
  const height = Math.round(sourceHeight * ratio)
  return {
    ratio,
    width,
    height,
    padX: Math.round((size - width) / 2),
    padY: Math.round((size - height) / 2),
  }
}

export function boxIou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x1, b.x1)
  const y1 = Math.max(a.y1, b.y1)
  const x2 = Math.min(a.x2, b.x2)
  const y2 = Math.min(a.y2, b.y2)
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection
  return intersection / (union || 1e-9)
}

export function nms(detections: Detection[], threshold: number): Detection[] {
  const kept: Detection[] = []
  const byClass = new Map<number, Detection[]>()
  for (const detection of detections) {
    const list = byClass.get(detection.classId) ?? []
    list.push(detection)
    byClass.set(detection.classId, list)
  }
  for (const list of byClass.values()) {
    list.sort((a, b) => b.score - a.score)
    while (list.length > 0) {
      const best = list.shift() as Detection
      kept.push(best)
      for (let i = list.length - 1; i >= 0; i -= 1) {
        if (boxIou(best, list[i]) > threshold) list.splice(i, 1)
      }
    }
  }
  return kept.sort((a, b) => b.score - a.score)
}

export function decodeCandidates(
  output: Float32Array,
  box: Letterbox,
  floor = CANDIDATE_FLOOR,
): Detection[] {
  const stride = output.length / (4 + NUM_CLASSES)
  const candidates: Detection[] = []
  for (let anchor = 0; anchor < stride; anchor += 1) {
    let score = -Infinity
    let classId = -1
    for (let cls = 0; cls < NUM_CLASSES; cls += 1) {
      const candidate = output[(4 + cls) * stride + anchor]
      if (candidate > score) {
        score = candidate
        classId = cls
      }
    }
    if (score < floor) continue
    const cx = output[anchor]
    const cy = output[stride + anchor]
    const w = output[2 * stride + anchor]
    const h = output[3 * stride + anchor]
    candidates.push({
      x1: (cx - w / 2 - box.padX) / box.ratio,
      y1: (cy - h / 2 - box.padY) / box.ratio,
      x2: (cx + w / 2 - box.padX) / box.ratio,
      y2: (cy + h / 2 - box.padY) / box.ratio,
      score,
      classId,
    })
  }
  return candidates
}

export function applyDetections(
  candidates: Detection[],
  conf = DEFAULT_CONF,
  iouThreshold = DEFAULT_IOU,
): Detection[] {
  return nms(
    candidates.filter((detection) => detection.score >= conf),
    iouThreshold,
  )
}

export function decodeOutput(
  output: Float32Array,
  box: Letterbox,
  conf = DEFAULT_CONF,
  iouThreshold = DEFAULT_IOU,
): Detection[] {
  return applyDetections(decodeCandidates(output, box, conf), conf, iouThreshold)
}
