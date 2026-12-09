import { applyDetections, boxIou, DEFAULT_CONF, DEFAULT_IOU, type Detection } from './detection'

export const BASELINE_ID = 'unpruned'
export const PERSON_CLASS = 0
export const MATCH_IOU = 0.5

export interface FrameSample {
  time: number
  candidates: Record<string, Detection[]>
  ms: Record<string, number>
}

export interface ModelStats {
  detections: number
  people: number
  minPersonConf: number | null
  maxPersonConf: number | null
  msPerFrame: number
  fps: number
  missed: number
  extra: number
}

interface Accumulator {
  detections: number
  people: number
  minPersonConf: number | null
  maxPersonConf: number | null
  msTotal: number
  frames: number
  missed: number
  extra: number
}

function match(model: Detection[], baseline: Detection[]): { missed: number; extra: number } {
  const used = new Array<boolean>(baseline.length).fill(false)
  let matched = 0
  for (const detection of model) {
    let best = -1
    let bestIou = MATCH_IOU
    for (let index = 0; index < baseline.length; index += 1) {
      if (used[index] || baseline[index].classId !== detection.classId) continue
      const iou = boxIou(detection, baseline[index])
      if (iou >= bestIou) {
        bestIou = iou
        best = index
      }
    }
    if (best >= 0) {
      used[best] = true
      matched += 1
    }
  }
  return { missed: baseline.length - matched, extra: model.length - matched }
}

export function computeStats(
  samples: FrameSample[],
  modelIds: string[],
  conf = DEFAULT_CONF,
  iou = DEFAULT_IOU,
  showDiff = true,
): Record<string, ModelStats> {
  const accumulators: Record<string, Accumulator> = {}
  for (const id of modelIds) {
    accumulators[id] = {
      detections: 0,
      people: 0,
      minPersonConf: null,
      maxPersonConf: null,
      msTotal: 0,
      frames: 0,
      missed: 0,
      extra: 0,
    }
  }
  for (const sample of samples) {
    const perModel: Record<string, Detection[]> = {}
    for (const id of modelIds) {
      perModel[id] = applyDetections(sample.candidates[id] ?? [], conf, iou)
    }
    const baseline = perModel[BASELINE_ID] ?? []
    for (const id of modelIds) {
      const accumulator = accumulators[id]
      const detections = perModel[id]
      accumulator.detections += detections.length
      for (const detection of detections) {
        if (detection.classId === PERSON_CLASS) {
          accumulator.people += 1
          accumulator.minPersonConf =
            accumulator.minPersonConf === null
              ? detection.score
              : Math.min(accumulator.minPersonConf, detection.score)
          accumulator.maxPersonConf =
            accumulator.maxPersonConf === null
              ? detection.score
              : Math.max(accumulator.maxPersonConf, detection.score)
        }
      }
      accumulator.msTotal += sample.ms[id] ?? 0
      accumulator.frames += 1
      if (showDiff) {
        const { missed, extra } = match(detections, baseline)
        accumulator.missed += missed
        accumulator.extra += extra
      }
    }
  }
  const stats: Record<string, ModelStats> = {}
  for (const id of modelIds) {
    const accumulator = accumulators[id]
    const msPerFrame = accumulator.frames > 0 ? accumulator.msTotal / accumulator.frames : 0
    stats[id] = {
      detections: accumulator.detections,
      people: accumulator.people,
      minPersonConf: accumulator.minPersonConf,
      maxPersonConf: accumulator.maxPersonConf,
      msPerFrame,
      fps: msPerFrame > 0 ? 1000 / msPerFrame : 0,
      missed: accumulator.missed,
      extra: accumulator.extra,
    }
  }
  return stats
}
