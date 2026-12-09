import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { decodeOutput, letterbox, type Detection } from '../src/detection'

const FIXTURES = join(import.meta.dir, '..', 'export', 'fixtures')
const IDS = ['unpruned', 'pruned-untuned', 'pruned-finetuned']

interface Meta {
  origW: number
  origH: number
  ratio: number
  width: number
  height: number
  padX: number
  padY: number
  detections: Detection[]
}

function iou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x1, b.x1)
  const y1 = Math.max(a.y1, b.y1)
  const x2 = Math.min(a.x2, b.x2)
  const y2 = Math.min(a.y2, b.y2)
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
  return inter / (union || 1e-9)
}

let failed = false

for (const id of IDS) {
  const meta = JSON.parse(readFileSync(join(FIXTURES, `${id}.json`), 'utf8')) as Meta
  const buffer = readFileSync(join(FIXTURES, `${id}.f32`))
  const raw = new Float32Array(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength))

  const box = letterbox(meta.origW, meta.origH)
  const boxOk =
    Math.abs(box.ratio - meta.ratio) < 1e-9 &&
    box.padX === meta.padX &&
    box.padY === meta.padY &&
    box.width === meta.width &&
    box.height === meta.height

  const produced = decodeOutput(raw, box)
  const matchedIous = meta.detections.map((expected) => {
    const sameClass = produced.filter((detection) => detection.classId === expected.classId)
    return sameClass.length === 0
      ? 0
      : Math.max(...sameClass.map((detection) => iou(detection, expected)))
  })
  const minIou = matchedIous.length === 0 ? 1 : Math.min(...matchedIous)
  const countOk = produced.length === meta.detections.length
  const pass = boxOk && countOk && minIou > 0.99

  console.log(
    `${pass ? 'PASS' : 'FAIL'} ${id}: letterbox=${boxOk} count=${produced.length}/${meta.detections.length} minIoU=${minIou.toFixed(4)}`,
  )
  if (!pass) failed = true
}

if (failed) {
  console.error('decode check failed')
  process.exit(1)
}
console.log('decode check passed: TS pipeline matches Python ground truth')
