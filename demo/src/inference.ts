import * as ort from 'onnxruntime-web/webgpu'
import {
  DEFAULT_CONF,
  DEFAULT_IOU,
  decodeOutput,
  letterbox,
  MODEL_INPUT,
  type Detection,
} from './detection'

ort.env.wasm.wasmPaths = new URL('ort/', new URL(import.meta.env.BASE_URL, document.baseURI)).href

const executionProviders: string[] =
  typeof navigator !== 'undefined' && 'gpu' in navigator ? ['webgpu', 'wasm'] : ['wasm']

const sessions = new Map<string, Promise<ort.InferenceSession>>()

async function createSession(url: string): Promise<ort.InferenceSession> {
  const options = { executionProviders, graphOptimizationLevel: 'all' as const }
  try {
    return await ort.InferenceSession.create(url, options)
  } catch {
    return await ort.InferenceSession.create(url, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    })
  }
}

export function getSession(url: string): Promise<ort.InferenceSession> {
  let session = sessions.get(url)
  if (!session) {
    session = createSession(url)
    sessions.set(url, session)
  }
  return session
}

function buildInput(image: HTMLImageElement): Float32Array {
  const box = letterbox(image.naturalWidth, image.naturalHeight)
  const canvas = document.createElement('canvas')
  canvas.width = MODEL_INPUT
  canvas.height = MODEL_INPUT
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('2D canvas context unavailable')
  context.fillStyle = '#727272'
  context.fillRect(0, 0, MODEL_INPUT, MODEL_INPUT)
  context.drawImage(image, box.padX, box.padY, box.width, box.height)
  const { data } = context.getImageData(0, 0, MODEL_INPUT, MODEL_INPUT)
  const plane = MODEL_INPUT * MODEL_INPUT
  const tensor = new Float32Array(3 * plane)
  for (let index = 0; index < plane; index += 1) {
    const offset = index * 4
    tensor[index] = data[offset] / 255
    tensor[plane + index] = data[offset + 1] / 255
    tensor[2 * plane + index] = data[offset + 2] / 255
  }
  return tensor
}

export interface InferenceResult {
  detections: Detection[]
  ms: number
  provider: string
}

export async function runModel(
  url: string,
  image: HTMLImageElement,
  options: { conf?: number; iou?: number } = {},
): Promise<InferenceResult> {
  const session = await getSession(url)
  const box = letterbox(image.naturalWidth, image.naturalHeight)
  const input = buildInput(image)
  const feeds = {
    [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, MODEL_INPUT, MODEL_INPUT]),
  }
  const started = performance.now()
  const outputs = await session.run(feeds)
  const ms = performance.now() - started
  const raw = outputs[session.outputNames[0]].data as Float32Array
  const detections = decodeOutput(raw, box, options.conf ?? DEFAULT_CONF, options.iou ?? DEFAULT_IOU)
  const provider = (session as unknown as { executionProvider?: string }).executionProvider ?? 'unknown'
  return { detections, ms, provider }
}

export function loadImage(source: string | File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const objectUrl = typeof source === 'string' ? null : URL.createObjectURL(source)
    const image = new Image()
    image.crossOrigin = 'anonymous'
    image.onload = () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl)
      resolve(image)
    }
    image.onerror = () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl)
      reject(new Error('Failed to load image'))
    }
    image.src = objectUrl ?? (source as string)
  })
}
