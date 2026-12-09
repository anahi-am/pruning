import * as ort from 'onnxruntime-web/webgpu'
import { letterbox, MODEL_INPUT, type Letterbox } from './detection'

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

let probe: HTMLCanvasElement | null = null

function probeContext(): CanvasRenderingContext2D {
  probe ??= document.createElement('canvas')
  probe.width = MODEL_INPUT
  probe.height = MODEL_INPUT
  const context = probe.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('2D canvas context unavailable')
  return context
}

export interface FrameTensor {
  tensor: ort.Tensor
  box: Letterbox
}

export function frameToTensor(
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
): FrameTensor {
  const box = letterbox(sourceWidth, sourceHeight)
  const context = probeContext()
  context.fillStyle = '#727272'
  context.fillRect(0, 0, MODEL_INPUT, MODEL_INPUT)
  context.drawImage(source, box.padX, box.padY, box.width, box.height)
  const { data } = context.getImageData(0, 0, MODEL_INPUT, MODEL_INPUT)
  const plane = MODEL_INPUT * MODEL_INPUT
  const input = new Float32Array(3 * plane)
  for (let index = 0; index < plane; index += 1) {
    const offset = index * 4
    input[index] = data[offset] / 255
    input[plane + index] = data[offset + 1] / 255
    input[2 * plane + index] = data[offset + 2] / 255
  }
  const tensor = new ort.Tensor('float32', input, [1, 3, MODEL_INPUT, MODEL_INPUT])
  return { tensor, box }
}

export interface SessionRun {
  output: Float32Array
  ms: number
}

export async function runSession(
  session: ort.InferenceSession,
  tensor: ort.Tensor,
): Promise<SessionRun> {
  const feeds = { [session.inputNames[0]]: tensor }
  const started = performance.now()
  const outputs = await session.run(feeds)
  const ms = performance.now() - started
  const output = outputs[session.outputNames[0]].data as Float32Array
  return { output, ms }
}
