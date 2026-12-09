export interface ModelInfo {
  id: string
  label: string
  url: string
  params: number
  fusedParams: number
  gflops: number
  sizeBytes: number
}

export interface Manifest {
  repository: string
  revision: string
  models: ModelInfo[]
}

export type ModelStatus = 'waiting' | 'processing' | 'done' | 'error'

export const DISPLAY_NAMES: Record<string, string> = {
  unpruned: 'YOLO26n',
  'pruned-untuned': 'YOLO26n-Pruned',
  'pruned-finetuned': 'YOLO26n-Pruned-Fine-Tuned',
}

export function displayName(model: ModelInfo): string {
  return DISPLAY_NAMES[model.id] ?? model.label
}
