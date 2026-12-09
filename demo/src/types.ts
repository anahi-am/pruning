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
