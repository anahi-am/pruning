import type { ModelInfo } from '../types'

export function ModelCard({ model }: { model: ModelInfo }) {
  const sizeMb = (model.sizeBytes / 1e6).toFixed(1)
  return (
    <article className="card">
      <h3>{model.label}</h3>
      <dl className="stats">
        <div>
          <dt>Params</dt>
          <dd>{model.params.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Fused</dt>
          <dd>{model.fusedParams.toLocaleString()}</dd>
        </div>
        <div>
          <dt>GFLOPs</dt>
          <dd>{model.gflops.toFixed(1)}</dd>
        </div>
        <div>
          <dt>Size</dt>
          <dd>{sizeMb} MB</dd>
        </div>
      </dl>
    </article>
  )
}
