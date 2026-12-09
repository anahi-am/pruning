import type { Manifest } from './types'

export async function loadManifest(): Promise<Manifest> {
  const response = await fetch(`${import.meta.env.BASE_URL}models/models.json`)
  if (!response.ok) {
    throw new Error(`Failed to load model manifest (${response.status})`)
  }
  return (await response.json()) as Manifest
}
