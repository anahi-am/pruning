import { cp, mkdir, readdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const source = join(here, '..', 'node_modules', 'onnxruntime-web', 'dist')
const target = join(here, '..', 'public', 'ort')

await mkdir(target, { recursive: true })
const files = await readdir(source)
const assets = files.filter((file) => file.endsWith('.wasm') || file.endsWith('.mjs'))
await Promise.all(assets.map((file) => cp(join(source, file), join(target, file))))
console.log(`copied ${assets.length} onnxruntime-web assets to public/ort`)
