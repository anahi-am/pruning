import { createServer } from 'node:http'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { extname, join, normalize } from 'node:path'
import { chromium } from 'playwright-core'

const DIST = join(import.meta.dirname, '..', 'dist')
const EXPECTED = { Unpruned: 5, 'Pruned · untuned': 4, 'Pruned · fine-tuned': 5 }
const MIME = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
}

const server = createServer(async (request, response) => {
  try {
    const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname)
    const relative = pathname === '/' ? 'index.html' : pathname.replace(/^\//, '')
    const filePath = normalize(join(DIST, relative))
    if (!filePath.startsWith(DIST) || !existsSync(filePath)) {
      response.writeHead(404)
      response.end('not found')
      return
    }
    const data = await readFile(filePath)
    response.writeHead(200, {
      'content-type': MIME[extname(filePath)] ?? 'application/octet-stream',
      'access-control-allow-origin': '*',
    })
    response.end(data)
  } catch (cause) {
    response.writeHead(500)
    response.end(String(cause))
  }
})

await new Promise((resolve) => server.listen(0, resolve))
const port = server.address().port
console.log(`serving dist at http://localhost:${port}/`)

const browser = await chromium.launch({ channel: 'chrome', headless: true })
const page = await browser.newPage()
page.setDefaultTimeout(90_000)

const errors = []
page.on('console', (message) => {
  if (message.type() === 'error') {
    console.log(`[console.error] ${message.text()}`)
    errors.push(message.text())
  }
})
page.on('pageerror', (cause) => {
  console.log(`[pageerror] ${cause}`)
  errors.push(String(cause))
})
await page.addInitScript(() => {
  Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
})

try {
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'networkidle' })
  await page.getByRole('button', { name: /sample image/i }).click()

  const deadline = Date.now() + 90_000
  let state
  while (Date.now() < deadline) {
    state = await page.evaluate(() => ({
      rows: [...document.querySelectorAll('.result')].map((element) => {
        const badge = [...element.querySelectorAll('.badge')]
          .map((node) => node.textContent ?? '')
          .find((text) => /dets/.test(text))
        const match = badge?.match(/(\d+) dets/)
        return {
          title: element.querySelector('h3')?.textContent ?? '',
          badge: badge ?? '',
          count: match ? Number(match[1]) : null,
          error: element.querySelector('.result-error')?.textContent ?? '',
        }
      }),
      statuses: [...document.querySelectorAll('.status')].map((element) => element.textContent ?? ''),
    }))
    const settled = state.rows.length >= 3 && state.rows.every((row) => row.count !== null || row.error)
    if (settled) break
    await page.waitForTimeout(1000)
  }

  for (const row of state.rows) console.log(`${row.title}: ${row.badge}${row.error ? ` ERROR ${row.error}` : ''}`)
  const ok =
    state.rows.length === 3 &&
    state.rows.every((row) => !row.error && row.count === EXPECTED[row.title]) &&
    errors.length === 0
  console.log(ok ? 'PASS' : 'FAIL', JSON.stringify(state.rows.map((row) => row.count)), 'expected', JSON.stringify(EXPECTED))
  process.exitCode = ok ? 0 : 1
} finally {
  await browser.close()
  server.close()
}
