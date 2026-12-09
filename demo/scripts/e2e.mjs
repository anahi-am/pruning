import { createServer } from 'node:http'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { extname, join, normalize } from 'node:path'
import { chromium } from 'playwright-core'

const DIST = join(import.meta.dirname, '..', 'dist')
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
page.setDefaultTimeout(30_000)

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

const checks = []
const check = (name, ok) => {
  checks.push({ name, ok })
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}`)
}

try {
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'networkidle' })

  check('title is Prune Lens', (await page.locator('h1').innerText()) === 'Prune Lens')
  check(
    'subtitle mentions pruning',
    /structured pruning and fine-tuning/.test(await page.locator('.subtitle').innerText()),
  )
  check(
    'drop area invites a video',
    await page.getByText('Drop a video or browse files').isVisible(),
  )
  check('upload button present', await page.getByRole('button', { name: 'Upload video' }).isVisible())
  check(
    'constraint text present',
    await page.getByText('Video stays on your device', { exact: false }).isVisible(),
  )
  check('no manifest error banner', (await page.locator('.error-banner').count()) === 0)
  check('results hidden before upload', (await page.locator('.results').count()) === 0)
  check('no console errors', errors.length === 0)

  const ok = checks.every((entry) => entry.ok)
  console.log(ok ? 'PASS suite' : 'FAIL suite')
  process.exitCode = ok ? 0 : 1
} finally {
  await browser.close()
  server.close()
}
