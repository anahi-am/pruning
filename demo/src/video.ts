export const SAMPLE_FPS = 6
export const MAX_SECONDS = 10

export interface Sample {
  time: number
}

export function sampleTimes(duration: number, fps = SAMPLE_FPS, maxSeconds = MAX_SECONDS): number[] {
  const span = Number.isFinite(duration) && duration > 0 ? Math.min(duration, maxSeconds) : maxSeconds
  const step = 1 / fps
  const times: number[] = []
  for (let time = 0; time < span; time += step) {
    times.push(Number(time.toFixed(4)))
  }
  if (times.length === 0) times.push(0)
  return times
}

export function nearestSampleIndex(samples: Sample[], time: number): number {
  let best = 0
  let bestDistance = Infinity
  for (let index = 0; index < samples.length; index += 1) {
    const distance = Math.abs(samples[index].time - time)
    if (distance < bestDistance) {
      bestDistance = distance
      best = index
    }
  }
  return best
}

export function seekVideo(video: HTMLVideoElement, time: number): Promise<void> {
  if (Math.abs(video.currentTime - time) < 1e-3 && video.readyState >= 2) {
    return Promise.resolve()
  }
  return new Promise((resolve, reject) => {
    const settle = (fn: () => void) => {
      video.removeEventListener('seeked', onSeeked)
      video.removeEventListener('error', onError)
      clearTimeout(timer)
      fn()
    }
    const onSeeked = () => settle(resolve)
    const onError = () => settle(() => reject(new Error('Video seek failed')))
    const timer = setTimeout(() => settle(resolve), 2000)
    video.addEventListener('seeked', onSeeked, { once: true })
    video.addEventListener('error', onError, { once: true })
    try {
      video.currentTime = time
    } catch {
      settle(() => reject(new Error('Video seek failed')))
    }
  })
}
