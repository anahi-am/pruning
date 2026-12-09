import { useEffect, useMemo, useRef, useState } from 'react'
import { CANDIDATE_FLOOR, decodeCandidates, DEFAULT_CONF, DEFAULT_IOU, type Detection } from './detection'
import { frameToTensor, getSession, runSession } from './inference'
import { computeStats, type FrameSample, type ModelStats } from './stats'
import { sampleTimes, seekVideo } from './video'
import type { Manifest, ModelStatus } from './types'

export interface PruneLens {
  status: Record<string, ModelStatus>
  errors: Record<string, string>
  progress: number
  samples: FrameSample[]
  conf: number
  setConf: (value: number) => void
  iou: number
  setIou: (value: number) => void
  showDiff: boolean
  setShowDiff: (value: boolean) => void
  stats: Record<string, ModelStats>
}

export function usePruneLens(
  video: HTMLVideoElement | null,
  manifest: Manifest | null,
  videoReady: boolean,
  runId: number,
): PruneLens {
  const [status, setStatus] = useState<Record<string, ModelStatus>>({})
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [progress, setProgress] = useState(0)
  const [samples, setSamples] = useState<FrameSample[]>([])
  const [conf, setConf] = useState(DEFAULT_CONF)
  const [iou, setIou] = useState(DEFAULT_IOU)
  const [showDiff, setShowDiff] = useState(true)
  const tokenRef = useRef(0)

  useEffect(() => {
    if (!video || !manifest || !videoReady) return
    const models = manifest.models
    const token = (tokenRef.current += 1)

    setSamples([])
    setProgress(0)
    setErrors({})
    setStatus(Object.fromEntries(models.map((model) => [model.id, 'waiting' as ModelStatus])))

    void (async () => {
      const settled = await Promise.allSettled(models.map((model) => getSession(model.url)))
      if (token !== tokenRef.current) return

      const sessions = settled.map((result) => (result.status === 'fulfilled' ? result.value : null))
      const sessionErrors: Record<string, string> = {}
      settled.forEach((result, index) => {
        if (result.status === 'rejected') sessionErrors[models[index].id] = String(result.reason)
      })
      if (Object.keys(sessionErrors).length > 0) setErrors((previous) => ({ ...previous, ...sessionErrors }))
      setStatus(
        Object.fromEntries(
          models.map((model) => [
            model.id,
            sessionErrors[model.id] ? ('error' as ModelStatus) : ('processing' as ModelStatus),
          ]),
        ),
      )

      const times = sampleTimes(video.duration)
      const collected: FrameSample[] = []
      for (let frame = 0; frame < times.length; frame += 1) {
        if (token !== tokenRef.current) return
        try {
          await seekVideo(video, times[frame])
        } catch {
          continue
        }
        if (video.videoWidth === 0 || video.videoHeight === 0) continue
        const { tensor, box } = frameToTensor(video, video.videoWidth, video.videoHeight)
        const candidates: Record<string, Detection[]> = {}
        const ms: Record<string, number> = {}
        for (let index = 0; index < models.length; index += 1) {
          const session = sessions[index]
          const model = models[index]
          if (!session) {
            candidates[model.id] = []
            ms[model.id] = 0
            continue
          }
          try {
            const run = await runSession(session, tensor)
            candidates[model.id] = decodeCandidates(run.output, box, CANDIDATE_FLOOR)
            ms[model.id] = run.ms
          } catch (cause) {
            candidates[model.id] = []
            ms[model.id] = 0
            setErrors((previous) => ({ ...previous, [model.id]: String(cause) }))
            setStatus((previous) => ({ ...previous, [model.id]: 'error' }))
          }
        }
        collected.push({ time: times[frame], candidates, ms })
        setSamples([...collected])
        setProgress((frame + 1) / times.length)
      }
      if (token !== tokenRef.current) return
      setStatus((previous) =>
        Object.fromEntries(
          models.map((model) => [
            model.id,
            previous[model.id] === 'error' ? ('error' as ModelStatus) : ('done' as ModelStatus),
          ]),
        ),
      )
      if (video.readyState > 0) video.currentTime = 0
    })()

    return () => {
      tokenRef.current += 1
    }
  }, [video, manifest, videoReady, runId])

  const stats = useMemo(() => {
    if (!manifest || samples.length === 0) return {}
    return computeStats(
      samples,
      manifest.models.map((model) => model.id),
      conf,
      iou,
      showDiff,
    )
  }, [manifest, samples, conf, iou, showDiff])

  return {
    status,
    errors,
    progress,
    samples,
    conf,
    setConf,
    iou,
    setIou,
    showDiff,
    setShowDiff,
    stats,
  }
}
