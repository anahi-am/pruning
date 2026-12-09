import { useEffect, useRef, useState } from 'react'
import { MAX_SECONDS } from '../video'

interface ControlsBarProps {
  video: HTMLVideoElement | null
  ready: boolean
  conf: number
  onConf: (value: number) => void
  iou: number
  onIou: (value: number) => void
  showDiff: boolean
  onShowDiff: (value: boolean) => void
  onSeek: (time: number) => void
}

function formatTime(value: number): string {
  return `${value.toFixed(1)}s`
}

export function ControlsBar({
  video,
  ready,
  conf,
  onConf,
  iou,
  onIou,
  showDiff,
  onShowDiff,
  onSeek,
}: ControlsBarProps) {
  const scrubRef = useRef<HTMLInputElement>(null)
  const timeRef = useRef<HTMLSpanElement>(null)
  const scrubbingRef = useRef(false)
  const [playing, setPlaying] = useState(false)
  const [duration, setDuration] = useState(0)

  useEffect(() => {
    if (!video) return
    const syncDuration = () => {
      setDuration(Number.isFinite(video.duration) ? Math.min(video.duration, MAX_SECONDS) : 0)
    }
    const onPlay = () => setPlaying(true)
    const onPause = () => setPlaying(false)
    const onEnded = () => setPlaying(false)
    syncDuration()
    video.addEventListener('loadedmetadata', syncDuration)
    video.addEventListener('play', onPlay)
    video.addEventListener('pause', onPause)
    video.addEventListener('ended', onEnded)
    return () => {
      video.removeEventListener('loadedmetadata', syncDuration)
      video.removeEventListener('play', onPlay)
      video.removeEventListener('pause', onPause)
      video.removeEventListener('ended', onEnded)
    }
  }, [video])

  useEffect(() => {
    let raf = 0
    const loop = () => {
      raf = requestAnimationFrame(loop)
      if (!video) return
      const time = video.currentTime
      if (!scrubbingRef.current && scrubRef.current && Number.isFinite(time)) {
        scrubRef.current.value = String(Math.min(time, MAX_SECONDS))
      }
      if (timeRef.current) timeRef.current.textContent = formatTime(time)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [video])

  const toggle = () => {
    if (!video || !ready) return
    if (video.paused) void video.play().catch(() => undefined)
    else video.pause()
  }

  return (
    <section className="surface controls" aria-label="Playback and detection controls">
      <div className="control">
        <label htmlFor="confidence">Confidence</label>
        <input
          id="confidence"
          type="range"
          min={0.05}
          max={0.9}
          step={0.01}
          value={conf}
          disabled={!ready}
          onChange={(event) => onConf(Number(event.target.value))}
        />
        <span className="control-value">{conf.toFixed(2)}</span>
      </div>
      <div className="control">
        <label htmlFor="iou">IoU</label>
        <input
          id="iou"
          type="range"
          min={0.1}
          max={0.9}
          step={0.01}
          value={iou}
          disabled={!ready}
          onChange={(event) => onIou(Number(event.target.value))}
        />
        <span className="control-value">{iou.toFixed(2)}</span>
      </div>
      <label className="toggle">
        <input
          type="checkbox"
          checked={showDiff}
          disabled={!ready}
          onChange={(event) => onShowDiff(event.target.checked)}
        />
        <span>Show differences</span>
      </label>
      <button type="button" className="play" onClick={toggle} disabled={!ready}>
        {playing ? 'Pause' : 'Play'}
      </button>
      <div className="scrub">
        <input
          ref={scrubRef}
          type="range"
          min={0}
          max={duration || MAX_SECONDS}
          step={0.01}
          defaultValue={0}
          disabled={!ready}
          onPointerDown={() => {
            scrubbingRef.current = true
          }}
          onPointerUp={() => {
            scrubbingRef.current = false
          }}
          onChange={(event) => {
            onSeek(Number(event.target.value))
          }}
        />
        <span className="control-value" ref={timeRef}>
          0.0s
        </span>
      </div>
    </section>
  )
}
