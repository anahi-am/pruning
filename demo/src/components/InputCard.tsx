import { useCallback, useRef, useState } from 'react'

interface InputCardProps {
  fileName: string | null
  onFile: (file: File) => void
  onError: (message: string) => void
}

export function InputCard({ fileName, onFile, onError }: InputCardProps) {
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleFiles = useCallback(
    (files: FileList | null) => {
      const file = files?.[0]
      if (!file) return
      if (!file.type.startsWith('video/')) {
        onError('Choose a video file')
        return
      }
      onFile(file)
    },
    [onFile, onError],
  )

  return (
    <section className="surface input-card" aria-label="Video input">
      <div
        className={dragging ? 'drop-area dragging' : 'drop-area'}
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDragging(false)
          handleFiles(event.dataTransfer.files)
        }}
      >
        <span className="drop-title">Drop a video or browse files</span>
        <button
          type="button"
          className="upload-button"
          onClick={(event) => {
            event.stopPropagation()
            inputRef.current?.click()
          }}
        >
          Upload video
        </button>
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          hidden
          onChange={(event) => handleFiles(event.target.files)}
        />
      </div>
      <p className="constraint">Video stays on your device. Inference runs locally in your browser</p>
      {fileName && <p className="file-name">{fileName}</p>}
    </section>
  )
}
