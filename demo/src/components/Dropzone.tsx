import { useCallback, useState } from 'react'

export function Dropzone({ onFile }: { onFile: (file: File) => void }) {
  const [dragging, setDragging] = useState(false)

  const handleFiles = useCallback(
    (files: FileList | null) => {
      const file = files?.[0]
      if (file?.type.startsWith('image/')) onFile(file)
    },
    [onFile],
  )

  return (
    <label
      className={dragging ? 'dropzone dragging' : 'dropzone'}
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
      <input
        type="file"
        accept="image/*"
        hidden
        onChange={(event) => handleFiles(event.target.files)}
      />
      <span className="dropzone-title">Drop an image or click to choose</span>
      <span className="dropzone-hint">PNG or JPG · runs locally in your browser</span>
    </label>
  )
}
