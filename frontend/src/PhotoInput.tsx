import { useEffect, useRef, useState, type DragEvent } from 'react'
import { CheckCircle, FileImage, ImagePlus, RotateCw, Trash2, Upload } from 'lucide-react'
import { ACCEPTED_IMAGE_TYPES } from './api'

export interface Photo {
  file: File | null
  rotate: boolean
}

export default function PhotoInput({ title, photo, disabled, onFile, onRotate }: {
  title: string
  photo: Photo
  disabled: boolean
  onFile: (file: File | null) => boolean
  onRotate: (rotate: boolean) => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const dragDepth = useRef(0)
  const [dragging, setDragging] = useState(false)
  const [preview, setPreview] = useState<{ file: File; url: string } | null>(null)
  const [failedPreview, setFailedPreview] = useState<string | null>(null)
  const [dropError, setDropError] = useState<string | null>(null)
  const { file, rotate } = photo
  useEffect(() => {
    if (!file) {
      setPreview(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreview({ file, url })
    return () => URL.revokeObjectURL(url)
  }, [file])

  useEffect(() => {
    if (disabled) {
      dragDepth.current = 0
      setDragging(false)
    }
  }, [disabled])

  function select(files: FileList | null) {
    if (disabled || !files?.length) return
    if (files.length !== 1) {
      setDropError('Choose one photo for this slot.')
      return
    }
    setDropError(null)
    onFile(files[0])
  }

  function hasFiles(event: DragEvent) {
    return event.dataTransfer.types.includes('Files')
  }

  function onDrop(event: DragEvent) {
    event.preventDefault()
    dragDepth.current = 0
    setDragging(false)
    select(event.dataTransfer.files)
  }

  const url = preview && preview.file === file ? preview.url : null

  return <div className="upload-slot">
    <div className="upload-slot-heading">
      <h3>{title}</h3>
      {file && <span className="upload-ready"><CheckCircle aria-hidden="true" size={16} /> Selected</span>}
    </div>
    <input ref={input} type="file" accept={ACCEPTED_IMAGE_TYPES} hidden disabled={disabled}
      aria-label={title} onChange={(event) => {
        select(event.currentTarget.files)
        event.currentTarget.value = ''
      }} />
    <div className="upload-drop" data-dragging={dragging} data-filled={!!file}
      onDragEnter={event => {
        if (!hasFiles(event)) return
        event.preventDefault()
        if (!disabled) {
          dragDepth.current += 1
          setDragging(true)
        }
      }}
      onDragOver={event => {
        if (!hasFiles(event)) return
        event.preventDefault()
        event.dataTransfer.dropEffect = disabled ? 'none' : 'copy'
      }}
      onDragLeave={event => {
        if (!hasFiles(event)) return
        dragDepth.current = Math.max(0, dragDepth.current - 1)
        if (!dragDepth.current) setDragging(false)
      }}
      onDrop={onDrop}>
      {file ? <>
        {url && failedPreview !== url
          ? <img key={url} src={url} alt={title + ' preview'} className={rotate ? 'upload-rotated' : ''}
            onError={() => setFailedPreview(url)} />
          : <div className="upload-empty">
            <FileImage size={34} aria-hidden="true" />
            <strong>Original photo selected</strong>
            <p>{url ? 'Browser preview unavailable. The server will decode the original file.' : 'Preparing preview…'}</p>
          </div>}
      </> : <button type="button" className="upload-browse" disabled={disabled}
        onClick={() => input.current?.click()} aria-label={'Choose ' + title.toLowerCase()}>
        <span className="upload-icon"><ImagePlus size={27} aria-hidden="true" /></span>
        <strong>Drop photo here</strong>
        <span className="upload-browse-link">or browse files</span>
      </button>}
    </div>
    {file && <>
      <div className="upload-file-info">
        <FileImage size={19} aria-hidden="true" />
        <div><strong title={file.name}>{file.name}</strong><small>{(file.size / (1024 * 1024)).toFixed(2)} MiB</small></div>
        <button type="button" className="upload-icon-button" disabled={disabled}
          aria-label={'Replace ' + title.toLowerCase()} title="Replace photo" onClick={() => input.current?.click()}><Upload size={18} /></button>
        <button type="button" className="upload-icon-button upload-remove" disabled={disabled}
          aria-label={'Remove ' + title.toLowerCase()} title="Remove photo" onClick={() => { setDropError(null); onFile(null) }}><Trash2 size={18} /></button>
      </div>
      <button type="button" className="upload-rotate" disabled={disabled}
        aria-label={'Rotate ' + title.toLowerCase() + ' 180°'} aria-pressed={rotate}
        onClick={() => onRotate(!rotate)}><RotateCw size={17} aria-hidden="true" /> Rotate 180°</button>
    </>}
    {dropError && <p role="alert" className="error">{dropError}</p>}
  </div>
}
