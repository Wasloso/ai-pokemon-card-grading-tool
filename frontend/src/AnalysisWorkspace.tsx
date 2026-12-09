import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createAnalysis, MAX_IMAGE_BYTES, type AnalysisOptions, type AnalysisResponse } from './api'
import AnalysisResults from './AnalysisResults'

interface Props {
  ready: boolean
  aiAvailable: boolean
}

export default function AnalysisWorkspace({ ready, aiAvailable }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [options, setOptions] = useState<AnalysisOptions>({
    side: 'back', whitening: true, edge_whitening: true,
    rotate_180: false, corner_wear: false,
  })
  const [result, setResult] = useState<AnalysisResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [correctionBusy, setCorrectionBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const request = useRef<AbortController | null>(null)

  useEffect(() => {
    if (!file) {
      setPreview(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  useEffect(() => () => request.current?.abort(), [])

  function selectFile(next: File | null) {
    setResult(null)
    setError(null)
    if (next && (next.size === 0 || next.size > MAX_IMAGE_BYTES)) {
      setFile(null)
      setError(next.size === 0 ? 'Empty image.' : 'Image exceeds 15 MiB.')
      return
    }
    setFile(next)
  }

  function updateOptions(next: Partial<AnalysisOptions>) {
    setOptions((previous) => ({ ...previous, ...next }))
    setResult(null)
    setError(null)
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || !ready || correctionBusy || request.current) return
    const controller = new AbortController()
    request.current = controller
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const response = await createAnalysis(file, {
        ...options, corner_wear: aiAvailable && options.corner_wear,
      }, controller.signal)
      if (!controller.signal.aborted) setResult(response)
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        setError(error instanceof Error ? error.message : 'Unexpected analysis error.')
      }
    } finally {
      request.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return (
    <>
      <section className="panel" aria-labelledby="analysis-title">
        <h2 id="analysis-title">Card analysis</h2>
        <p>Upload one photo of a card. JPEG or PNG, up to 15 MiB.</p>
        <form onSubmit={analyze} aria-busy={busy}>
          <fieldset className="analysis-form" disabled={busy || correctionBusy}>
            <div className="upload-preview">
              {preview ? <img src={preview} alt="Selected card" /> : <p>No image selected</p>}
              {file && <span className="footnote filename">{file.name}</span>}
            </div>
            <div className="form-controls">
              <label className="field">
                <span>Card image</span>
                <input type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png"
                  onChange={(event) => selectFile(event.target.files?.[0] ?? null)} />
              </label>
              <label className="field">
                <span>Card side</span>
                <select value={options.side}
                  onChange={(event) => updateOptions({ side: event.target.value === 'front' ? 'front' : 'back' })}>
                  <option value="front">Front</option>
                  <option value="back">Back</option>
                </select>
              </label>
              <label className="check-option"><input type="checkbox" checked={options.whitening}
                onChange={(event) => updateOptions({ whitening: event.target.checked })} /> Corner whitening</label>
              <label className="check-option"><input type="checkbox" checked={options.edge_whitening}
                onChange={(event) => updateOptions({ edge_whitening: event.target.checked })} /> Edge whitening</label>
              <label className="check-option"><input type="checkbox" checked={aiAvailable && options.corner_wear}
                disabled={!aiAvailable}
                onChange={(event) => updateOptions({ corner_wear: event.target.checked })} /> AI corner wear</label>
              {!aiAvailable && <span className="footnote">AI is not currently available.</span>}
              <label className="check-option"><input type="checkbox" checked={options.rotate_180}
                onChange={(event) => updateOptions({ rotate_180: event.target.checked })} /> Rotate card 180°</label>
              <button className="primary-button" type="submit" disabled={!ready || !file || busy}>
                {busy ? 'Analyzing…' : 'Analyze card'}
              </button>
            </div>
          </fieldset>
        </form>
        {busy && <p role="status" className="analysis-progress"><span className="spinner" aria-hidden="true" /> Analyzing card…</p>}
        {!ready && !busy && <p className="footnote">Connect to the backend before analyzing.</p>}
        {error && <p role="alert" className="error">{error}</p>}
      </section>
      {result && <AnalysisResults key={result.analysis_id} result={result} ready={ready} onResult={setResult} onBusyChange={setCorrectionBusy} />}
    </>
  )
}
