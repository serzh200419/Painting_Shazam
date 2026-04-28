import { useState, useRef, useCallback, useEffect } from 'react'

// ── Decision display config ──────────────────────────────────────────────────
const DECISION = {
  CONFIDENT_MATCH: {
    label: 'Known Painting',
    badge: '#16a34a',
    bg: '#f0fdf4',
    border: '#86efac',
  },
  UNCERTAIN_MATCH: {
    label: 'Possible Match',
    badge: '#d97706',
    bg: '#fffbeb',
    border: '#fcd34d',
  },
  NO_MATCH: {
    label: 'Unknown Painting',
    badge: '#2563eb',
    bg: '#eff6ff',
    border: '#93c5fd',
  },
}

// ── Sub-components ───────────────────────────────────────────────────────────

function ScoreBar({ label, value, max, accent }) {
  const pct = max > 0 ? (value / max) * 100 : 0
  return (
    <div className="score-bar">
      <div className="score-bar-header">
        <span>{label}</span>
        <span>{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="score-bar-track">
        <div
          className="score-bar-fill"
          style={{ width: `${pct}%`, background: accent }}
        />
      </div>
    </div>
  )
}

function ScoresRow({ scores }) {
  return (
    <div className="scores-row">
      <span>Best&nbsp;<strong>{(scores.best * 100).toFixed(1)}%</strong></span>
      <span>Runner-up&nbsp;<strong>{(scores.second_best * 100).toFixed(1)}%</strong></span>
      <span>Margin&nbsp;<strong>{(scores.margin * 100).toFixed(1)}%</strong></span>
    </div>
  )
}

function IdentitySection({ identity }) {
  return (
    <div className="identity-section">
      <h2 className="painting-title">{identity.title || '—'}</h2>
      <p className="painting-meta">
        {identity.painter}
        {identity.year ? ` · ${identity.year}` : ''}
      </p>
      {identity.style && (
        <p className="painting-style">Style: {identity.style}</p>
      )}

      {identity.runner_up?.length > 0 && (
        <div className="runner-up">
          <p className="section-label">Runner-up candidates</p>
          {identity.runner_up.map((r, i) => (
            <div key={i} className="runner-up-item">
              <span>{r.painter} — {r.title || '?'}</span>
              <span className="runner-up-score">
                {(r.confidence * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function StyleSection({ style }) {
  const topScore = style.top_styles?.[0]?.confidence ?? 1
  const accent = '#2563eb'
  const dimAccent = '#93c5fd'

  return (
    <div className="style-section">
      <h2 className="style-name">{style.predicted_style}</h2>
      <p className="style-confidence">
        Confidence: {(style.confidence * 100).toFixed(1)}%
      </p>
      {style.top_styles?.length > 0 && (
        <div className="style-bars">
          <p className="section-label" style={{ marginBottom: '0.6rem' }}>
            Style probabilities
          </p>
          {style.top_styles.map((s, i) => (
            <ScoreBar
              key={i}
              label={s.style}
              value={s.confidence}
              max={topScore}
              accent={i === 0 ? accent : dimAccent}
            />
          ))}
        </div>
      )}
    </div>
  )
}

function ResultCard({ result }) {
  const cfg = DECISION[result.decision] ?? DECISION.NO_MATCH

  return (
    <div
      className="result-card"
      style={{ background: cfg.bg, borderColor: cfg.border }}
    >
      <span className="result-badge" style={{ background: cfg.badge }}>
        {cfg.label}
      </span>

      <ScoresRow scores={result.scores} />

      {result.warning && (
        <div className="warning-box">
          ⚠ {result.warning}
        </div>
      )}

      {result.identity && <IdentitySection identity={result.identity} />}
      {result.style    && <StyleSection    style={result.style}       />}
    </div>
  )
}

// ── Main app ─────────────────────────────────────────────────────────────────

const ACCEPT = 'image/jpeg,image/png'

export default function App() {
  const [file,     setFile]     = useState(null)
  const [preview,  setPreview]  = useState(null)
  const [result,   setResult]   = useState(null)
  const [loading,  setLoading]  = useState(false)
  const [error,    setError]    = useState(null)
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef(null)

  // Revoke the object URL when it changes to avoid memory leaks
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const handleFile = useCallback((f) => {
    if (!f) return
    if (!f.type.match(/image\/(jpeg|png)/)) {
      setError('Please upload a JPEG or PNG image.')
      return
    }
    setFile(f)
    setResult(null)
    setError(null)
    setPreview(URL.createObjectURL(f))
  }, [])

  const onDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    handleFile(e.dataTransfer.files[0])
  }, [handleFile])

  const predict = async () => {
    if (!file || loading) return
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const fd = new FormData()
      fd.append('file', file)

      const res = await fetch('/predict', { method: 'POST', body: fd })

      if (!res.ok) {
        let detail = `Server error ${res.status}`
        try { detail = (await res.json()).detail ?? detail } catch {}
        throw new Error(detail)
      }

      const data = await res.json()
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div className="header-icon">🎨</div>
        <h1>Painting Shazam</h1>
        <p>Upload a painting to identify it or predict its art style</p>
      </header>

      <main className="main">

        {/* ── Drop zone ──────────────────────────────────────────────── */}
        <div
          className={[
            'drop-zone',
            dragging ? 'dragging' : '',
            preview  ? 'has-file' : '',
          ].join(' ')}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          role="button"
          tabIndex={0}
          aria-label="Upload painting image"
          onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            style={{ display: 'none' }}
            onChange={(e) => handleFile(e.target.files[0])}
          />

          {preview ? (
            <img src={preview} alt="Selected painting" className="preview-img" />
          ) : (
            <div className="drop-hint">
              <span className="drop-icon">📁</span>
              <p>Click or drag an image here</p>
              <p className="drop-sub">JPEG or PNG · max 10 MB</p>
            </div>
          )}
        </div>

        {/* ── Controls ───────────────────────────────────────────────── */}
        <div className="controls">
          {file && (
            <p className="file-name">
              📎 {file.name}&ensp;·&ensp;{(file.size / 1024).toFixed(0)} KB
            </p>
          )}
          <button
            className={`predict-btn ${loading ? 'loading' : ''}`}
            onClick={predict}
            disabled={!file || loading}
          >
            {loading
              ? <><span className="spinner" aria-hidden />Analyzing…</>
              : 'Identify Painting'}
          </button>
        </div>

        {/* ── Error ──────────────────────────────────────────────────── */}
        {error && (
          <div className="error-box" role="alert">
            ⚠ {error}
          </div>
        )}

        {/* ── Result ─────────────────────────────────────────────────── */}
        {result && <ResultCard result={result} />}

      </main>
    </div>
  )
}
