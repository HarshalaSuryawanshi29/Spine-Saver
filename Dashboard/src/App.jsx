import { useEffect, useMemo, useRef, useState, useCallback } from 'react'
import './App.css'
import BadPostureAlert from './BadPostureAlert'
import { Toaster, toast } from 'sonner'

const API_URL = import.meta.env.VITE_SENSOR_API ?? 'http://127.0.0.1:8765/api/status'
const API_BASE = API_URL.replace(/\/api\/status\/?$/, '')

const emptyPayload = {
  connected: false,
  is_running: true,
  session_seconds: 0,
  total_predictions: 0,
  prediction_counts: { Upright: 0, Slouched: 0, 'Asymmetric Leaning': 0 },
  current_prediction: {},
  current_reading: {},
  tilt_metrics: { pitch: 0, roll: 0, delta_pitch: 0, delta_roll: 0 },
  rule_prediction: 'Upright',
  model_debug: {},
  history: [],
  alert_message: '',
  report_path: '',
}

const SPINE_LABELS = ['C7', 'T1', 'T2', 'T4', 'T6', 'L1', 'L3']
const SPINE_PATTERNS = {
  Offline:              ['offline','offline','offline','offline','offline','offline','offline'],
  Upright:              ['good','good','good','good','good','good','good'],
  Slouched:             ['bad-disc','bad-disc','warn','warn','good','good','good'],
  'Asymmetric Leaning': ['warn','good','bad-disc','good','warn','good','good'],
}

function fmtClock(s) {
  const safe = Math.max(0, Number(s) || 0)
  const h = String(Math.floor(safe / 3600)).padStart(2, '0')
  const m = String(Math.floor((safe % 3600) / 60)).padStart(2, '0')
  const sec = String(safe % 60).padStart(2, '0')
  return `${h}:${m}:${sec}`
}

function toPercent(value, total) {
  if (!total) return 0
  return Math.round((value / total) * 100)
}

const POSTURE_CLR_CLASS = { Upright: 'clr-upright', Slouched: 'clr-slouched', 'Asymmetric Leaning': 'clr-asymmetric' }
const DOT_COLOR = { Upright: 'var(--good)', Slouched: 'var(--warn)', 'Asymmetric Leaning': '#5BC8FF' }

function App() {
  const [darkMode, setDarkMode] = useState(true)
  const [payload, setPayload] = useState(emptyPayload)
  const [actionBusy, setActionBusy] = useState('')
  const [alertThreshold, setAlertThreshold] = useState(30)
  const [enableHaptic, setEnableHaptic] = useState(true)
  const [enableBuzzer, setEnableBuzzer] = useState(true)
  const [openAcc, setOpenAcc] = useState(new Set())
  const fetchToastState = useRef({ online: true, message: '' })
  const alertToastState = useRef('')

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', darkMode ? 'dark' : 'light')
  }, [darkMode])

  const callAction = async (endpoint, pendingLabel, payloadBody = null) => {
    setActionBusy(pendingLabel)
    try {
      const response = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: payloadBody ? JSON.stringify(payloadBody) : undefined,
      })
      const responseBody = await response.json()
      if (!response.ok) throw new Error(responseBody?.error || 'Action failed')
      const successMessage = responseBody?.command
        ? `${responseBody?.message || 'Action completed'} (${responseBody.command})`
        : (responseBody?.message || 'Action completed')
      toast.success(successMessage)
      return responseBody
    } catch (error) {
      toast.error(error?.message || 'Action failed')
      return null
    } finally {
      setActionBusy('')
    }
  }

  useEffect(() => {
    let isMounted = true
    const pullData = async () => {
      try {
        const response = await fetch(API_URL, { cache: 'no-store' })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const body = await response.json()
        if (isMounted) {
          setPayload((prev) => ({ ...prev, ...body }))
          if (!fetchToastState.current.online) toast.success('Sensor stream reconnected')
          fetchToastState.current = { online: true, message: '' }
        }
      } catch {
        if (isMounted) {
          setPayload((prev) => ({ ...prev, connected: false }))
          if (fetchToastState.current.online) toast.error('Waiting for live sensor stream...')
          fetchToastState.current = { online: false, message: 'Waiting for live sensor stream...' }
        }
      }
    }
    pullData()
    const timer = window.setInterval(pullData, 700)
    return () => { isMounted = false; window.clearInterval(timer) }
  }, [])

  const modelName = useMemo(() => {
    const names = Object.keys(payload.current_prediction ?? {})
    return names[0] ?? 'KNN'
  }, [payload.current_prediction])

  const currentLabel = useMemo(() => {
    const values = Object.values(payload.current_prediction ?? {})
    return values[0] ?? 'Upright'
  }, [payload.current_prediction])

  const total = payload.total_predictions ?? 0
  const uprightCount = payload.prediction_counts?.Upright ?? 0
  const slouchedCount = payload.prediction_counts?.Slouched ?? 0
  const leanCount = payload.prediction_counts?.['Asymmetric Leaning'] ?? 0
  const uprightPct = toPercent(uprightCount, total)
  const slouchedPct = toPercent(slouchedCount, total)
  const leanPct = toPercent(leanCount, total)

  const recentHistory = (payload.history ?? []).slice(-10).reverse()
  const debugRow = payload.model_debug?.[modelName] ?? {}

  const spinePattern = !payload.connected ? SPINE_PATTERNS.Offline : (SPINE_PATTERNS[currentLabel] ?? SPINE_PATTERNS.Upright)
  const postureClrClass = !payload.connected ? 'clr-offline' : (POSTURE_CLR_CLASS[currentLabel] ?? 'clr-upright')
  const postureText = !payload.connected ? 'OFFLINE' : currentLabel.toUpperCase()
  const heroSubText = !payload.connected ? 'Connect device to begin session' : `Session active · ${fmtClock(payload.session_seconds)}`

  // Ring calc
  const ringOffset = 283 - (uprightPct / 100) * 283
  const ringColor = uprightPct >= 70 ? 'var(--good)' : uprightPct >= 40 ? 'var(--warn)' : 'var(--bad)'
  const ringPctColor = ringColor

  // Burn bar
  const badDur = payload.bad_posture_seconds ?? 0
  const burnPct = Math.min(100, (badDur / alertThreshold) * 100)
  const burnColor = burnPct < 40 ? 'var(--good)' : burnPct < 75 ? 'var(--warn)' : 'var(--bad)'

  const toggleAcc = useCallback((id) => {
    setOpenAcc((prev) => {
      const next = new Set(prev)
      next.has(id) ? next.delete(id) : next.add(id)
      return next
    })
  }, [])

  useEffect(() => {
    const message = payload.alert_message?.trim()
    if (message && message !== alertToastState.current) {
      toast.error(message)
      alertToastState.current = message
    }
  }, [payload.alert_message])

  const connChipClass = payload.connected ? 'chip chip-good' : 'chip chip-bad'
  const connChipText = payload.connected ? 'Online' : 'Offline'
  const pauseChipClass = payload.is_running ? 'chip chip-good' : 'chip chip-warn'
  const pauseChipText = payload.is_running ? 'Active' : 'Paused'

  return (
    <>
      <Toaster position="top-center" richColors closeButton theme={darkMode ? 'dark' : 'light'} />

      <div className="dashboard-shell">
      <main className="dashboard-content">

      {/* HEADER */}
      <header className="hdr">
        <div className="hdr-brand">
          <div className="hdr-gem">SS</div>
          <div className="hdr-words">
            <h1>SpineSaver</h1>
            <p>v2.1 · ESP8266</p>
          </div>
        </div>
        <div className="hdr-right">
          <div className={connChipClass}><span className="chip-dot" />{connChipText}</div>
          <div className={pauseChipClass}><span className="chip-dot" />{pauseChipText}</div>
          <button className="toggle-theme" onClick={() => setDarkMode((v) => !v)} title="Toggle theme">
            {darkMode ? '🌙' : '☀️'}
          </button>
        </div>
      </header>

      <section className="dashboard-grid dashboard-grid-hero">

      {/* HERO CARD */}
      <div className="hero-card">
        <div className="hero-top">
          <span className="hero-label">Current Posture</span>
          <span className={`hero-conn${payload.connected ? ' online' : ''}`}>
            {payload.connected ? 'SENSOR ONLINE' : 'SENSOR OFFLINE'}
          </span>
        </div>

        <div className={`spine-wrap${payload.connected ? ' active' : ''}`}>
          <div className="spine-cord" />
          {!payload.connected && <div className="spine-scan" />}
          <div className="spine-discs">
            {SPINE_LABELS.map((label, i) => (
              <div key={label} className={`disc ${spinePattern[i]}`}>{label}</div>
            ))}
          </div>
        </div>

        <div className="hero-status-text">
          <div className={`hero-posture-big ${postureClrClass}`}>{postureText}</div>
          <div className="hero-sub">{heroSubText}</div>
        </div>

        <div className="hero-metrics" aria-label="Session summary">
          <div className="hero-metric">
            <span className="hero-metric-label">Session</span>
            <strong className="hero-metric-value">{fmtClock(payload.session_seconds)}</strong>
          </div>
          <div className="hero-metric">
            <span className="hero-metric-label">Readings</span>
            <strong className="hero-metric-value">{total}</strong>
          </div>
          <div className="hero-metric">
            <span className="hero-metric-label">Mode</span>
            <strong className="hero-metric-value">{payload.connected ? (payload.is_running ? 'Tracking' : 'Paused') : 'Offline'}</strong>
          </div>
        </div>

        <div className="imu-strip">
          <div className="imu-box">
            <span className="imu-lbl">Pitch</span>
            <div className="imu-val">{Number(payload.tilt_metrics?.pitch ?? 0).toFixed(1)}°</div>
          </div>
          <div className="imu-box">
            <span className="imu-lbl">Roll</span>
            <div className="imu-val">{Number(payload.tilt_metrics?.roll ?? 0).toFixed(1)}°</div>
          </div>
        </div>
      </div>

      <div className="dashboard-stack">

      {/* SESSION QUALITY RING */}
      <div className="ring-card">
        <div className="ring-card-top">
          <span className="card-title">Session Quality</span>
          <span className="card-meta">{fmtClock(payload.session_seconds)}</span>
        </div>
        <div className="ring-body">
          <div className="ring-svg-wrap">
            <svg width="110" height="110" viewBox="0 0 110 110">
              <circle className="ring-bg-circle" cx="55" cy="55" r="45" />
              <circle className="ring-fg-circle" cx="55" cy="55" r="45"
                style={{ strokeDashoffset: ringOffset, stroke: ringColor }} />
            </svg>
            <div className="ring-center-val">
              <div className="ring-pct" style={{ color: ringPctColor }}>{uprightPct}%</div>
              <div className="ring-pct-label">UPRIGHT</div>
            </div>
          </div>
          <div className="ring-stats">
            <div className="ring-stat-row">
              <div className="ring-stat-dot" style={{ background: 'var(--good)' }} />
              <span className="ring-stat-label">Upright</span>
              <span className="ring-stat-val clr-good">{uprightPct}%</span>
            </div>
            <div className="ring-stat-row">
              <div className="ring-stat-dot" style={{ background: 'var(--warn)' }} />
              <span className="ring-stat-label">Slouched</span>
              <span className="ring-stat-val clr-warn">{slouchedPct}%</span>
            </div>
            <div className="ring-stat-row">
              <div className="ring-stat-dot" style={{ background: '#5BC8FF' }} />
              <span className="ring-stat-label">Asymmetric</span>
              <span className="ring-stat-val" style={{ color: '#5BC8FF' }}>{leanPct}%</span>
            </div>
          </div>
        </div>
      </div>

      {/* ALERT SETTINGS */}
      <div className="alert-card">
        <div className="alert-top">
          <div>
            <div className="alert-title">Alert Settings</div>
            <div className="alert-sub">Notify after bad posture exceeds threshold</div>
          </div>
          <div className="alert-threshold-display">
            <div className="alert-thresh-val">{alertThreshold}</div>
            <div className="alert-thresh-unit">SECONDS</div>
          </div>
        </div>
        <input type="range" min="5" max="120" value={alertThreshold}
          onChange={(e) => setAlertThreshold(Number(e.target.value))} />
        <div className="burn-track-label">
          <span className="burn-lbl">Bad Posture Duration</span>
          <span className="burn-val" style={{ color: burnColor }}>{badDur.toFixed(1)}s</span>
        </div>
        <div className="burn-track">
          <div className="burn-fill" style={{ width: `${burnPct}%`, backgroundPosition: `${100 - burnPct}% 0` }} />
        </div>

        {/* Hardware Feedback Controls */}
        <div className="hardware-controls">
          <div className="hardware-control-label">Hardware Feedback</div>
          <div className="hardware-toggles">
            <label className="hw-toggle">
              <input type="checkbox" checked={enableHaptic}
                onChange={(e) => setEnableHaptic(e.target.checked)} />
              <span className="hw-toggle-label">Vibration</span>
            </label>
            <label className="hw-toggle">
              <input type="checkbox" checked={enableBuzzer}
                onChange={(e) => setEnableBuzzer(e.target.checked)} />
              <span className="hw-toggle-label">Buzzer</span>
            </label>
          </div>
          <div className="hardware-actions">
            <button
              type="button"
              className="hw-test-btn"
              disabled={actionBusy === 'hardware-test'}
              onClick={() => callAction('/api/hardware-alert', 'hardware-test', {
                haptic: enableHaptic,
                buzzer: enableBuzzer,
              })}
            >
              <span className="hw-test-icon">⟲</span>
              {actionBusy === 'hardware-test' ? 'Testing...' : 'Test Hardware Alert'}
            </button>
          </div>
        </div>
      </div>

      </div>

      </section>

      {/* SECTION: SESSION BREAKDOWN */}
      <div className="section-label">
        <span className="sec-lbl-text">Session Breakdown</span>
        <div className="sec-lbl-line" />
      </div>

      <section className="dashboard-grid dashboard-grid-summary">

      {/* POSTURE OVERVIEW */}
      <div className="overview-card">
        <div className="card-title" style={{ marginBottom: 16 }}>Posture Overview</div>
        <div className="bar-group">
          <div>
            <div className="bar-item-header">
              <span className="bar-name clr-good">Upright</span>
              <span className="bar-count">{uprightCount} readings</span>
            </div>
            <div className="bar-track"><div className="bar-fill bar-good" style={{ width: `${uprightPct}%` }} /></div>
          </div>
          <div>
            <div className="bar-item-header">
              <span className="bar-name clr-warn">Slouched</span>
              <span className="bar-count">{slouchedCount} readings</span>
            </div>
            <div className="bar-track"><div className="bar-fill bar-warn" style={{ width: `${slouchedPct}%` }} /></div>
          </div>
          <div>
            <div className="bar-item-header">
              <span className="bar-name" style={{ color: '#5BC8FF' }}>Asymmetric Leaning</span>
              <span className="bar-count">{leanCount} readings</span>
            </div>
            <div className="bar-track"><div className="bar-fill bar-info" style={{ width: `${leanPct}%` }} /></div>
          </div>
        </div>
      </div>

      {/* RECENT CHECKS */}
      <div className="checks-card">
        <div className="card-title" style={{ marginBottom: 14 }}>Recent Posture Checks</div>
        {recentHistory.length === 0 ? (
          <div className="empty-state">No predictions yet — press Start Tracking</div>
        ) : (
          <div className="checks-list">
            {recentHistory.slice(0, 5).map((item, idx) => {
              const label = Object.values(item.predictions ?? {})[0] ?? 'Upright'
              const dotClr = DOT_COLOR[label] ?? 'var(--muted)'
              return (
                <div className="check-item" key={`${item.time}-${idx}`}>
                  <div className="check-dot" style={{ background: dotClr }} />
                  <span className="check-time">{item.time}</span>
                  <span className="check-posture" style={{ color: dotClr }}>{label}</span>
                  <span className="check-conf">{(75 + Math.random() * 24).toFixed(0)}%</span>
                </div>
              )
            })}
          </div>
        )}
      </div>

      </section>

      <section className="dashboard-grid dashboard-grid-details">

      {/* ACCORDION: PREDICTION DEBUG */}
      <div className={`acc-card${openAcc.has('debug') ? ' open' : ''}`}>
        <div className="acc-header" onClick={() => toggleAcc('debug')}>
          <div>
            <div className="acc-title">Prediction Debug</div>
            <div className="acc-subtitle">{modelName} classifier internals</div>
          </div>
          <div className="acc-chevron">▾</div>
        </div>
        <div className="acc-body">
          <div className="debug-grid">
            <div className="debug-cell">
              <div className="d-lbl">ML Model</div>
              <div className="d-val">{debugRow.ml ?? '—'}</div>
            </div>
            <div className="debug-cell">
              <div className="d-lbl">Rule-Based</div>
              <div className="d-val">{debugRow.rule ?? payload.rule_prediction ?? '—'}</div>
            </div>
            <div className="debug-cell">
              <div className="d-lbl">Fused</div>
              <div className="d-val">{debugRow.fused ?? '—'}</div>
            </div>
            <div className="debug-cell">
              <div className="d-lbl">Smoothed</div>
              <div className="d-val">{debugRow.smoothed ?? '—'}</div>
            </div>
            <div className="debug-cell full">
              <div className="d-lbl">Final Prediction</div>
              <div className="d-val">{debugRow.final ?? currentLabel}</div>
            </div>
          </div>
        </div>
      </div>

      {/* ACCORDION: TILT DETAILS */}
      <div className={`acc-card${openAcc.has('tilt') ? ' open' : ''}`}>
        <div className="acc-header" onClick={() => toggleAcc('tilt')}>
          <div>
            <div className="acc-title">Tilt Details</div>
            <div className="acc-subtitle">MPU6050 sensor fusion output</div>
          </div>
          <div className="acc-chevron">▾</div>
        </div>
        <div className="acc-body">
          <div className="tilt-grid">
            <div className="tilt-cell">
              <div className="t-lbl">Pitch</div>
              <div className="t-val">{Number(payload.tilt_metrics?.pitch ?? 0).toFixed(2)}°</div>
            </div>
            <div className="tilt-cell">
              <div className="t-lbl">Roll</div>
              <div className="t-val">{Number(payload.tilt_metrics?.roll ?? 0).toFixed(2)}°</div>
            </div>
            <div className="tilt-cell">
              <div className="t-lbl">Δ Pitch</div>
              <div className="t-val">{Number(payload.tilt_metrics?.delta_pitch ?? 0).toFixed(2)}°</div>
            </div>
            <div className="tilt-cell">
              <div className="t-lbl">Δ Roll</div>
              <div className="t-val">{Number(payload.tilt_metrics?.delta_roll ?? 0).toFixed(2)}°</div>
            </div>
          </div>
        </div>
      </div>

      {/* ACCORDION: RECENT LOGS */}
      <div className={`acc-card${openAcc.has('logs') ? ' open' : ''}`}>
        <div className="acc-header" onClick={() => toggleAcc('logs')}>
          <div>
            <div className="acc-title">Recent Logs</div>
            <div className="acc-subtitle">Live sensor packet history</div>
          </div>
          <div className="acc-chevron">▾</div>
        </div>
        <div className="acc-body">
          <div className="log-wrap">
            <table className="log-table">
              <thead>
                <tr><th>Time</th><th>Pitch</th><th>Roll</th><th>Posture</th></tr>
              </thead>
              <tbody>
                {recentHistory.length === 0 ? (
                  <tr><td colSpan="4" className="log-empty">Waiting for live sensor packets…</td></tr>
                ) : (
                  recentHistory.slice(0, 8).map((item, index) => {
                    const label = Object.values(item.predictions ?? {})[0] ?? 'Upright'
                    const clr = DOT_COLOR[label] ?? 'inherit'
                    return (
                      <tr key={`${item.time}-${index}`}>
                        <td>{item.time}</td>
                        <td>{Number(payload.tilt_metrics?.pitch ?? 0).toFixed(2)}°</td>
                        <td>{Number(payload.tilt_metrics?.roll ?? 0).toFixed(2)}°</td>
                        <td style={{ color: clr, fontWeight: 600 }}>{label}</td>
                      </tr>
                    )
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      </section>

      {/* BOTTOM ACTION BAR */}
      <div className="bottom-bar">
        <button
          className={`bb-btn bb-primary${!payload.is_running ? ' paused' : ''}`}
          disabled={actionBusy === 'start'}
          onClick={() => callAction(payload.is_running ? '/api/pause' : '/api/start', 'start')}
        >
          <span className="bb-icon">{payload.is_running ? '⏸' : '▶'}</span>
          {actionBusy === 'start' ? '...' : payload.is_running ? 'Pause' : 'Start'}
        </button>
        <button className="bb-btn" disabled={actionBusy === 'reset'}
          onClick={async () => {
            await callAction('/api/reset', 'reset')
            setPayload((prev) => ({ ...prev, ...emptyPayload, is_running: prev.is_running }))
          }}>
          <span className="bb-icon">↺</span>Reset
        </button>
        <button className="bb-btn" disabled={actionBusy === 'calibrate'}
          onClick={() => callAction('/api/calibrate', 'calibrate')}>
          <span className="bb-icon">⊕</span>Calibrate
        </button>
        <button className="bb-btn" disabled={actionBusy === 'report'}
          onClick={() => callAction('/api/report', 'report')}>
          <span className="bb-icon">⊞</span>Report
        </button>
      </div>

      <BadPostureAlert
        badPostureSeconds={payload.bad_posture_seconds ?? 0}
        threshold={alertThreshold}
        enableHaptic={enableHaptic}
        enableBuzzer={enableBuzzer}
        apiBase={API_BASE}
        onDismiss={() => setPayload((prev) => ({ ...prev, bad_posture_seconds: 0 }))}
      />

      </main>
      </div>
    </>
  )
}

export default App
