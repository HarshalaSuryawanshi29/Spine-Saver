import { useEffect, useRef, useState } from 'react'

const BadPostureAlert = ({ badPostureSeconds = 0, threshold = 30, enableHaptic = true, enableBuzzer = true, apiBase = '', onDismiss }) => {
  const [isVisible, setIsVisible] = useState(false)
  const audioRef = useRef(null)
  const playedRef = useRef(false)
  const hardwareAlertSentRef = useRef(false)

  useEffect(() => {
    // Show alert when threshold is exceeded
    if (badPostureSeconds >= threshold && threshold > 0) {
      setIsVisible(true)

      // Trigger hardware feedback (haptic and/or buzzer)
      if (!hardwareAlertSentRef.current && (enableHaptic || enableBuzzer) && apiBase) {
        hardwareAlertSentRef.current = true
        console.log(`[Hardware Alert] Sending to ${apiBase}/api/hardware-alert with haptic=${enableHaptic}, buzzer=${enableBuzzer}`)
        fetch(`${apiBase}/api/hardware-alert`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            haptic: enableHaptic,
            buzzer: enableBuzzer,
          }),
        })
          .then((res) => res.json())
          .then((data) => {
            console.log('[Hardware Alert Response]', data)
          })
          .catch((err) => {
            console.error('[Hardware Alert Error]', err)
          })
      }

      // Play alert sound once
      if (!playedRef.current) {
        playedRef.current = true

        // Create a beep using Web Audio API
        const audioContext = new (window.AudioContext || window.webkitAudioContext)()
        const oscillator = audioContext.createOscillator()
        const gainNode = audioContext.createGain()

        oscillator.connect(gainNode)
        gainNode.connect(audioContext.destination)

        oscillator.frequency.value = 800
        oscillator.type = 'sine'

        gainNode.gain.setValueAtTime(0.3, audioContext.currentTime)
        gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.5)

        oscillator.start(audioContext.currentTime)
        oscillator.stop(audioContext.currentTime + 0.5)

        // Play again after a pause
        setTimeout(() => {
          const osc2 = audioContext.createOscillator()
          const gain2 = audioContext.createGain()
          osc2.connect(gain2)
          gain2.connect(audioContext.destination)
          osc2.frequency.value = 900
          osc2.type = 'sine'
          gain2.gain.setValueAtTime(0.3, audioContext.currentTime)
          gain2.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.5)
          osc2.start(audioContext.currentTime)
          osc2.stop(audioContext.currentTime + 0.5)
        }, 100)
      }
    } else {
      // Reset when posture improves
      if (badPostureSeconds < threshold - 5) {
        setIsVisible(false)
        playedRef.current = false
        hardwareAlertSentRef.current = false
      }
    }
  }, [badPostureSeconds, threshold, enableHaptic, enableBuzzer, apiBase])

  if (!isVisible) {
    return null
  }

  return (
    <div className="bad-posture-alert">
      <div className="alert-content">
        <div className="alert-icon">⚠️</div>
        <div className="alert-text">
          <h3>Bad Posture Detected!</h3>
          <p>You've been in a poor posture for {badPostureSeconds.toFixed(1)}s</p>
          <p className="alert-advice">Sit upright and adjust your position now</p>
        </div>
        <button
          type="button"
          className="alert-close"
          onClick={() => {
            setIsVisible(false)
            onDismiss?.()
          }}
        >
          ✕
        </button>
      </div>
      <div className="alert-progress">
        <div
          className="alert-progress-bar"
          style={{ width: `${Math.min((badPostureSeconds / (threshold * 1.5)) * 100, 100)}%` }}
        />
      </div>
    </div>
  )
}

export default BadPostureAlert
