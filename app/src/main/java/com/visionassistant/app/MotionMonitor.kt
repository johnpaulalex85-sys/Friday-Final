package com.visionassistant.app

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.SystemClock
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Monitors accelerometer for:
 * 1. Emergency shake gesture ("what's in front of me?")
 * 2. Extreme camera tilt (pointing too steeply at floor or ceiling)
 */
class MotionMonitor(
    context: Context,
    private val onShake: () -> Unit,
    private val onTiltWarning: (String) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accel = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

    private var gx = 0f
    private var gy = 0f
    private var gz = 0f
    private var gravityInit = false

    private var firstPeakMs = 0L
    private var lastShakeMs = 0L

    private var badTiltSinceMs = 0L
    private var lastTiltWarnMs = 0L
    var tiltWarningsEnabled = true

    fun start() {
        accel?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_UI) }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onSensorChanged(event: SensorEvent) {
        val x = event.values[0]
        val y = event.values[1]
        val z = event.values[2]
        val now = SystemClock.elapsedRealtime()

        // Low-pass filter gravity vector
        if (!gravityInit) {
            gx = x; gy = y; gz = z; gravityInit = true
        } else {
            val alpha = 0.85f
            gx = alpha * gx + (1f - alpha) * x
            gy = alpha * gy + (1f - alpha) * y
            gz = alpha * gz + (1f - alpha) * z
        }

        // 1. Shake detection (linear acceleration magnitude beyond gravity)
        val mag = sqrt(x * x + y * y + z * z)
        val linear = abs(mag - SensorManager.GRAVITY_EARTH)
        if (linear > 13.5f && now - lastShakeMs > 2500L) {
            if (firstPeakMs == 0L || now - firstPeakMs > 650L) {
                firstPeakMs = now
            } else if (now - firstPeakMs in 110L..650L) {
                firstPeakMs = 0L
                lastShakeMs = now
                onShake()
                return
            }
        }

        // 2. Tilt guidance when upright portrait phone is pointed far down or up
        if (!tiltWarningsEnabled) {
            badTiltSinceMs = 0L
            return
        }
        // In portrait upright holding: gy ~ 9.8, gz ~ 0. Pitch > 0 means top tilted forward (pointing down).
        val pitchDeg = Math.toDegrees(atan2(gz.toDouble(), gy.toDouble()))
        val badMsg = when {
            pitchDeg > 55.0 -> "Phone is tilted too far down. Raise it slightly."
            pitchDeg < -50.0 -> "Phone is tilted too far up. Lower it slightly."
            else -> null
        }
        if (badMsg == null) {
            badTiltSinceMs = 0L
        } else {
            if (badTiltSinceMs == 0L) badTiltSinceMs = now
            if (now - badTiltSinceMs > 2600L && now - lastTiltWarnMs > 25_000L) {
                lastTiltWarnMs = now
                badTiltSinceMs = 0L
                onTiltWarning(badMsg)
            }
        }
    }
}
