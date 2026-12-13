package com.visionassistant.app

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.sin

/**
 * Provides distinct non-speech audio and haptic cues:
 * - Short tick on command/gesture receipt
 * - Rising chime for success
 * - Low buzz for error
 * - Stereo-panned obstacle tones and distinct vibration patterns for left / ahead / right / urgent
 */
class FeedbackEngine(context: Context) {
    private val appContext = context.applicationContext
    private val audioExec = Executors.newSingleThreadExecutor()
    private val sampleRate = 22050

    var spatialAudioEnabled: Boolean = true

    private fun vibrator(): Vibrator? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            appContext.getSystemService(VibratorManager::class.java)?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            appContext.getSystemService(Vibrator::class.java)
        }

    fun vibrateTick() = vibrateOneShot(25L, 120)

    fun vibrateSuccess() = vibrateOneShot(45L, 160)

    fun vibrateError() = vibrateWaveform(longArrayOf(0, 90, 60, 90), intArrayOf(0, 180, 0, 180))

    fun vibrateHazard(zone: String, urgent: Boolean) {
        if (urgent) {
            // Unmistakable triple heavy pulse for immediate stop hazards (e.g., wall or very close ahead)
            vibrateWaveform(
                longArrayOf(0, 220, 80, 220, 80, 220),
                intArrayOf(0, 255, 0, 255, 0, 255)
            )
            return
        }
        when (zone) {
            "left" -> vibrateOneShot(75L, 170)
            "right" -> vibrateWaveform(longArrayOf(0, 60, 70, 60), intArrayOf(0, 170, 0, 170))
            else -> vibrateOneShot(140L, 210)
        }
    }

    fun playTick() {
        vibrateTick()
        playStereoSequence(listOf(ToneSegment(880.0, 40, 0.35f, 0.35f)))
    }

    fun playSuccess() {
        vibrateSuccess()
        playStereoSequence(
            listOf(
                ToneSegment(523.25, 70, 0.45f, 0.45f),
                ToneSegment(783.99, 100, 0.50f, 0.50f)
            )
        )
    }

    fun playError() {
        vibrateError()
        playStereoSequence(
            listOf(
                ToneSegment(190.0, 90, 0.50f, 0.50f),
                ToneSegment(0.0, 40, 0f, 0f),
                ToneSegment(160.0, 110, 0.50f, 0.50f)
            )
        )
    }

    fun playObstacleCue(zone: String, urgent: Boolean) {
        vibrateHazard(zone, urgent)
        if (!spatialAudioEnabled) return
        val (gainL, gainR) = stereoGains(zone)
        if (urgent) {
            playStereoSequence(
                listOf(
                    ToneSegment(980.0, 75, gainL, gainR),
                    ToneSegment(0.0, 35, 0f, 0f),
                    ToneSegment(1175.0, 95, gainL, gainR)
                )
            )
        } else {
            playStereoSequence(listOf(ToneSegment(620.0, 70, gainL * 0.7f, gainR * 0.7f)))
        }
    }

    /**
     * Distinct stepped audio & haptic pattern for staircases; stairs going down use a stronger cadence.
     */
    fun playStairCue(zone: String, isDown: Boolean, urgent: Boolean) {
        if (isDown) {
            vibrateWaveform(
                longArrayOf(0, 240, 60, 180, 60, 140, 60, 260),
                intArrayOf(0, 255, 0, 230, 0, 210, 0, 255)
            )
        } else {
            val peak = if (urgent) 255 else 210
            vibrateWaveform(
                longArrayOf(0, 70, 50, 100, 50, 140),
                intArrayOf(0, 140, 0, 180, 0, peak)
            )
        }
        if (!spatialAudioEnabled) return
        val (gainL, gainR) = stereoGains(zone)
        val scale = if (isDown || urgent) 1.0f else 0.78f
        val seq = if (isDown) {
            listOf(
                ToneSegment(880.0, 80, gainL * scale, gainR * scale),
                ToneSegment(0.0, 25, 0f, 0f),
                ToneSegment(587.33, 80, gainL * scale, gainR * scale),
                ToneSegment(0.0, 25, 0f, 0f),
                ToneSegment(392.0, 110, gainL * scale, gainR * scale)
            )
        } else {
            listOf(
                ToneSegment(440.0, 65, gainL * scale, gainR * scale),
                ToneSegment(0.0, 25, 0f, 0f),
                ToneSegment(587.33, 65, gainL * scale, gainR * scale),
                ToneSegment(0.0, 25, 0f, 0f),
                ToneSegment(783.99, 85, gainL * scale, gainR * scale)
            )
        }
        playStereoSequence(seq)
    }

    fun playCustomHazardCue(label: String, zone: String, urgent: Boolean) {
        when (label) {
            "stairs_down" -> playStairCue(zone, isDown = true, urgent = urgent)
            "stairs_up", "stairs" -> playStairCue(zone, isDown = false, urgent = urgent)
            "curb" -> {
                val peak = if (urgent) 255 else 210
                vibrateWaveform(longArrayOf(0, 55, 45, 95), intArrayOf(0, 185, 0, peak))
                if (!spatialAudioEnabled) return
                val (gainL, gainR) = stereoGains(zone)
                val s = if (urgent) 1.0f else 0.82f
                playStereoSequence(
                    listOf(
                        ToneSegment(523.25, 65, gainL * s, gainR * s),
                        ToneSegment(0.0, 25, 0f, 0f),
                        ToneSegment(698.46, 85, gainL * s, gainR * s)
                    )
                )
            }
            "pothole" -> {
                val peak = if (urgent) 255 else 220
                vibrateWaveform(longArrayOf(0, 160, 50, 70, 50, 160), intArrayOf(0, peak, 0, 160, 0, peak))
                if (!spatialAudioEnabled) return
                val (gainL, gainR) = stereoGains(zone)
                val s = if (urgent) 1.0f else 0.85f
                playStereoSequence(
                    listOf(
                        ToneSegment(440.0, 75, gainL * s, gainR * s),
                        ToneSegment(0.0, 25, 0f, 0f),
                        ToneSegment(261.63, 105, gainL * s, gainR * s)
                    )
                )
            }
            else -> playObstacleCue(zone, urgent)
        }
    }

    private fun stereoGains(zone: String): Pair<Float, Float> = when (zone) {
        "left" -> 0.85f to 0.08f
        "right" -> 0.08f to 0.85f
        else -> 0.65f to 0.65f
    }

    fun shutdown() {
        audioExec.shutdown()
    }

    private fun vibrateOneShot(durationMs: Long, amplitude: Int) {
        val v = vibrator() ?: return
        if (!v.hasVibrator()) return
        val amp = if (v.hasAmplitudeControl()) amplitude.coerceIn(1, 255) else VibrationEffect.DEFAULT_AMPLITUDE
        v.vibrate(VibrationEffect.createOneShot(durationMs, amp))
    }

    private fun vibrateWaveform(timings: LongArray, amplitudes: IntArray) {
        val v = vibrator() ?: return
        if (!v.hasVibrator()) return
        if (v.hasAmplitudeControl()) {
            v.vibrate(VibrationEffect.createWaveform(timings, amplitudes, -1))
        } else {
            v.vibrate(VibrationEffect.createWaveform(timings, -1))
        }
    }

    private data class ToneSegment(val freqHz: Double, val durationMs: Int, val leftGain: Float, val rightGain: Float)

    private fun playStereoSequence(segments: List<ToneSegment>) {
        if (audioExec.isShutdown) return
        audioExec.execute {
            try {
                val totalFrames = segments.sumOf { (sampleRate * it.durationMs) / 1000 }
                if (totalFrames <= 0) return@execute
                val pcm = ShortArray(totalFrames * 2)
                var offset = 0
                for (seg in segments) {
                    val frames = (sampleRate * seg.durationMs) / 1000
                    val fadeSamples = (frames / 6).coerceAtLeast(1)
                    for (i in 0 until frames) {
                        val env = when {
                            i < fadeSamples -> i.toFloat() / fadeSamples
                            i > frames - fadeSamples -> (frames - i).toFloat() / fadeSamples
                            else -> 1f
                        }
                        val sample = if (seg.freqHz <= 0.0) 0.0 else sin(2.0 * PI * seg.freqHz * i / sampleRate)
                        val l = (sample * Short.MAX_VALUE * seg.leftGain * env).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
                        val r = (sample * Short.MAX_VALUE * seg.rightGain * env).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
                        pcm[offset++] = l
                        pcm[offset++] = r
                    }
                }
                val track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(sampleRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                            .build()
                    )
                    .setBufferSizeInBytes(pcm.size * 2)
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .build()
                track.write(pcm, 0, pcm.size)
                track.play()
                val sleepMs = segments.sumOf { it.durationMs }.toLong() + 30L
                Thread.sleep(sleepMs)
                track.stop()
                track.release()
            } catch (_: Exception) {
                // Ignore audio playback errors if device audio is unavailable
            }
        }
    }
}
