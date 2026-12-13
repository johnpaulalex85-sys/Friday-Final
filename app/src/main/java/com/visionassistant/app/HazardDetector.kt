package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import androidx.core.content.pm.PackageInfoCompat
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Second TFLite detector for stairs_up, stairs_down, curb, pothole, and auto_rickshaw.
 * Loads assets/hazards.tflite and assets/hazards_labels.txt via DetectorConfig,
 * gates itself on device speed (cached per app version), and tracks detections with HazardTracker.
 */
class HazardDetector(context: Context) {

    enum class GateState { BASELINE, PROBING_EVERY_2, PROBING_EVERY_4, READY_EVERY_2, READY_EVERY_4, DISABLED }

    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val appVersionCode: Long = try {
        val info = appContext.packageManager.getPackageInfo(appContext.packageName, 0)
        PackageInfoCompat.getLongVersionCode(info)
    } catch (_: Exception) {
        1L
    }

    private val detector: Detector?
    private val tracker = HazardTracker()

    val available: Boolean get() = detector != null

    @Volatile var gateState: GateState = GateState.DISABLED
        private set
    @Volatile var stride: Int = 2
        private set
    @Volatile var metricsNote: String = ""
        private set

    private var baselineFpsSum = 0f
    private var baselineSamples = 0
    private var baselineFps = 0f

    private var probeInferMsSum = 0.0
    private var probeFpsSum = 0f
    private var probeCount = 0

    init {
        val hasModel = assetExists(MODEL_FILE)
        val hasLabels = assetExists(LABELS_FILE)
        detector = if (!hasModel || !hasLabels) {
            Log.i(TAG, "Optional hazard assets missing ($MODEL_FILE=$hasModel, $LABELS_FILE=$hasLabels); disabled.")
            null
        } else {
            try {
                Detector(
                    appContext,
                    DetectorConfig(
                        modelAsset = MODEL_FILE,
                        labelsAsset = LABELS_FILE,
                        defaultConfThreshold = HazardTracker.DEFAULT_CONF,
                        perClassThresholds = HazardTracker.PER_CLASS_THRESHOLDS,
                        iouThreshold = IOU_THRESHOLD,
                        delegatePreference = DelegatePreference.AUTO_NNAPI,
                        classAgnosticNms = true
                    )
                )
            } catch (e: Exception) {
                Log.i(TAG, "Failed to load $MODEL_FILE (${e.javaClass.simpleName}); disabled.")
                null
            }
        }
        initSpeedGate()
    }

    private fun assetExists(name: String): Boolean = try {
        appContext.assets.openFd(name).close()
        true
    } catch (_: Exception) {
        try {
            appContext.assets.open(name).close()
            true
        } catch (_: Exception) {
            false
        }
    }

    private fun initSpeedGate() {
        if (!available) {
            gateState = GateState.DISABLED
            stride = 0
            metricsNote = ""
            return
        }
        val cachedVer = prefs.getLong(KEY_VERSION_CODE, -1L)
        if (cachedVer == appVersionCode) {
            when (prefs.getString(KEY_GATE_MODE, null)) {
                "EVERY_2" -> { gateState = GateState.READY_EVERY_2; stride = 2; metricsNote = "" }
                "EVERY_4" -> { gateState = GateState.READY_EVERY_4; stride = 4; metricsNote = "Haz 1/4" }
                "DISABLED" -> { gateState = GateState.DISABLED; stride = 0; metricsNote = "Hazards OFF (slow)" }
                else -> startCalibration()
            }
        } else {
            startCalibration()
        }
    }

    private fun startCalibration() {
        gateState = GateState.BASELINE
        stride = 0
        baselineFpsSum = 0f
        baselineSamples = 0
        baselineFps = 0f
        resetProbeCounters()
        metricsNote = "Calibrating hazards..."
    }

    private fun resetProbeCounters() {
        probeInferMsSum = 0.0
        probeFpsSum = 0f
        probeCount = 0
    }

    fun shouldRunOnFrame(frameIndex: Int, currentOverallFps: Float): Boolean {
        if (!available) return false
        return when (gateState) {
            GateState.BASELINE -> {
                if (currentOverallFps > 0f) {
                    baselineFpsSum += currentOverallFps
                    baselineSamples++
                    if (baselineSamples >= BASELINE_FRAMES) {
                        baselineFps = (baselineFpsSum / baselineSamples).coerceAtLeast(1f)
                        resetProbeCounters()
                        gateState = GateState.PROBING_EVERY_2
                        stride = EVERY_2_FRAMES
                    }
                }
                false
            }
            GateState.PROBING_EVERY_2, GateState.READY_EVERY_2 -> frameIndex % EVERY_2_FRAMES == 0
            GateState.PROBING_EVERY_4, GateState.READY_EVERY_4 -> frameIndex % EVERY_4_FRAMES == 0
            GateState.DISABLED -> false
        }
    }

    /** Tracks continuous detections (2-of-3 + 1-frame urgent) and updates the speed gate if probing. */
    @Synchronized
    fun detectAndTrack(frame: Bitmap, currentOverallFps: Float): List<Detection> {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val raw = runModelWithStairHeuristic(frame)
        val inferMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
        updateSpeedGateAfterRun(inferMs, currentOverallFps)
        return tracker.update(raw)
    }

    /** Single-frame check (without temporal confirmation) for voice commands. */
    @Synchronized
    fun detectSingleFrame(frame: Bitmap, filterLabels: Set<String>? = null): List<Detection> {
        val raw = runModelWithStairHeuristic(frame).filter { d ->
            val req = HazardTracker.entryThresholdFor(d.label)
            d.score >= req && (filterLabels == null || d.label in filterLabels)
        }
        return Detector.nms(raw, IOU_THRESHOLD, classAgnostic = true)
    }

    private fun runModelWithStairHeuristic(frame: Bitmap): List<Detection> {
        val det = detector ?: return emptyList()
        val minAllowed = (HazardTracker.PER_CLASS_THRESHOLDS.values.minOrNull() ?: HazardTracker.DEFAULT_CONF) -
            HazardTracker.HYSTERESIS_MARGIN - HEURISTIC_BOOST
        val raw = det.runRaw(frame, minAllowed.coerceAtLeast(0.15f))
        if (raw.isEmpty()) return emptyList()

        val hasStair = raw.any { HazardEngine.isStairLabel(it.label) }
        val stairDelta = if (hasStair) stairEdgeDelta(frame) else 0f
        val adjusted = raw.map { d ->
            if (HazardEngine.isStairLabel(d.label)) {
                d.copy(score = (d.score + stairDelta).coerceIn(0f, 0.99f))
            } else {
                d
            }
        }
        return Detector.nms(adjusted, IOU_THRESHOLD, classAgnostic = true)
    }

    private fun updateSpeedGateAfterRun(inferMs: Double, currentOverallFps: Float) {
        if (gateState != GateState.PROBING_EVERY_2 && gateState != GateState.PROBING_EVERY_4) return
        probeInferMsSum += inferMs
        if (currentOverallFps > 0f) probeFpsSum += currentOverallFps
        probeCount++
        if (probeCount < GATE_SAMPLES) return

        val avgMs = probeInferMsSum / probeCount
        val avgFps = if (probeCount > 0 && probeFpsSum > 0f) probeFpsSum / probeCount else baselineFps
        val fpsDrop = if (baselineFps > 0f) ((baselineFps - avgFps) / baselineFps).coerceAtLeast(0f) else 0f
        val passed = avgMs <= MAX_AVG_INFERENCE_MS && fpsDrop <= MAX_FPS_DROP_FRACTION

        if (gateState == GateState.PROBING_EVERY_2) {
            if (passed) {
                cacheGateResult("EVERY_2", GateState.READY_EVERY_2, EVERY_2_FRAMES, "")
            } else {
                Log.i(TAG, "Speed gate failed at 1/2 (avgMs=${"%.1f".format(avgMs)}, drop=${"%.2f".format(fpsDrop)}); retrying 1/4.")
                resetProbeCounters()
                gateState = GateState.PROBING_EVERY_4
                stride = EVERY_4_FRAMES
                metricsNote = "Testing Haz 1/4..."
            }
        } else {
            if (passed) {
                cacheGateResult("EVERY_4", GateState.READY_EVERY_4, EVERY_4_FRAMES, "Haz 1/4")
            } else {
                Log.i(TAG, "Speed gate failed at 1/4 (avgMs=${"%.1f".format(avgMs)}, drop=${"%.2f".format(fpsDrop)}); disabling hazards.")
                cacheGateResult("DISABLED", GateState.DISABLED, 0, "Hazards OFF (slow)")
            }
        }
    }

    private fun cacheGateResult(mode: String, state: GateState, newStride: Int, note: String) {
        gateState = state
        stride = newStride
        metricsNote = note
        prefs.edit()
            .putLong(KEY_VERSION_CODE, appVersionCode)
            .putString(KEY_GATE_MODE, mode)
            .apply()
    }

    /**
     * Lightweight pure-Kotlin check in the lower 60% of the frame: counts roughly parallel
     * horizontal edges with regularly changing spacing to adjust stair model confidence only.
     */
    private fun stairEdgeDelta(frame: Bitmap): Float {
        val w = ANALYSIS_WIDTH
        val h = max(12, (frame.height * w / frame.width.toFloat()).toInt())
        val small = Bitmap.createScaledBitmap(frame, w, h, true)
        val px = IntArray(w * h)
        small.getPixels(px, 0, w, 0, 0, w, h)
        if (small !== frame) small.recycle()

        val gray = FloatArray(w * h)
        for (i in px.indices) {
            val p = px[i]
            gray[i] = (77 * ((p shr 16) and 0xFF) + 150 * ((p shr 8) and 0xFF) + 29 * (p and 0xFF)) / 256f
        }

        val yStart = (h * 0.40f).toInt().coerceAtLeast(1)
        val rowStrength = FloatArray(h)
        val xStart = (w * 0.15f).toInt()
        val xEnd = (w * 0.85f).toInt()
        val span = (xEnd - xStart).coerceAtLeast(1)

        for (y in yStart until h - 1) {
            var posCount = 0
            var negCount = 0
            var edgeSum = 0f
            for (x in xStart until xEnd) {
                val dy = gray[(y + 1) * w + x] - gray[(y - 1) * w + x]
                val a = abs(dy)
                if (a > 16f) {
                    edgeSum += a
                    if (dy > 0) posCount++ else negCount++
                }
            }
            val alignedRatio = max(posCount, negCount) / span.toFloat()
            if (alignedRatio >= 0.30f) {
                rowStrength[y] = (edgeSum / span) * alignedRatio
            }
        }

        val peaks = ArrayList<Int>()
        for (y in yStart + 1 until h - 2) {
            val s = rowStrength[y]
            if (s > 6.5f && s >= rowStrength[y - 1] && s >= rowStrength[y + 1]) {
                if (peaks.isEmpty() || y - peaks.last() >= 2) {
                    peaks.add(y)
                } else if (s > rowStrength[peaks.last()]) {
                    peaks[peaks.lastIndex] = y
                }
            }
        }
        if (peaks.size < 3) return -HEURISTIC_PENALTY

        var regularPairs = 0
        var prevGap = peaks[1] - peaks[0]
        for (i in 2 until peaks.size) {
            val gap = peaks[i] - peaks[i - 1]
            val ratio = min(prevGap, gap).toFloat() / max(prevGap, gap).coerceAtLeast(1)
            if (ratio >= 0.45f) regularPairs++
            prevGap = gap
        }

        return when {
            peaks.size >= 5 && regularPairs >= 3 -> HEURISTIC_BOOST
            peaks.size >= 4 && regularPairs >= 2 -> HEURISTIC_SLIGHT_BOOST
            else -> -HEURISTIC_PENALTY
        }
    }

    @Synchronized
    fun close() {
        detector?.close()
    }

    companion object {
        private const val TAG = "HazardDetector"
        private const val PREFS_NAME = "vision_hazard_gate"
        private const val KEY_VERSION_CODE = "speed_gate_version_code"
        private const val KEY_GATE_MODE = "speed_gate_mode"

        const val MODEL_FILE = "hazards.tflite"
        const val LABELS_FILE = "hazards_labels.txt"
        const val IOU_THRESHOLD = 0.45f

        const val BASELINE_FRAMES = 15
        const val GATE_SAMPLES = 20
        const val MAX_AVG_INFERENCE_MS = 40.0
        const val MAX_FPS_DROP_FRACTION = 0.25f
        const val EVERY_2_FRAMES = 2
        const val EVERY_4_FRAMES = 4

        private const val ANALYSIS_WIDTH = 96
        private const val HEURISTIC_BOOST = 0.08f
        private const val HEURISTIC_SLIGHT_BOOST = 0.03f
        private const val HEURISTIC_PENALTY = 0.08f
    }
}
