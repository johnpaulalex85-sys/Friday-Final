package com.visionassistant.app.detection

import com.visionassistant.app.Detection
import com.visionassistant.app.Detector
import com.visionassistant.app.HazardEngine

/**
 * Parameters describing how an upright camera frame was letterboxed into a square model input.
 */
data class LetterboxTransform(
    val inputSize: Int,
    val scale: Float,
    val padX: Float,
    val padY: Float
) {
    companion object {
        fun compute(frameWidth: Int, frameHeight: Int, inputSize: Int): LetterboxTransform {
            val w = frameWidth.coerceAtLeast(1).toFloat()
            val h = frameHeight.coerceAtLeast(1).toFloat()
            val scale = minOf(inputSize / w, inputSize / h)
            val newW = w * scale
            val newH = h * scale
            val padX = (inputSize - newW) * 0.5f
            val padY = (inputSize - newH) * 0.5f
            return LetterboxTransform(inputSize = inputSize, scale = scale, padX = padX, padY = padY)
        }
    }
}

/**
 * Pure-Kotlin tensor parsing, prompt normalization, and letterbox unpadding
 * for the unified YOLO-World ONNX object + stair detector.
 */
object YoloWorldParser {

    private val GENERIC_STAIR_PROMPTS = setOf(
        "staircase",
        "stairs",
        "steps",
        "flight of stairs",
        "stairway"
    )

    fun normalizeLabel(rawPrompt: String): String {
        val trimmed = rawPrompt.trim()
        val norm = trimmed.lowercase()
        return when {
            norm in GENERIC_STAIR_PROMPTS -> "stairs"
            norm == "stairs_down" || ("down" in norm && ("stair" in norm || "step" in norm)) -> "stairs_down"
            norm == "stairs_up" || ("up" in norm && ("stair" in norm || "step" in norm)) -> "stairs_up"
            else -> trimmed
        }
    }

    /**
     * Parses a YOLO-World output tensor shaped `[4 + C, N]` or `[N, 4 + C]` into
     * normalized 0..1 upright-frame [Detection]s.
     */
    fun parse(
        flatOutput: FloatArray,
        dim1: Int,
        dim2: Int,
        prompts: List<String>,
        defaultConfThreshold: Float,
        perClassThresholds: Map<String, Float> = emptyMap(),
        iouThreshold: Float = 0.45f,
        transform: LetterboxTransform,
        frameWidth: Int,
        frameHeight: Int,
        classAgnosticNms: Boolean = true
    ): List<Detection> {
        if (dim1 <= 0 || dim2 <= 0 || prompts.isEmpty()) return emptyList()

        val expectedChannels = prompts.size + 4
        val channelsFirst = when {
            dim1 == expectedChannels && dim2 != expectedChannels -> true
            dim2 == expectedChannels && dim1 != expectedChannels -> false
            else -> dim1 < dim2
        }
        val numChannels = if (channelsFirst) dim1 else dim2
        val numBoxes = if (channelsFirst) dim2 else dim1
        val numClasses = numChannels - 4
        if (numClasses <= 0 || flatOutput.size < dim1 * dim2) return emptyList()

        fun valueAt(c: Int, i: Int): Float =
            if (channelsFirst) flatOutput[c * dim2 + i] else flatOutput[i * dim2 + c]

        val floorConf = minOf(
            defaultConfThreshold,
            perClassThresholds.values.minOrNull() ?: defaultConfThreshold
        )

        data class RawBox(
            val label: String,
            val score: Float,
            val cx: Float,
            val cy: Float,
            val w: Float,
            val h: Float
        )

        val raws = ArrayList<RawBox>()
        var maxCoord = 0f
        for (i in 0 until numBoxes) {
            var bestCls = 0
            var bestScore = 0f
            for (c in 0 until numClasses) {
                val sc = valueAt(4 + c, i)
                if (sc > bestScore) {
                    bestScore = sc
                    bestCls = c
                }
            }
            if (bestScore < floorConf) continue

            val label = normalizeLabel(prompts.getOrElse(bestCls) { "object" })
            val required = perClassThresholds[label] ?: defaultConfThreshold
            if (bestScore < required) continue

            val cx = valueAt(0, i)
            val cy = valueAt(1, i)
            val w = valueAt(2, i)
            val h = valueAt(3, i)
            if (w <= 0f || h <= 0f) continue

            maxCoord = maxOf(maxCoord, cx, cy, w, h)
            raws.add(RawBox(label, bestScore, cx, cy, w, h))
        }
        if (raws.isEmpty()) return emptyList()

        val coordToInputPx = if (maxCoord <= 1.5f) transform.inputSize.toFloat() else 1f
        val invFrameW = 1f / frameWidth.coerceAtLeast(1).toFloat()
        val invFrameH = 1f / frameHeight.coerceAtLeast(1).toFloat()
        val invScale = 1f / transform.scale.coerceAtLeast(1e-6f)

        val mapped = raws.mapNotNull { r ->
            val cxPx = r.cx * coordToInputPx
            val cyPx = r.cy * coordToInputPx
            val wPx = r.w * coordToInputPx
            val hPx = r.h * coordToInputPx

            val x1 = ((((cxPx - wPx * 0.5f) - transform.padX) * invScale) * invFrameW).coerceIn(0f, 1f)
            val y1 = ((((cyPx - hPx * 0.5f) - transform.padY) * invScale) * invFrameH).coerceIn(0f, 1f)
            val x2 = ((((cxPx + wPx * 0.5f) - transform.padX) * invScale) * invFrameW).coerceIn(0f, 1f)
            val y2 = ((((cyPx + hPx * 0.5f) - transform.padY) * invScale) * invFrameH).coerceIn(0f, 1f)

            if (x2 - x1 <= 0.005f || y2 - y1 <= 0.005f) return@mapNotNull null

            Detection(
                label = r.label,
                score = r.score,
                x1 = x1,
                y1 = y1,
                x2 = x2,
                y2 = y2
            )
        }

        return Detector.nms(mapped, iouThreshold, classAgnostic = classAgnosticNms)
    }
}

/**
 * 2-of-3 temporal stabilizer for YOLO-World stair detections with hysteresis and
 * 1-frame fast-track when stairs appear close or low in the camera frame.
 */
class StairTemporalTracker(
    private val entryConf: Float = 0.28f,
    private val hysteresisMargin: Float = 0.06f
) {
    private data class Track(
        var lastDet: Detection,
        val hits: ArrayDeque<Boolean> = ArrayDeque(WINDOW_SIZE),
        var confirmed: Boolean = false,
        var missCount: Int = 0
    ) {
        fun recordHit(d: Detection) {
            lastDet = d
            missCount = 0
            if (hits.size >= WINDOW_SIZE) hits.removeFirst()
            hits.addLast(true)
        }

        fun recordMiss() {
            missCount++
            if (hits.size >= WINDOW_SIZE) hits.removeFirst()
            hits.addLast(false)
        }
    }

    private val tracks = ArrayList<Track>()

    @Synchronized
    fun update(rawStairs: List<Detection>): List<Detection> {
        val matched = HashSet<Int>()
        val unmatched = ArrayList<Detection>()
        val exitConf = (entryConf - hysteresisMargin).coerceAtLeast(0.15f)

        for (d in rawStairs.sortedByDescending { it.score }) {
            if (!HazardEngine.isStairLabel(d.label)) continue
            val idx = findBestTrack(d, matched)
            if (idx >= 0) {
                val track = tracks[idx]
                val req = if (track.confirmed) exitConf else entryConf
                if (d.score >= req) {
                    track.recordHit(d)
                    if (!track.confirmed && (isImmediateClose(d) || track.hits.count { it } >= CONFIRM_HITS)) {
                        track.confirmed = true
                    }
                    matched.add(idx)
                }
            } else if (d.score >= entryConf) {
                unmatched.add(d)
            }
        }

        val it = tracks.listIterator()
        while (it.hasNext()) {
            val idx = it.nextIndex()
            val track = it.next()
            if (idx !in matched) {
                track.recordMiss()
                if (track.missCount > MAX_HOLD_MISSES) it.remove()
            }
        }

        for (d in unmatched) {
            val t = Track(lastDet = d)
            t.recordHit(d)
            if (isImmediateClose(d)) t.confirmed = true
            tracks.add(t)
        }

        return tracks.filter { it.confirmed }.map { it.lastDet }
    }

    @Synchronized
    fun clear() {
        tracks.clear()
    }

    private fun findBestTrack(d: Detection, alreadyMatched: Set<Int>): Int {
        val rCx = (d.x1 + d.x2) * 0.5f
        val rCy = (d.y1 + d.y2) * 0.5f
        var bestIdx = -1
        var bestScore = 0f
        for (i in tracks.indices) {
            if (i in alreadyMatched) continue
            val t = tracks[i].lastDet
            val iou = Detector.iou(t, d)
            val dx = ((t.x1 + t.x2) * 0.5f) - rCx
            val dy = ((t.y1 + t.y2) * 0.5f) - rCy
            val distSq = dx * dx + dy * dy
            if (iou >= MATCH_IOU || distSq <= MATCH_CENTER_DIST_SQ) {
                val score = iou + (1f - distSq)
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }
        }
        return bestIdx
    }

    private fun isImmediateClose(d: Detection): Boolean {
        val h = d.y2 - d.y1
        val area = (d.x2 - d.x1) * h
        return h >= IMMEDIATE_CLOSE_HEIGHT || d.y2 >= IMMEDIATE_CLOSE_BOTTOM || area >= IMMEDIATE_CLOSE_AREA
    }

    companion object {
        const val WINDOW_SIZE = 3
        const val CONFIRM_HITS = 2
        const val MAX_HOLD_MISSES = 2
        const val IMMEDIATE_CLOSE_HEIGHT = 0.38f
        const val IMMEDIATE_CLOSE_BOTTOM = 0.84f
        const val IMMEDIATE_CLOSE_AREA = 0.22f
        private const val MATCH_IOU = 0.22f
        private const val MATCH_CENTER_DIST_SQ = 0.22f * 0.22f
    }
}
