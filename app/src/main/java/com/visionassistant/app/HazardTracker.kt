package com.visionassistant.app

/**
 * Tracks custom hazards across frames with per-class entry thresholds, hysteresis,
 * majority-vote label smoothing, 2-of-3 confirmation, and 1-frame fast-track
 * for very large or very close stairs_down, curb, or pothole detections.
 */
class HazardTracker {

    private data class Track(
        var lastBox: Detection,
        val hits: ArrayDeque<String?> = ArrayDeque(WINDOW_SIZE),
        val labelVotes: ArrayDeque<String> = ArrayDeque(VOTE_WINDOW),
        var confirmed: Boolean = false,
        var missCount: Int = 0
    ) {
        fun recordHit(d: Detection) {
            lastBox = d
            missCount = 0
            if (hits.size >= WINDOW_SIZE) hits.removeFirst()
            hits.addLast(d.label)
            if (labelVotes.size >= VOTE_WINDOW) labelVotes.removeFirst()
            labelVotes.addLast(d.label)
        }

        fun recordMiss() {
            missCount++
            if (hits.size >= WINDOW_SIZE) hits.removeFirst()
            hits.addLast(null)
        }

        fun majorityLabel(): String {
            if (labelVotes.isEmpty()) return lastBox.label
            val counts = HashMap<String, Int>()
            for (lbl in labelVotes) counts[lbl] = (counts[lbl] ?: 0) + 1
            var best = lastBox.label
            var bestCount = -1
            // Iterate newest-to-oldest so ties prefer the most recent detection.
            for (i in labelVotes.size - 1 downTo 0) {
                val lbl = labelVotes.elementAt(i)
                val c = counts[lbl] ?: 0
                if (c > bestCount) {
                    bestCount = c
                    best = lbl
                }
            }
            return best
        }
    }

    private val tracks = ArrayList<Track>()

    @Synchronized
    fun update(rawDets: List<Detection>): List<Detection> {
        val matchedTrackIndices = HashSet<Int>()
        val unmatchedDets = ArrayList<Detection>()

        for (d in rawDets.sortedByDescending { it.score }) {
            val entryConf = entryThresholdFor(d.label)
            val exitConf = (entryConf - HYSTERESIS_MARGIN).coerceAtLeast(0.15f)

            val trackIdx = findBestTrack(d, matchedTrackIndices)
            if (trackIdx >= 0) {
                val track = tracks[trackIdx]
                val required = if (track.confirmed) exitConf else entryConf
                if (d.score >= required) {
                    track.recordHit(d)
                    if (!track.confirmed && (isImmediateCritical(d) || track.hits.count { it != null } >= CONFIRM_HITS)) {
                        track.confirmed = true
                    }
                    matchedTrackIndices.add(trackIdx)
                }
            } else if (d.score >= entryConf) {
                unmatchedDets.add(d)
            }
        }

        // Record misses on unmatched tracks and prune stale tracks.
        val it = tracks.listIterator()
        while (it.hasNext()) {
            val idx = it.nextIndex()
            val track = it.next()
            if (idx !in matchedTrackIndices) {
                track.recordMiss()
                if (track.missCount > MAX_HOLD_MISSES) {
                    it.remove()
                }
            }
        }

        // Spawn tracks for new unmatched detections.
        for (d in unmatchedDets) {
            val t = Track(lastBox = d)
            t.recordHit(d)
            if (isImmediateCritical(d)) {
                t.confirmed = true
            }
            tracks.add(t)
        }

        return tracks.filter { it.confirmed }.map { track ->
            val voted = track.majorityLabel()
            if (voted == track.lastBox.label) track.lastBox else track.lastBox.copy(label = voted)
        }
    }

    private fun findBestTrack(d: Detection, alreadyMatched: Set<Int>): Int {
        var bestIdx = -1
        var bestScore = 0f
        for (i in tracks.indices) {
            if (i in alreadyMatched) continue
            val t = tracks[i]
            if (!labelsCompatible(t.lastBox.label, d.label)) continue
            val iou = Detector.iou(t.lastBox, d)
            val distSq = centerDistSq(t.lastBox, d)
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

    private fun labelsCompatible(a: String, b: String): Boolean {
        if (a == b) return true
        // Allow stairs_up / stairs_down to share a track so majority vote stabilizes direction.
        return HazardEngine.isStairLabel(a) && HazardEngine.isStairLabel(b)
    }

    private fun centerDistSq(a: Detection, b: Detection): Float {
        val dx = ((a.x1 + a.x2) - (b.x1 + b.x2)) * 0.5f
        val dy = ((a.y1 + a.y2) - (b.y1 + b.y2)) * 0.5f
        return dx * dx + dy * dy
    }

    private fun isImmediateCritical(d: Detection): Boolean {
        if (d.label !in IMMEDIATE_ONE_FRAME_LABELS) return false
        val h = d.y2 - d.y1
        val area = (d.x2 - d.x1) * h
        return h >= IMMEDIATE_CLOSE_HEIGHT || d.y2 >= IMMEDIATE_CLOSE_BOTTOM || area >= IMMEDIATE_CLOSE_AREA
    }

    companion object {
        const val CONF_STAIRS_DOWN = 0.42f
        const val CONF_STAIRS_UP = 0.48f
        const val CONF_CURB = 0.45f
        const val CONF_POTHOLE = 0.45f
        const val CONF_AUTO_RICKSHAW = 0.45f
        const val DEFAULT_CONF = 0.45f
        const val HYSTERESIS_MARGIN = 0.08f

        const val WINDOW_SIZE = 3
        const val CONFIRM_HITS = 2
        const val VOTE_WINDOW = 5
        const val MAX_HOLD_MISSES = 2

        const val IMMEDIATE_CLOSE_HEIGHT = 0.38f
        const val IMMEDIATE_CLOSE_BOTTOM = 0.84f
        const val IMMEDIATE_CLOSE_AREA = 0.22f

        private const val MATCH_IOU = 0.25f
        private const val MATCH_CENTER_DIST_SQ = 0.20f * 0.20f

        private val IMMEDIATE_ONE_FRAME_LABELS = setOf("stairs_down", "curb", "pothole")

        val PER_CLASS_THRESHOLDS = mapOf(
            "stairs_down" to CONF_STAIRS_DOWN,
            "stairs_up" to CONF_STAIRS_UP,
            "curb" to CONF_CURB,
            "pothole" to CONF_POTHOLE,
            "auto_rickshaw" to CONF_AUTO_RICKSHAW
        )

        fun entryThresholdFor(label: String): Float = PER_CLASS_THRESHOLDS[label] ?: DEFAULT_CONF
    }
}
