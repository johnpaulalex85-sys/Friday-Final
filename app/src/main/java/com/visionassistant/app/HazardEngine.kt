package com.visionassistant.app

import com.visionassistant.stairs.StairDirection
import com.visionassistant.stairs.StairVerdict

data class Alert(
    val message: String,
    val urgent: Boolean,
    val zone: String = "ahead",
    val isStair: Boolean = false,
    val label: String = "",
    val isCustomHazard: Boolean = false,
    val displayName: String? = null
)

/**
 * Port of the backend's corridor + cooldown logic, extended with custom hazards
 * (stairs_up, stairs_down, curb, pothole, auto_rickshaw), COCO overlap suppression,
 * and visual danger holds.
 */
class HazardEngine(
    private val leftRatio: Float = 0.32f,
    private val rightRatio: Float = 0.68f,
    private val cooldownMs: Long = 3500,
    private val urgentCooldownMs: Long = 2000
) {
    private val hazards = setOf(
        "person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
        "bench", "chair", "couch", "bed", "dining table", "potted plant",
        "dog", "cat", "horse", "fire hydrant", "stop sign", "suitcase", "backpack",
        "tv", "refrigerator", "toilet", "sink", "umbrella",
        "stairs", "stairs_up", "stairs_down", "curb", "pothole", "auto_rickshaw"
    )
    private val lastSpoken = HashMap<String, Long>()

    private data class DangerHold(
        val label: String,
        var cx: Float,
        var cy: Float,
        var x1: Float,
        var y1: Float,
        var x2: Float,
        var y2: Float,
        var danger: DangerLevel,
        var expiresAtMs: Long
    )

    private data class SpokenHold(val danger: DangerLevel, val expiresAtMs: Long)

    private val activeHolds = ArrayList<DangerHold>()
    private val spokenHolds = HashMap<String, SpokenHold>()
    private var wallHoldLevel = DangerLevel.NONE
    private var wallHoldUntilMs = 0L

    private fun zoneOf(d: Detection): String {
        val cx = (d.x1 + d.x2) / 2f
        return when {
            cx < leftRatio -> "left"
            cx > rightRatio -> "right"
            else -> "ahead"
        }
    }

    private fun proximityLevel(d: Detection): Int {
        if (d.label !in hazards) return 0
        val height = d.y2 - d.y1
        return when {
            isStairLabel(d.label) -> when {
                (height >= STAIR_VERY_CLOSE_HEIGHT && d.y2 >= STAIR_VERY_CLOSE_BOTTOM) ||
                    height >= 0.55f -> 2
                height >= STAIR_CLOSE_HEIGHT || d.y2 >= STAIR_CLOSE_BOTTOM -> 1
                else -> 0
            }
            d.label == "curb" || d.label == "pothole" -> when {
                (height >= GROUND_VERY_CLOSE_HEIGHT && d.y2 >= GROUND_VERY_CLOSE_BOTTOM) ||
                    d.y2 >= 0.92f -> 2
                height >= GROUND_CLOSE_HEIGHT || d.y2 >= GROUND_CLOSE_BOTTOM -> 1
                else -> 0
            }
            else -> {
                val area = (d.x2 - d.x1) * height
                when {
                    area > 0.30f || height > 0.75f -> 2
                    area > 0.08f || height > 0.45f -> 1
                    else -> 0
                }
            }
        }
    }

    private fun isUrgent(d: Detection, level: Int, zone: String): Boolean {
        val isDown = d.label == "stairs_down"
        return when {
            isDown -> (level >= 1 && zone == "ahead") || level == 2
            else -> level == 2 && zone == "ahead"
        }
    }

    private fun priorityBonus(label: String): Float = when (label) {
        "stairs_down" -> 40f
        "stairs_up", "stairs" -> 35f
        "pothole" -> 30f
        "curb" -> 28f
        "auto_rickshaw" -> 8f
        else -> 0f
    }

    fun suppressCocoFalseBenchForStairs(
        cocoDets: List<Detection>,
        customHazards: List<Detection>
    ): List<Detection> {
        val stairs = customHazards.filter { isStairLabel(it.label) }
        if (stairs.isEmpty() || cocoDets.isEmpty()) return cocoDets
        return cocoDets.filterNot { coco ->
            if (coco.label !in COCO_STAIR_CONFUSIONS) return@filterNot false
            val cocoArea = ((coco.x2 - coco.x1) * (coco.y2 - coco.y1)).coerceAtLeast(1e-6f)
            stairs.any { s ->
                val iw = minOf(coco.x2, s.x2) - maxOf(coco.x1, s.x1)
                val ih = minOf(coco.y2, s.y2) - maxOf(coco.y1, s.y1)
                if (iw <= 0f || ih <= 0f) false
                else {
                    val inter = iw * ih
                    Detector.iou(coco, s) > 0.15f || (inter / cocoArea) >= 0.30f
                }
            }
        }
    }

    fun notifySpoken(alert: Alert, nowMs: Long) {
        val level = if (alert.urgent) DangerLevel.VERY_CLOSE else DangerLevel.CLOSE
        val expiry = nowMs + DANGER_HOLD_MS
        if (alert.label == "wall") {
            wallHoldLevel = maxDanger(wallHoldLevel, level)
            wallHoldUntilMs = maxOf(wallHoldUntilMs, expiry)
            return
        }
        val key = alert.label + alert.zone
        val prev = spokenHolds[key]
        val merged = if (prev != null && prev.expiresAtMs >= nowMs) maxDanger(prev.danger, level) else level
        spokenHolds[key] = SpokenHold(merged, expiry)
    }

    fun wallDanger(wall: WallResult?, nowMs: Long): DangerLevel {
        if (wall != null) {
            val level = if (wall.coverage >= 0.65f) DangerLevel.VERY_CLOSE else DangerLevel.CLOSE
            wallHoldLevel = level
            wallHoldUntilMs = nowMs + DANGER_HOLD_MS
            return level
        }
        if (nowMs <= wallHoldUntilMs) return wallHoldLevel
        wallHoldLevel = DangerLevel.NONE
        return DangerLevel.NONE
    }

    fun annotateDanger(dets: List<Detection>, nowMs: Long): List<Detection> {
        activeHolds.removeAll { it.expiresAtMs < nowMs }
        val spokenIt = spokenHolds.entries.iterator()
        while (spokenIt.hasNext()) {
            if (spokenIt.next().value.expiresAtMs < nowMs) spokenIt.remove()
        }

        if (dets.isEmpty()) return dets

        return dets.map { d ->
            if (d.label !in hazards) return@map d

            val level = proximityLevel(d)
            val zone = zoneOf(d)
            var current = when (level) {
                2 -> DangerLevel.VERY_CLOSE
                1 -> DangerLevel.CLOSE
                else -> DangerLevel.NONE
            }
            if (d.danger.ordinal > current.ordinal) current = d.danger

            val spoken = spokenHolds[d.label + zone]
            if (spoken != null && spoken.expiresAtMs >= nowMs) {
                current = maxDanger(current, spoken.danger)
            }

            val cx = (d.x1 + d.x2) / 2f
            val cy = (d.y1 + d.y2) / 2f
            val hold = findMatchingHold(d, cx, cy)

            val finalDanger = if (current != DangerLevel.NONE) {
                if (hold != null) {
                    hold.cx = cx; hold.cy = cy
                    hold.x1 = d.x1; hold.y1 = d.y1; hold.x2 = d.x2; hold.y2 = d.y2
                    hold.danger = current
                    hold.expiresAtMs = nowMs + DANGER_HOLD_MS
                } else {
                    activeHolds.add(
                        DangerHold(d.label, cx, cy, d.x1, d.y1, d.x2, d.y2, current, nowMs + DANGER_HOLD_MS)
                    )
                }
                current
            } else if (hold != null) {
                // Keep red for the remaining hold window without extending expiry so flicker is avoided.
                hold.cx = cx; hold.cy = cy
                hold.x1 = d.x1; hold.y1 = d.y1; hold.x2 = d.x2; hold.y2 = d.y2
                hold.danger
            } else {
                DangerLevel.NONE
            }

            if (finalDanger == d.danger) d else d.copy(danger = finalDanger)
        }
    }

    private fun findMatchingHold(d: Detection, cx: Float, cy: Float): DangerHold? {
        var best: DangerHold? = null
        var bestDistSq = CENTER_MATCH_DIST_SQ
        for (i in activeHolds.indices) {
            val h = activeHolds[i]
            if (h.label != d.label) continue
            val dx = h.cx - cx
            val dy = h.cy - cy
            val distSq = dx * dx + dy * dy
            if (distSq < bestDistSq || iou(h, d) > 0.20f) {
                bestDistSq = distSq
                best = h
            }
        }
        return best
    }

    private fun iou(h: DangerHold, d: Detection): Float {
        val iw = minOf(h.x2, d.x2) - maxOf(h.x1, d.x1)
        val ih = minOf(h.y2, d.y2) - maxOf(h.y1, d.y1)
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        val ua = (h.x2 - h.x1) * (h.y2 - h.y1) + (d.x2 - d.x1) * (d.y2 - d.y1) - inter
        return if (ua <= 0f) 0f else inter / ua
    }

    private fun maxDanger(a: DangerLevel, b: DangerLevel): DangerLevel =
        if (a.ordinal >= b.ordinal) a else b

    fun evaluateWall(wall: WallResult, nowMs: Long): Alert? {
        val urgent = wall.coverage >= 0.65f
        val wait = if (urgent) urgentCooldownMs else cooldownMs
        if (nowMs - (lastSpoken["wall"] ?: 0L) < wait) return null
        lastSpoken["wall"] = nowMs
        return Alert(
            if (urgent) "Stop. Wall ahead" else "There seems to be a wall ahead",
            urgent,
            "ahead",
            isStair = false,
            label = "wall"
        )
    }

    fun evaluateStairVerdict(verdict: StairVerdict, nowMs: Long): Alert? {
        if (!verdict.stairs) return null
        val label = when (verdict.direction) {
            StairDirection.DOWN -> "stairs_down"
            StairDirection.UP -> "stairs_up"
            StairDirection.UNKNOWN -> "stairs"
        }
        val urgent = verdict.direction == StairDirection.DOWN
        val wait = if (urgent) urgentCooldownMs else cooldownMs
        val key = "${label}ahead"
        val anyStairRecent = listOf("stairs_downahead", "stairs_upahead", "stairsahead")
            .any { nowMs - (lastSpoken[it] ?: 0L) < wait }
        if (anyStairRecent) return null
        lastSpoken[key] = nowMs
        return Alert(
            message = verdict.message,
            urgent = urgent,
            zone = "ahead",
            isStair = true,
            label = label,
            isCustomHazard = true
        )
    }

    private class Candidate(val d: Detection, val zone: String, val level: Int, val priority: Float)

    fun evaluate(dets: List<Detection>, nowMs: Long): Alert? {
        val candidates = dets.mapNotNull { d ->
            val level = proximityLevel(d)
            if (level == 0) return@mapNotNull null
            val zone = zoneOf(d)
            val inPath = if (zone == "ahead") 10f else 0f
            val bonus = priorityBonus(d.label)
            Candidate(d, zone, level, bonus + inPath + level * 3f + d.score)
        }
        val top = candidates.maxByOrNull { it.priority } ?: return null

        val urgent = isUrgent(top.d, top.level, top.zone)
        val label = top.d.label
        val isStair = isStairLabel(label)
        val isCustom = isCustomHazardLabel(label)

        val key = label + top.zone
        val wait = if (urgent) urgentCooldownMs else cooldownMs
        if (nowMs - (lastSpoken[key] ?: 0L) < wait) return null
        lastSpoken[key] = nowMs

        val where = if (top.zone == "ahead") "ahead" else "on your ${top.zone}"
        val personName = if (label == "person") top.d.displayName?.takeIf { it.isNotBlank() } else null
        val msg = when (label) {
            "stairs_down" -> if (urgent) "Stop. Stairs going down $where." else "I think there are stairs going down $where."
            "stairs_up" -> if (urgent) "Stop. Stairs going up $where." else "I think there are stairs going up $where."
            "stairs" -> if (urgent) "Stop. Stairs $where." else "I think there are stairs $where."
            "curb" -> if (urgent) "Stop. Kerb $where." else "Kerb $where."
            "pothole" -> if (urgent) "Stop. Hole in the ground $where." else "Hole in the ground $where."
            else -> if (personName != null) {
                when {
                    urgent -> "Stop. $personName $where"
                    top.level == 2 -> "$personName $where, very close"
                    else -> "$personName $where, close"
                }
            } else {
                val spokenLabel = label.replace('_', ' ')
                val article = if (spokenLabel[0] in "aeiou") "an" else "a"
                when {
                    urgent -> "Stop. $spokenLabel $where"
                    top.level == 2 -> "I think there is $article $spokenLabel $where, very close"
                    else -> "I think there is $article $spokenLabel $where, close"
                }
            }
        }
        return Alert(
            msg,
            urgent,
            top.zone,
            isStair = isStair,
            label = label,
            isCustomHazard = isCustom,
            displayName = personName
        )
    }

    companion object {
        const val DANGER_HOLD_MS = 1000L
        private const val CENTER_MATCH_DIST_SQ = 0.18f * 0.18f

        const val STAIR_CLOSE_HEIGHT = 0.22f
        const val STAIR_CLOSE_BOTTOM = 0.70f
        const val STAIR_VERY_CLOSE_HEIGHT = 0.42f
        const val STAIR_VERY_CLOSE_BOTTOM = 0.86f

        const val GROUND_CLOSE_HEIGHT = 0.14f
        const val GROUND_CLOSE_BOTTOM = 0.72f
        const val GROUND_VERY_CLOSE_HEIGHT = 0.28f
        const val GROUND_VERY_CLOSE_BOTTOM = 0.86f

        private val COCO_STAIR_CONFUSIONS = setOf("bench", "chair", "couch")
        private val CUSTOM_HAZARD_LABELS = setOf("stairs", "stairs_up", "stairs_down", "curb", "pothole", "auto_rickshaw")

        fun isStairLabel(label: String): Boolean = label == "stairs_up" || label == "stairs_down" || label == "stairs"
        fun isCustomHazardLabel(label: String): Boolean = label in CUSTOM_HAZARD_LABELS
    }
}
