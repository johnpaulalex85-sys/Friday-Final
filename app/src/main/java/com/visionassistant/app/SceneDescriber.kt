package com.visionassistant.app

/** Template-based scene description listing custom path hazards before other objects. */
object SceneDescriber {
    private val PRIORITY_CUSTOM = setOf("stairs", "stairs_up", "stairs_down", "curb", "pothole")

    private fun zone(d: Detection): String {
        val cx = (d.x1 + d.x2) / 2f
        return if (cx < 0.32f) "left" else if (cx > 0.68f) "right" else "ahead"
    }

    private fun plural(label: String) = when {
        label == "person" -> "people"
        label.endsWith("s") || label.endsWith("ch") || label.endsWith("sh") || label.endsWith("x") -> label + "es"
        else -> label + "s"
    }

    private fun count(label: String, n: Int): String {
        val spoken = label.replace('_', ' ')
        return if (n == 1) (if (spoken[0] in "aeiou") "an $spoken" else "a $spoken") else "$n ${plural(spoken)}"
    }

    private fun where(zones: List<String>): String {
        val names = zones.map { if (it == "ahead") "ahead" else "on your $it" }
        return when (names.size) {
            1 -> names[0]
            2 -> names.joinToString(" and ")
            else -> names.dropLast(1).joinToString(", ") + " and " + names.last()
        }
    }

    private fun hazardPhrase(label: String, zonesText: String): String = when (label) {
        "stairs_down" -> "Stairs going down $zonesText"
        "stairs_up" -> "Stairs going up $zonesText"
        "stairs" -> "Stairs $zonesText"
        "curb" -> "Kerb $zonesText"
        "pothole" -> "Hole in the ground $zonesText"
        else -> "${label.replace('_', ' ')} $zonesText"
    }

    fun describeCustomQuery(matches: List<Detection>): String {
        if (matches.isEmpty()) return "I don't see any."
        val order = listOf("left", "ahead", "right")
        val phrases = matches.groupBy { it.label }.entries
            .sortedByDescending { e -> e.value.maxOf { it.y2 } }
            .map { (label, list) ->
                val zones = list.map(::zone).distinct().sortedBy { order.indexOf(it) }
                val w = where(zones)
                when (label) {
                    "stairs_down" -> "I think there are stairs going down $w."
                    "stairs_up" -> "I think there are stairs going up $w."
                    "stairs" -> "I think there are stairs $w."
                    "curb" -> "Kerb $w."
                    "pothole" -> "Hole in the ground $w."
                    else -> "${label.replace('_', ' ')} $w."
                }
            }
        return phrases.joinToString(" ")
    }

    fun describe(dets: List<Detection>, wall: WallResult?): String {
        if (dets.isEmpty() && wall == null) return "I do not see anything notable in front of you."
        val order = listOf("left", "ahead", "right")
        val (priorityHazards, others) = dets.partition { it.label in PRIORITY_CUSTOM }

        val sb = StringBuilder()
        if (priorityHazards.isNotEmpty()) {
            val hazardPhrases = priorityHazards.groupBy { it.label }.entries
                .sortedByDescending { e -> e.value.maxOf { it.y2 } }
                .map { (label, list) ->
                    val zones = list.map(::zone).distinct().sortedBy { order.indexOf(it) }
                    hazardPhrase(label, where(zones))
                }
            sb.append(hazardPhrases.joinToString("; ")).append(". ")
        }

        val namedPeople = others.filter { it.label == "person" && !it.displayName.isNullOrBlank() }
        val unnamedOthers = others.filterNot { it.label == "person" && !it.displayName.isNullOrBlank() }
        if (namedPeople.isNotEmpty()) {
            val nameParts = namedPeople.groupBy { it.displayName!! }.entries
                .map { (name, list) ->
                    val zones = list.map(::zone).distinct().sortedBy { order.indexOf(it) }
                    "$name ${where(zones)}"
                }
            sb.append(nameParts.joinToString("; ")).append(". ")
        }

        val groups = unnamedOthers.groupBy { it.label }.entries
            .sortedByDescending { e -> e.value.maxOf { (it.x2 - it.x1) * (it.y2 - it.y1) } }
            .take(6)
        val parts = groups.map { (label, list) ->
            val zones = list.map(::zone).distinct().sortedBy { order.indexOf(it) }
            "${count(label, list.size)} ${where(zones)}"
        }
        if (parts.isNotEmpty()) sb.append("I think there is ").append(parts.joinToString("; ")).append(". ")
        if (wall != null) {
            sb.append(
                if (wall.coverage >= 0.65f) "There seems to be a wall very close ahead."
                else "There may be a wall ahead."
            )
        }
        return sb.toString().trim()
    }
}
