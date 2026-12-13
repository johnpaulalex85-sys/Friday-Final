package dev.soloface.faces

internal fun match(query: FloatArray, people: Map<String,List<FloatArray>>): String? {
    val ranked = people.mapNotNull { (name, samples) ->
        val score = samples.maxOfOrNull { v ->
            require(v.size == query.size)
            var dot = 0f
            for (i in v.indices) dot += v[i] * query[i]
            dot
        } ?: return@mapNotNull null
        name to score
    }.sortedByDescending { it.second }
    val best = ranked.firstOrNull() ?: return null
    val next = ranked.getOrNull(1)?.second ?: -1f
    return best.first.takeIf { best.second >= 0.70f && best.second - next >= 0.08f }
}
