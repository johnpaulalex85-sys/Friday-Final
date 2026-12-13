package com.visionassistant.app.face

import kotlin.math.sqrt

enum class MatchConfidence {
    SURE,
    POSSIBLE,
    UNKNOWN
}

data class FaceSample(
    val embedding: FloatArray,
    val quality: Float
)

data class PersonRecord(
    val name: String,
    val modelName: String,
    val embeddingDim: Int,
    val samples: List<FaceSample>,
    val prototype: FloatArray
)

data class MatchDecision(
    val name: String?,
    val confidence: MatchConfidence,
    val bestScore: Float,
    val secondBestScore: Float
)

/**
 * Pure-Kotlin face embedding matcher implementing prototype + best-sample comparison,
 * margin check over the second-best person, and multi-frame voting.
 */
object FaceMatcher {

    fun cosine(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return -1f
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        return dot
    }

    fun l2Normalize(v: FloatArray): FloatArray {
        var sumSq = 0f
        for (x in v) sumSq += x * x
        val norm = sqrt(sumSq).coerceAtLeast(1e-6f)
        return FloatArray(v.size) { v[it] / norm }
    }

    fun computePrototype(samples: List<FaceSample>): FloatArray {
        if (samples.isEmpty()) return FloatArray(0)
        val dim = samples[0].embedding.size
        val acc = FloatArray(dim)
        for (s in samples) {
            if (s.embedding.size != dim) continue
            for (i in 0 until dim) acc[i] += s.embedding[i]
        }
        return l2Normalize(acc)
    }

    fun scorePerson(emb: FloatArray, person: PersonRecord): Float {
        if (person.embeddingDim != emb.size) return -1f
        var best = if (person.prototype.size == emb.size) cosine(emb, person.prototype) else -1f
        for (s in person.samples) {
            if (s.embedding.size == emb.size) {
                val sc = cosine(emb, s.embedding)
                if (sc > best) best = sc
            }
        }
        return best
    }

    fun matchEmbedding(
        emb: FloatArray,
        people: List<PersonRecord>,
        settings: FaceSettings = FaceSettings()
    ): MatchDecision {
        val compatible = people.filter {
            it.embeddingDim == emb.size && it.modelName == settings.modelName
        }
        if (compatible.isEmpty() || emb.isEmpty()) {
            return MatchDecision(null, MatchConfidence.UNKNOWN, 0f, 0f)
        }

        var bestName: String? = null
        var bestScore = -1f
        var secondBest = -1f

        for (p in compatible) {
            val sc = scorePerson(emb, p)
            if (sc > bestScore) {
                secondBest = bestScore
                bestScore = sc
                bestName = p.name
            } else if (sc > secondBest) {
                secondBest = sc
            }
        }

        return applyDecisionRule(bestName, bestScore, secondBest, settings)
    }

    fun voteFrames(
        frameEmbeddings: List<FloatArray>,
        people: List<PersonRecord>,
        settings: FaceSettings = FaceSettings()
    ): MatchDecision {
        if (frameEmbeddings.isEmpty() || people.isEmpty()) {
            return MatchDecision(null, MatchConfidence.UNKNOWN, 0f, 0f)
        }
        val compatible = people.filter {
            it.embeddingDim == frameEmbeddings[0].size && it.modelName == settings.modelName
        }
        if (compatible.isEmpty()) {
            return MatchDecision(null, MatchConfidence.UNKNOWN, 0f, 0f)
        }

        val scoreSums = HashMap<String, Float>()
        val votes = HashMap<String, Int>()
        for (emb in frameEmbeddings) {
            val perPerson = compatible.map { p -> p.name to scorePerson(emb, p) }
            val frameTop = perPerson.maxByOrNull { it.second }
            if (frameTop != null && frameTop.second >= settings.tReject) {
                votes[frameTop.first] = (votes[frameTop.first] ?: 0) + 1
            }
            for ((name, sc) in perPerson) {
                scoreSums[name] = (scoreSums[name] ?: 0f) + sc
            }
        }

        val n = frameEmbeddings.size.toFloat()
        val avgScores = compatible.map { p -> p.name to ((scoreSums[p.name] ?: 0f) / n) }
            .sortedByDescending { it.second }

        val topByVotes = votes.entries.maxByOrNull { e -> e.value * 10f + ((scoreSums[e.key] ?: 0f) / n) }?.key
        val bestName = topByVotes ?: avgScores.firstOrNull()?.first
        val bestScore = avgScores.firstOrNull { it.first == bestName }?.second ?: 0f
        val secondBest = avgScores.firstOrNull { it.first != bestName }?.second ?: -1f

        return applyDecisionRule(bestName, bestScore, secondBest, settings)
    }

    fun applyDecisionRule(
        bestName: String?,
        bestScore: Float,
        secondBestScore: Float,
        settings: FaceSettings
    ): MatchDecision {
        if (bestName == null || bestScore < settings.tReject) {
            return MatchDecision(null, MatchConfidence.UNKNOWN, bestScore.coerceAtLeast(0f), secondBestScore.coerceAtLeast(0f))
        }
        val marginOk = secondBestScore < 0f || (bestScore - secondBestScore) >= settings.margin
        val confidence = if (bestScore >= settings.tAccept && marginOk) {
            MatchConfidence.SURE
        } else {
            MatchConfidence.POSSIBLE
        }
        return MatchDecision(bestName, confidence, bestScore, secondBestScore.coerceAtLeast(0f))
    }
}
