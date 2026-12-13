package com.visionassistant.app.face

import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

enum class PoseTarget {
    FRONTAL,
    TURN_LEFT,
    TURN_RIGHT,
    ANY_RECOGNITION
}

enum class QualityRejectReason {
    NO_FACE,
    TWO_FACES,
    TOO_FAR,
    TOO_CLOSE,
    OFF_CENTER_LEFT,
    OFF_CENTER_RIGHT,
    OFF_CENTER_VERTICAL,
    TOO_DARK,
    TOO_BRIGHT,
    BLURRY,
    EYES_CLOSED,
    HEAD_TURNED,
    NEED_TURN_LEFT,
    NEED_TURN_RIGHT
}

data class FaceObservation(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val yawDeg: Float,
    val pitchDeg: Float,
    val rollDeg: Float,
    val leftEyeX: Float?,
    val leftEyeY: Float?,
    val rightEyeX: Float?,
    val rightEyeY: Float?,
    val leftEyeOpenProb: Float?,
    val rightEyeOpenProb: Float?,
    val sharpness: Float,
    val meanLuma: Float
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val area: Float get() = width * height
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
}

data class QualityAssessment(
    val accepted: Boolean,
    val face: FaceObservation?,
    val rejectReason: QualityRejectReason?,
    val qualityScore: Float
)

/**
 * Pure-Kotlin quality gate for registration and recognition frames.
 */
object FaceQualityGate {

    fun evaluate(
        faces: List<FaceObservation>,
        frameWidth: Int,
        frameHeight: Int,
        poseTarget: PoseTarget,
        settings: FaceSettings = FaceSettings(),
        enforceSingleDominantFace: Boolean = true
    ): QualityAssessment {
        if (faces.isEmpty()) {
            return QualityAssessment(false, null, QualityRejectReason.NO_FACE, 0f)
        }

        val sorted = faces.sortedByDescending { it.area }
        val primary = sorted[0]
        if (enforceSingleDominantFace && sorted.size >= 2) {
            val second = sorted[1]
            if (primary.area <= 0f || second.area >= primary.area * settings.secondFaceMaxAreaRatio) {
                return QualityAssessment(false, primary, QualityRejectReason.TWO_FACES, 0f)
            }
        }

        return evaluateSingleFace(primary, frameWidth, frameHeight, poseTarget, settings)
    }

    fun evaluateSingleFace(
        face: FaceObservation,
        frameWidth: Int,
        frameHeight: Int,
        poseTarget: PoseTarget,
        settings: FaceSettings = FaceSettings()
    ): QualityAssessment {
        val fw = frameWidth.coerceAtLeast(1).toFloat()
        val fh = frameHeight.coerceAtLeast(1).toFloat()
        val widthRatio = face.width / fw
        val cxRatio = face.centerX / fw
        val cyRatio = face.centerY / fh

        val minWidth = if (poseTarget == PoseTarget.ANY_RECOGNITION) {
            settings.recogMinFaceWidthRatio
        } else {
            settings.regMinFaceWidthRatio
        }

        if (widthRatio < minWidth) {
            return QualityAssessment(false, face, QualityRejectReason.TOO_FAR, 0f)
        }
        if (poseTarget != PoseTarget.ANY_RECOGNITION && widthRatio > settings.regMaxFaceWidthRatio) {
            return QualityAssessment(false, face, QualityRejectReason.TOO_CLOSE, 0f)
        }

        if (cxRatio < settings.regCenterMin) {
            return QualityAssessment(false, face, QualityRejectReason.OFF_CENTER_LEFT, 0f)
        }
        if (cxRatio > settings.regCenterMax) {
            return QualityAssessment(false, face, QualityRejectReason.OFF_CENTER_RIGHT, 0f)
        }
        if (cyRatio < settings.regCenterMin || cyRatio > settings.regCenterMax) {
            return QualityAssessment(false, face, QualityRejectReason.OFF_CENTER_VERTICAL, 0f)
        }

        if (face.meanLuma < settings.minFaceLuma) {
            return QualityAssessment(false, face, QualityRejectReason.TOO_DARK, 0f)
        }
        if (face.meanLuma > settings.maxFaceLuma) {
            return QualityAssessment(false, face, QualityRejectReason.TOO_BRIGHT, 0f)
        }

        if (face.sharpness < settings.minLaplacianVariance) {
            return QualityAssessment(false, face, QualityRejectReason.BLURRY, 0f)
        }

        val leftEyeClosed = face.leftEyeOpenProb != null && face.leftEyeOpenProb < settings.minEyeOpenProb
        val rightEyeClosed = face.rightEyeOpenProb != null && face.rightEyeOpenProb < settings.minEyeOpenProb
        if (leftEyeClosed && rightEyeClosed) {
            return QualityAssessment(false, face, QualityRejectReason.EYES_CLOSED, 0f)
        }

        val absYaw = abs(face.yawDeg)
        val absPitch = abs(face.pitchDeg)
        val absRoll = abs(face.rollDeg)

        when (poseTarget) {
            PoseTarget.FRONTAL -> {
                if (absYaw > settings.regFrontalMaxYaw ||
                    absPitch > settings.regFrontalMaxPitch ||
                    absRoll > settings.regFrontalMaxRoll
                ) {
                    return QualityAssessment(false, face, QualityRejectReason.HEAD_TURNED, 0f)
                }
            }
            PoseTarget.TURN_LEFT -> {
                if (absPitch > settings.regFrontalMaxPitch + 5f || absRoll > settings.regFrontalMaxRoll) {
                    return QualityAssessment(false, face, QualityRejectReason.HEAD_TURNED, 0f)
                }
                if (absYaw < settings.regTurnMinYaw || absYaw > settings.regTurnMaxYaw + 5f) {
                    return QualityAssessment(false, face, QualityRejectReason.NEED_TURN_LEFT, 0f)
                }
            }
            PoseTarget.TURN_RIGHT -> {
                if (absPitch > settings.regFrontalMaxPitch + 5f || absRoll > settings.regFrontalMaxRoll) {
                    return QualityAssessment(false, face, QualityRejectReason.HEAD_TURNED, 0f)
                }
                if (absYaw < settings.regTurnMinYaw || absYaw > settings.regTurnMaxYaw + 5f) {
                    return QualityAssessment(false, face, QualityRejectReason.NEED_TURN_RIGHT, 0f)
                }
            }
            PoseTarget.ANY_RECOGNITION -> {
                if (absYaw > settings.recogMaxYaw ||
                    absPitch > settings.recogMaxPitch ||
                    absRoll > settings.recogMaxRoll
                ) {
                    return QualityAssessment(false, face, QualityRejectReason.HEAD_TURNED, 0f)
                }
            }
        }

        val sharpScore = (face.sharpness / (settings.minLaplacianVariance * 4f)).coerceIn(0f, 1f)
        val sizeScore = ((widthRatio - minWidth) / (0.60f - minWidth).coerceAtLeast(0.1f)).coerceIn(0f, 1f)
        val centerDist = abs(cxRatio - 0.5f) + abs(cyRatio - 0.5f)
        val centerScore = (1f - centerDist / 0.6f).coerceIn(0f, 1f)
        val lumaMid = (settings.minFaceLuma + settings.maxFaceLuma) * 0.5f
        val lumaHalf = ((settings.maxFaceLuma - settings.minFaceLuma) * 0.5f).coerceAtLeast(1f)
        val lumaScore = (1f - abs(face.meanLuma - lumaMid) / lumaHalf).coerceIn(0f, 1f)
        val poseScore = (1f - (absYaw / 35f + absPitch / 25f + absRoll / 35f) / 3f).coerceIn(0f, 1f)

        val quality = (0.40f * sharpScore + 0.20f * sizeScore + 0.15f * centerScore + 0.15f * lumaScore + 0.10f * poseScore)
            .coerceIn(0f, 1f)
        return QualityAssessment(true, face, null, quality)
    }

    /**
     * Computes variance of the 4-neighbor discrete Laplacian on a grayscale buffer [0..255].
     */
    fun laplacianVariance(gray: FloatArray, width: Int, height: Int): Float {
        if (width < 3 || height < 3 || gray.size < width * height) return 0f
        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in 1 until height - 1) {
            val row = y * width
            for (x in 1 until width - 1) {
                val i = row + x
                val lap = (gray[i - width] + gray[i + width] + gray[i - 1] + gray[i + 1] - 4f * gray[i]).toDouble()
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        if (count == 0) return 0f
        val mean = sum / count
        return max(0.0, sumSq / count - mean * mean).toFloat()
    }
}

sealed class NameValidationResult {
    data class Valid(val formattedName: String) : NameValidationResult()
    data class Invalid(val reason: NameInvalidReason) : NameValidationResult()
}

enum class NameInvalidReason {
    EMPTY,
    TOO_LONG,
    INVALID_CHARS
}

/**
 * Validates and formats person names per N4:
 * 1..40 characters; letters, spaces, hyphens, apostrophes; trimmed; title case.
 */
object NameValidator {
    const val MIN_LENGTH = 1
    const val MAX_LENGTH = 40

    fun validate(raw: String): NameValidationResult {
        val collapsed = raw.trim().replace(Regex("\\s+"), " ")
        if (collapsed.isEmpty()) return NameValidationResult.Invalid(NameInvalidReason.EMPTY)
        if (collapsed.length > MAX_LENGTH) return NameValidationResult.Invalid(NameInvalidReason.TOO_LONG)

        var hasLetter = false
        for (ch in collapsed) {
            when {
                ch.isLetter() -> hasLetter = true
                ch == ' ' || ch == '-' || ch == '\'' || ch == '’' -> Unit
                else -> return NameValidationResult.Invalid(NameInvalidReason.INVALID_CHARS)
            }
        }
        if (!hasLetter) return NameValidationResult.Invalid(NameInvalidReason.INVALID_CHARS)

        return NameValidationResult.Valid(toTitleCase(collapsed))
    }

    fun toTitleCase(input: String): String {
        val sb = StringBuilder(input.length)
        var capitalizeNext = true
        for (ch in input) {
            if (ch.isLetter()) {
                sb.append(
                    if (capitalizeNext) ch.titlecase(Locale.ROOT)
                    else ch.lowercase(Locale.ROOT)
                )
                capitalizeNext = false
            } else {
                sb.append(ch)
                capitalizeNext = (ch == ' ' || ch == '-' || ch == '\'' || ch == '’')
            }
        }
        return sb.toString()
    }

    fun spellOut(name: String): String =
        name.mapNotNull { ch ->
            when {
                ch.isLetter() -> ch.uppercase(Locale.ROOT)
                ch == ' ' -> "space"
                ch == '-' -> "hyphen"
                ch == '\'' || ch == '’' -> "apostrophe"
                else -> null
            }
        }.joinToString(", ")
}
