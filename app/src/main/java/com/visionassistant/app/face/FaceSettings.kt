package com.visionassistant.app.face

import android.content.Context
import org.json.JSONObject

/**
 * Calibrated settings and constants for face registration, quality gating,
 * alignment, and recognition. Loaded from assets/face_settings.json with safe defaults.
 */
data class FaceSettings(
    val modelName: String = DEFAULT_MODEL_NAME,
    val tAccept: Float = DEFAULT_T_ACCEPT,
    val tReject: Float = DEFAULT_T_REJECT,
    val margin: Float = DEFAULT_MARGIN,
    val regTargetSamples: Int = REG_TARGET_SAMPLES,
    val regRequiredFrontalSamples: Int = REG_REQUIRED_FRONTAL_SAMPLES,
    val regMinCaptureMs: Long = REG_MIN_CAPTURE_MS,
    val regMinSampleIntervalMs: Long = REG_MIN_SAMPLE_INTERVAL_MS,
    val regMaxSamplesPerPerson: Int = REG_MAX_SAMPLES_PER_PERSON,
    val regMinFaceWidthRatio: Float = REG_MIN_FACE_WIDTH_RATIO,
    val regMaxFaceWidthRatio: Float = REG_MAX_FACE_WIDTH_RATIO,
    val recogMinFaceWidthRatio: Float = RECOG_MIN_FACE_WIDTH_RATIO,
    val regCenterMin: Float = REG_CENTER_MIN,
    val regCenterMax: Float = REG_CENTER_MAX,
    val regFrontalMaxYaw: Float = REG_FRONTAL_MAX_YAW,
    val regFrontalMaxPitch: Float = REG_FRONTAL_MAX_PITCH,
    val regFrontalMaxRoll: Float = REG_FRONTAL_MAX_ROLL,
    val regTurnMinYaw: Float = REG_TURN_MIN_YAW,
    val regTurnMaxYaw: Float = REG_TURN_MAX_YAW,
    val recogMaxYaw: Float = RECOG_MAX_YAW,
    val recogMaxPitch: Float = RECOG_MAX_PITCH,
    val recogMaxRoll: Float = RECOG_MAX_ROLL,
    val secondFaceMaxAreaRatio: Float = SECOND_FACE_MAX_AREA_RATIO,
    val minLaplacianVariance: Float = MIN_LAPLACIAN_VARIANCE,
    val minFaceLuma: Float = MIN_FACE_LUMA,
    val maxFaceLuma: Float = MAX_FACE_LUMA,
    val minEyeOpenProb: Float = MIN_EYE_OPEN_PROB,
    val duplicateCosineThreshold: Float = DUPLICATE_COSINE_THRESHOLD,
    val recogTimeoutMs: Long = RECOG_TIMEOUT_MS,
    val recogFastDecideMs: Long = RECOG_FAST_DECIDE_MS,
    val recogTargetFrames: Int = RECOG_TARGET_FRAMES,
    val recogMaxFacesListed: Int = RECOG_MAX_FACES_LISTED,
    val pendingFaceTtlMs: Long = PENDING_FACE_TTL_MS,
    val voiceNameTimeoutMs: Long = VOICE_NAME_TIMEOUT_MS,
    val confirmTimeoutMs: Long = CONFIRM_TIMEOUT_MS,
    val maxNameTries: Int = MAX_NAME_TRIES
) {
    companion object {
        const val SETTINGS_ASSET = "face_settings.json"
        const val DEFAULT_MODEL_NAME = "mobilefacenet.tflite"

        const val DEFAULT_T_ACCEPT = 0.60f
        const val DEFAULT_T_REJECT = 0.45f
        const val DEFAULT_MARGIN = 0.05f

        const val REG_TARGET_SAMPLES = 6
        const val REG_REQUIRED_FRONTAL_SAMPLES = 3
        const val REG_MIN_CAPTURE_MS = 3_500L
        const val REG_MIN_SAMPLE_INTERVAL_MS = 450L
        const val REG_MAX_SAMPLES_PER_PERSON = 10

        const val REG_MIN_FACE_WIDTH_RATIO = 0.25f
        const val REG_MAX_FACE_WIDTH_RATIO = 0.85f
        const val RECOG_MIN_FACE_WIDTH_RATIO = 0.15f
        const val REG_CENTER_MIN = 0.20f
        const val REG_CENTER_MAX = 0.80f

        const val REG_FRONTAL_MAX_YAW = 20f
        const val REG_FRONTAL_MAX_PITCH = 15f
        const val REG_FRONTAL_MAX_ROLL = 25f
        const val REG_TURN_MIN_YAW = 12f
        const val REG_TURN_MAX_YAW = 28f

        const val RECOG_MAX_YAW = 28f
        const val RECOG_MAX_PITCH = 22f
        const val RECOG_MAX_ROLL = 28f

        const val SECOND_FACE_MAX_AREA_RATIO = 0.40f
        const val MIN_LAPLACIAN_VARIANCE = 35f
        const val MIN_FACE_LUMA = 60f
        const val MAX_FACE_LUMA = 200f
        const val MIN_EYE_OPEN_PROB = 0.30f
        const val DUPLICATE_COSINE_THRESHOLD = 0.988f

        const val RECOG_TIMEOUT_MS = 6_000L
        const val RECOG_FAST_DECIDE_MS = 2_400L
        const val RECOG_TARGET_FRAMES = 5
        const val RECOG_MAX_FACES_LISTED = 4

        const val PENDING_FACE_TTL_MS = 60_000L
        const val VOICE_NAME_TIMEOUT_MS = 8_000L
        const val CONFIRM_TIMEOUT_MS = 10_000L
        const val MAX_NAME_TRIES = 3

        fun load(context: Context): FaceSettings {
            return try {
                val raw = context.assets.open(SETTINGS_ASSET).bufferedReader().use { it.readText() }
                val json = JSONObject(raw)
                FaceSettings(
                    tAccept = json.optDouble("t_accept", DEFAULT_T_ACCEPT.toDouble()).toFloat(),
                    tReject = json.optDouble("t_reject", DEFAULT_T_REJECT.toDouble()).toFloat(),
                    margin = json.optDouble("margin", DEFAULT_MARGIN.toDouble()).toFloat(),
                    regTargetSamples = json.optInt("reg_target_samples", REG_TARGET_SAMPLES),
                    regMinCaptureMs = json.optLong("reg_min_capture_ms", REG_MIN_CAPTURE_MS),
                    regMaxSamplesPerPerson = json.optInt("reg_max_samples_per_person", REG_MAX_SAMPLES_PER_PERSON),
                    regMinFaceWidthRatio = json.optDouble("reg_min_face_width_ratio", REG_MIN_FACE_WIDTH_RATIO.toDouble()).toFloat(),
                    recogMinFaceWidthRatio = json.optDouble("recog_min_face_width_ratio", RECOG_MIN_FACE_WIDTH_RATIO.toDouble()).toFloat(),
                    minLaplacianVariance = json.optDouble("min_laplacian_variance", MIN_LAPLACIAN_VARIANCE.toDouble()).toFloat(),
                    minFaceLuma = json.optDouble("min_face_luma", MIN_FACE_LUMA.toDouble()).toFloat(),
                    maxFaceLuma = json.optDouble("max_face_luma", MAX_FACE_LUMA.toDouble()).toFloat()
                )
            } catch (_: Exception) {
                FaceSettings()
            }
        }
    }
}
