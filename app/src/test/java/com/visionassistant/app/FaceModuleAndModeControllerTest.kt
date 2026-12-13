package com.visionassistant.app

import com.visionassistant.app.face.FaceAligner
import com.visionassistant.app.face.FaceCipher
import com.visionassistant.app.face.FaceMatcher
import com.visionassistant.app.face.FaceObservation
import com.visionassistant.app.face.FaceQualityGate
import com.visionassistant.app.face.FaceSample
import com.visionassistant.app.face.FaceSettings
import com.visionassistant.app.face.FaceStore
import com.visionassistant.app.face.MatchConfidence
import com.visionassistant.app.face.NameInvalidReason
import com.visionassistant.app.face.NameValidationResult
import com.visionassistant.app.face.NameValidator
import com.visionassistant.app.face.PersonRecord
import com.visionassistant.app.face.PoseTarget
import com.visionassistant.app.face.QualityRejectReason
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import kotlin.math.abs

class FaceModuleAndModeControllerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    // ---------------------------------------------------------------- ModeController Tests

    @Test
    fun modeControllerPausesOnTaskAndRestoresOnReturnToWalking() {
        val mc = ModeController()
        assertEquals(AppMode.WALKING, mc.currentMode)
        assertTrue(mc.effectiveAlertsOn)

        val enter = mc.enterMode(AppMode.FACE_RECOGNITION, nowMs = 1_000L)
        assertEquals(AppMode.FACE_RECOGNITION, enter.mode)
        assertTrue(enter.alertsAutoPaused)
        assertFalse(mc.effectiveAlertsOn)
        assertEquals("Face mode. Hazard alerts paused.", enter.spokenAnnouncement)

        // Urgent alerts still interrupt by default (M7)
        assertTrue(mc.shouldSpeakAlert(urgent = true))
        assertFalse(mc.shouldSpeakAlert(urgent = false))

        val exit = mc.returnToWalking(nowMs = 5_000L)
        assertEquals(AppMode.WALKING, exit.mode)
        assertFalse(exit.alertsAutoPaused)
        assertTrue(mc.effectiveAlertsOn)
        assertEquals("Back to walking. Alerts on.", exit.spokenAnnouncement)
    }

    @Test
    fun modeControllerKeepsManualPauseAcrossTaskMode() {
        val mc = ModeController()
        assertEquals("Alerts paused.", mc.setManualAlerts(false, nowMs = 1_000L))
        assertFalse(mc.alertsOn)

        mc.enterMode(AppMode.TEXT, nowMs = 2_000L)
        assertFalse(mc.shouldSpeakAlert(urgent = true))
        assertFalse(mc.shouldSpeakAlert(urgent = false))

        val back = mc.returnToWalking(nowMs = 6_000L)
        assertFalse(back.alertsAutoPaused)
        assertFalse(back.alertsOn)
        assertFalse(mc.effectiveAlertsOn)
        assertEquals("Back to walking. Alerts stay paused.", back.spokenAnnouncement)
    }

    @Test
    fun modeControllerDirectTaskSwitchKeepsPausedAndAnnouncesOnlyNewMode() {
        val mc = ModeController()
        mc.enterMode(AppMode.FACE_RECOGNITION, nowMs = 1_000L)
        val switch = mc.enterMode(AppMode.TEXT, nowMs = 2_000L)

        assertEquals(AppMode.TEXT, switch.mode)
        assertTrue(switch.alertsAutoPaused)
        assertTrue(switch.cancelledPreviousTask)
        assertEquals("Text mode.", switch.spokenAnnouncement)
    }

    @Test
    fun modeControllerAutoEndsAfterFinishGraceAndInactivityTimeout() {
        val mc = ModeController(taskFinishGraceMs = 3_000L, inactivityTimeoutMs = 30_000L)
        mc.enterMode(AppMode.BARCODE, nowMs = 10_000L)
        mc.markTaskFinished(nowMs = 12_000L)

        assertNull(mc.tick(nowMs = 14_999L))
        val finished = mc.tick(nowMs = 15_000L)
        assertNotNull(finished)
        assertEquals(AppMode.WALKING, finished!!.mode)
        assertEquals("Back to walking. Alerts on.", finished.spokenAnnouncement)

        // Inactivity timeout
        mc.enterMode(AppMode.FACE_RECOGNITION, nowMs = 20_000L)
        assertNull(mc.tick(nowMs = 49_999L, holdForActiveFlow = false))
        // Held while active flow is running
        assertNull(mc.tick(nowMs = 55_000L, holdForActiveFlow = true))
        // Once flow is no longer holding, 30s inactivity fires
        val timedOut = mc.tick(nowMs = 55_000L, holdForActiveFlow = false)
        assertNotNull(timedOut)
        assertEquals(AppMode.WALKING, timedOut!!.mode)
    }

    @Test
    fun modeControllerManualResumeInsideTaskModeAndUrgentFlagFalse() {
        val mcSilent = ModeController(urgentInTaskMode = false)
        mcSilent.enterMode(AppMode.FACE_REGISTRATION, nowMs = 1_000L)
        assertFalse(mcSilent.shouldSpeakAlert(urgent = true))

        val mc = ModeController()
        mc.enterMode(AppMode.FACE_RECOGNITION, nowMs = 1_000L)
        val msg = mc.setManualAlerts(true, nowMs = 2_000L)
        assertEquals(AppMode.FACE_RECOGNITION, mc.currentMode)
        assertTrue(mc.effectiveAlertsOn)
        assertTrue(msg.contains("Alerts resumed"))
        assertTrue(mc.shouldSpeakAlert(urgent = false))
    }

    // ---------------------------------------------------------------- NameValidator Tests

    @Test
    fun nameValidatorFormatsValidNamesAndRejectsInvalidOnes() {
        assertEquals(NameValidationResult.Valid("Maria"), NameValidator.validate("  maria  "))
        assertEquals(NameValidationResult.Valid("John Doe"), NameValidator.validate("john   doe"))
        assertEquals(NameValidationResult.Valid("Mary-Jane O'Connor"), NameValidator.validate("mary-jane o'connor"))

        assertEquals(NameValidationResult.Invalid(NameInvalidReason.EMPTY), NameValidator.validate("   "))
        assertEquals(
            NameValidationResult.Invalid(NameInvalidReason.TOO_LONG),
            NameValidator.validate("A".repeat(41))
        )
        assertEquals(
            NameValidationResult.Invalid(NameInvalidReason.INVALID_CHARS),
            NameValidator.validate("Maria 123")
        )
        assertEquals(
            NameValidationResult.Invalid(NameInvalidReason.INVALID_CHARS),
            NameValidator.validate("---")
        )
        assertEquals("M, A, R, I, A", NameValidator.spellOut("Maria"))
    }

    // ---------------------------------------------------------------- QualityGate & Alignment Tests

    private fun baseGoodFace(
        left: Float = 160f,
        top: Float = 80f,
        right: Float = 320f,
        bottom: Float = 260f,
        yaw: Float = 2f,
        pitch: Float = 1f,
        roll: Float = 3f,
        sharpness: Float = 120f,
        luma: Float = 130f,
        leftEyeOpen: Float? = 0.95f,
        rightEyeOpen: Float? = 0.95f
    ) = FaceObservation(
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        yawDeg = yaw,
        pitchDeg = pitch,
        rollDeg = roll,
        leftEyeX = (left + right) * 0.5f + 26f,
        leftEyeY = top + 65f,
        rightEyeX = (left + right) * 0.5f - 26f,
        rightEyeY = top + 65f,
        leftEyeOpenProb = leftEyeOpen,
        rightEyeOpenProb = rightEyeOpen,
        sharpness = sharpness,
        meanLuma = luma
    )

    @Test
    fun qualityGateEnforcesAllChecksAndAllowsSmallBackgroundFace() {
        val settings = FaceSettings()
        val w = 480
        val h = 360

        assertEquals(
            QualityRejectReason.NO_FACE,
            FaceQualityGate.evaluate(emptyList(), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )

        val good = baseGoodFace()
        assertTrue(FaceQualityGate.evaluate(listOf(good), w, h, PoseTarget.FRONTAL, settings).accepted)

        // Two dominant faces rejected
        val secondLarge = baseGoodFace(left = 20f, top = 80f, right = 140f, bottom = 220f)
        assertEquals(
            QualityRejectReason.TWO_FACES,
            FaceQualityGate.evaluate(listOf(good, secondLarge), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )

        // Small background face (< 40% area of largest) is allowed
        val tinyBg = baseGoodFace(left = 10f, top = 10f, right = 60f, bottom = 60f)
        assertTrue(FaceQualityGate.evaluate(listOf(good, tinyBg), w, h, PoseTarget.FRONTAL, settings).accepted)

        // Too far (< 25% for reg, >= 15% ok for recog)
        val medium = baseGoodFace(left = 192f, top = 120f, right = 288f, bottom = 230f) // width = 96/480 = 20%
        assertEquals(
            QualityRejectReason.TOO_FAR,
            FaceQualityGate.evaluate(listOf(medium), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertTrue(
            FaceQualityGate.evaluate(listOf(medium), w, h, PoseTarget.ANY_RECOGNITION, settings).accepted
        )

        // Off-centre, dark, bright, blurry, eyes closed, turned head
        assertEquals(
            QualityRejectReason.OFF_CENTER_LEFT,
            FaceQualityGate.evaluate(listOf(baseGoodFace(left = 10f, right = 140f)), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertEquals(
            QualityRejectReason.TOO_DARK,
            FaceQualityGate.evaluate(listOf(baseGoodFace(luma = 40f)), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertEquals(
            QualityRejectReason.TOO_BRIGHT,
            FaceQualityGate.evaluate(listOf(baseGoodFace(luma = 220f)), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertEquals(
            QualityRejectReason.BLURRY,
            FaceQualityGate.evaluate(listOf(baseGoodFace(sharpness = 12f)), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertEquals(
            QualityRejectReason.EYES_CLOSED,
            FaceQualityGate.evaluate(listOf(baseGoodFace(leftEyeOpen = 0.05f, rightEyeOpen = 0.10f)), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertEquals(
            QualityRejectReason.HEAD_TURNED,
            FaceQualityGate.evaluate(listOf(baseGoodFace(yaw = 28f)), w, h, PoseTarget.FRONTAL, settings).rejectReason
        )
        assertTrue(
            FaceQualityGate.evaluate(listOf(baseGoodFace(yaw = 18f)), w, h, PoseTarget.TURN_LEFT, settings).accepted
        )
    }

    @Test
    fun laplacianVarianceDistinguishesSharpFromFlatImage() {
        val n = 32
        val flat = FloatArray(n * n) { 128f }
        assertEquals(0f, FaceQualityGate.laplacianVariance(flat, n, n), 0.01f)

        val sharp = FloatArray(n * n) { idx -> if (((idx / n) + (idx % n)) % 2 == 0) 200f else 50f }
        assertTrue(FaceQualityGate.laplacianVariance(sharp, n, n) > 1000f)
    }

    @Test
    fun faceAlignerSimilarityTransformMapsEyesWithoutStretching() {
        val params = FaceAligner.computeSimilarityParams(100f, 120f, 170f, 134f)!!
        val (lx, ly) = params.transformPoint(100f, 120f)
        val (rx, ry) = params.transformPoint(170f, 134f)
        assertEquals(FaceAligner.REF_LEFT_EYE_X, lx, 0.05f)
        assertEquals(FaceAligner.REF_LEFT_EYE_Y, ly, 0.05f)
        assertEquals(FaceAligner.REF_RIGHT_EYE_X, rx, 0.05f)
        assertEquals(FaceAligner.REF_RIGHT_EYE_Y, ry, 0.05f)

        // Fallback uses uniform scale (aspect preserved)
        val fb = FaceAligner.computeFallbackParams(10f, 20f, 110f, 220f, rollDeg = 0f)
        assertEquals(0f, fb.b, 0.001f)
        assertTrue(abs(fb.a) > 0f)
    }

    // ---------------------------------------------------------------- Matching & Voting Tests

    private fun unitVec(dim: Int, dominantIdx: Int, secondaryIdx: Int = -1, secondaryWeight: Float = 0f): FloatArray {
        val v = FloatArray(dim)
        v[dominantIdx] = 1f
        if (secondaryIdx >= 0) v[secondaryIdx] = secondaryWeight
        return FaceMatcher.l2Normalize(v)
    }

    @Test
    fun faceMatcherEnforcesAcceptRejectPossibleAndMarginRules() {
        val settings = FaceSettings(tAccept = 0.60f, tReject = 0.45f, margin = 0.05f)
        val mariaVec = unitVec(8, 0)
        val priyaVec = unitVec(8, 1)

        val maria = PersonRecord(
            name = "Maria",
            modelName = settings.modelName,
            embeddingDim = 8,
            samples = listOf(FaceSample(mariaVec, 0.9f)),
            prototype = mariaVec
        )
        val priya = PersonRecord(
            name = "Priya",
            modelName = settings.modelName,
            embeddingDim = 8,
            samples = listOf(FaceSample(priyaVec, 0.9f)),
            prototype = priyaVec
        )
        val people = listOf(maria, priya)

        // Clear SURE match
        val probeSure = unitVec(8, 0, secondaryIdx = 2, secondaryWeight = 0.4f) // cos with maria ~ 0.928
        val sureDecision = FaceMatcher.matchEmbedding(probeSure, people, settings)
        assertEquals("Maria", sureDecision.name)
        assertEquals(MatchConfidence.SURE, sureDecision.confidence)

        // POSSIBLE match (between 0.45 and 0.60)
        val probePossible = FaceMatcher.l2Normalize(floatArrayOf(0.52f, 0f, 0.85f, 0f, 0f, 0f, 0f, 0f))
        val possibleDecision = FaceMatcher.matchEmbedding(probePossible, people, settings)
        assertEquals("Maria", possibleDecision.name)
        assertEquals(MatchConfidence.POSSIBLE, possibleDecision.confidence)

        // Ambiguous margin (< 0.05 gap between Maria and Priya) -> downgraded to POSSIBLE, not SURE
        val probeClosePair = FaceMatcher.l2Normalize(floatArrayOf(0.71f, 0.69f, 0f, 0f, 0f, 0f, 0f, 0f))
        val marginDecision = FaceMatcher.matchEmbedding(probeClosePair, people, settings)
        assertEquals("Maria", marginDecision.name)
        assertEquals(MatchConfidence.POSSIBLE, marginDecision.confidence)
        assertTrue(marginDecision.bestScore - marginDecision.secondBestScore < settings.margin)

        // UNKNOWN (< 0.45)
        val probeUnknown = unitVec(8, 5)
        val unknownDecision = FaceMatcher.matchEmbedding(probeUnknown, people, settings)
        assertNull(unknownDecision.name)
        assertEquals(MatchConfidence.UNKNOWN, unknownDecision.confidence)

        // Multi-frame voting stabilizes across frames
        val voted = FaceMatcher.voteFrames(listOf(probeSure, probeSure, probePossible), people, settings)
        assertEquals("Maria", voted.name)
        assertEquals(MatchConfidence.SURE, voted.confidence)
    }

    // ---------------------------------------------------------------- FaceStore & Migration Tests

    private class TestXorCipher : FaceCipher {
        override fun encrypt(plain: ByteArray): ByteArray =
            ByteArray(plain.size) { i -> (plain[i].toInt() xor 0x5A).toByte() }

        override fun decrypt(cipherText: ByteArray): ByteArray =
            ByteArray(cipherText.size) { i -> (cipherText[i].toInt() xor 0x5A).toByte() }
    }

    @Test
    fun faceStoreEncryptsAtomicallyReplacesLowestQualityAndMigratesLegacy() {
        val dir = tempFolder.newFolder("faces")
        val encFile = File(dir, FaceStore.ENCRYPTED_FILENAME)
        val legacyFile = File(dir, FaceStore.LEGACY_FILENAME)
        val cipher = TestXorCipher()

        // 1. Legacy migration
        val v0 = unitVec(4, 0)
        legacyFile.writeText("""{"John":[[${v0.joinToString(",")}]]}""")
        val migratedStore = FaceStore(encFile, legacyFile, cipher, "mobilefacenet.tflite", 4, maxSamplesPerPerson = 10)
        assertTrue(migratedStore.lastLoadStatus.migratedLegacy)
        assertFalse(legacyFile.exists())
        assertTrue(encFile.exists())
        assertFalse(File(dir, "${FaceStore.ENCRYPTED_FILENAME}.tmp").exists())
        assertFalse(encFile.readText().contains("John")) // encrypted on disk
        assertEquals(listOf("John"), migratedStore.names())

        // 2. Replace lowest-quality sample, not oldest, when exceeding 10
        val highSamples = (1..10).map { idx ->
            val quality = if (idx == 5) 0.10f else 0.80f + idx * 0.01f
            FaceSample(unitVec(4, 0, secondaryIdx = 1, secondaryWeight = idx * 0.02f), quality)
        }
        migratedStore.saveNewOrReplace("Maria", highSamples)
        migratedStore.addSamples("Maria", listOf(FaceSample(unitVec(4, 0), 0.99f)))

        val reloaded = FaceStore(encFile, null, cipher, "mobilefacenet.tflite", 4, maxSamplesPerPerson = 10)
        val maria = reloaded.people().first { it.name == "Maria" }
        assertEquals(10, maria.samples.size)
        assertTrue(maria.samples.none { it.quality < 0.20f })

        // 3. Model mismatch detection
        val mismatchStore = FaceStore(encFile, null, cipher, "other_model.tflite", 4, maxSamplesPerPerson = 10)
        assertTrue(mismatchStore.lastLoadStatus.modelMismatchDetected)
        assertTrue(mismatchStore.names().isEmpty())

        // 4. Corrupted file resets safely
        encFile.writeBytes(byteArrayOf(1, 2, 3, 4))
        val corruptStore = FaceStore(encFile, null, cipher, "mobilefacenet.tflite", 4, maxSamplesPerPerson = 10)
        assertTrue(corruptStore.lastLoadStatus.corruptedReset)
        assertTrue(corruptStore.names().isEmpty())
    }

    // ---------------------------------------------------------------- CommandParser New Intents

    @Test
    fun commandParserSupportsNewModeAndFaceManagementCommands() {
        assertEquals(VoiceIntent.EnterFaceMode, CommandParser.parse("face mode"))
        assertEquals(VoiceIntent.EnterFaceMode, CommandParser.parse("face recognition"))
        assertEquals(VoiceIntent.EnterTextMode, CommandParser.parse("text mode"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("walking mode"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("exit mode"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("stop reading"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("stop text"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("stop face"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("exit face"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("stop"))
        assertEquals(VoiceIntent.ExitToWalkingMode, CommandParser.parse("done"))
        assertEquals(VoiceIntent.WhoDoYouKnow, CommandParser.parse("who do you know"))
        assertEquals(VoiceIntent.ForgetEveryone, CommandParser.parse("forget everyone"))
        // Existing exit practice must still map to StopPractice
        assertEquals(VoiceIntent.StopPractice, CommandParser.parse("exit practice"))
    }

    @Test
    fun textModeSuppressesAllAlertsAndFormatsMultiLineTextSmoothly() {
        val mc = ModeController(urgentInTaskMode = true)
        mc.enterMode(AppMode.TEXT, nowMs = 1_000L)
        assertFalse(mc.shouldSpeakAlert(urgent = true))
        assertFalse(mc.shouldSpeakAlert(urgent = false))

        val formatted = TextReader.formatForSpeech("Line one wraps\nto line two.\n\nSecond para-\ngraph here.")
        assertEquals("Line one wraps to line two. Second paragraph here.", formatted)
    }

    @Test
    fun savedPersonNameIsUsedInAlertsAndSceneDescriptions() {
        val engine = HazardEngine()
        val namedPerson = Detection("person", 0.9f, 0.30f, 0.25f, 0.70f, 0.85f, displayName = "Ravi")
        val alert = engine.evaluate(listOf(namedPerson), nowMs = 5_000L)
        assertNotNull(alert)
        assertEquals("Ravi", alert!!.displayName)
        assertTrue(alert.message.contains("Ravi ahead"))

        val described = SceneDescriber.describe(listOf(namedPerson), wall = null)
        assertTrue(described.contains("Ravi ahead"))
    }
}
