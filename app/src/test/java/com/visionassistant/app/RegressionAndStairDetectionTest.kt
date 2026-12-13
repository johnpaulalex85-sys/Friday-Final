package com.visionassistant.app

import com.visionassistant.app.detection.LetterboxTransform
import com.visionassistant.app.detection.StairTemporalTracker
import com.visionassistant.app.detection.YoloWorldParser
import com.visionassistant.stairs.ClipResult
import com.visionassistant.stairs.StairDirection
import com.visionassistant.stairs.StairFusion
import com.visionassistant.stairs.StairVerdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RegressionAndYoloWorldTest {

    @Test
    fun commandParserPreservesAllExistingIntents() {
        assertEquals(VoiceIntent.Describe, CommandParser.parse("describe what is ahead"))
        assertEquals(VoiceIntent.ReadText, CommandParser.parse("read text"))
        assertEquals(VoiceIntent.WhoIsThis, CommandParser.parse("who is this"))
        assertEquals(VoiceIntent.StartRememberFace, CommandParser.parse("remember face"))
        assertEquals(VoiceIntent.RememberFaceAs("John Doe"), CommandParser.parse("remember this face as john doe"))
        assertEquals(VoiceIntent.ForgetFace("john"), CommandParser.parse("forget john"))
        assertEquals(VoiceIntent.PauseAlerts, CommandParser.parse("pause alerts"))
        assertEquals(VoiceIntent.ResumeAlerts, CommandParser.parse("resume alerts"))
        assertEquals(VoiceIntent.RepeatLast, CommandParser.parse("repeat"))
        assertEquals(VoiceIntent.SpeakFaster, CommandParser.parse("speak faster"))
        assertEquals(VoiceIntent.SpeakSlower, CommandParser.parse("speak slower"))
        assertEquals(VoiceIntent.NormalSpeed, CommandParser.parse("normal speed"))
        assertEquals(VoiceIntent.TorchOn, CommandParser.parse("flashlight on"))
        assertEquals(VoiceIntent.TorchOff, CommandParser.parse("flashlight off"))
        assertEquals(VoiceIntent.TorchAuto, CommandParser.parse("auto light"))
        assertEquals(VoiceIntent.StartPractice, CommandParser.parse("practice gestures"))
        assertEquals(VoiceIntent.StopPractice, CommandParser.parse("stop practice"))
        assertEquals(VoiceIntent.StartContinuous, CommandParser.parse("continuous listening"))
        assertEquals(VoiceIntent.StopContinuous, CommandParser.parse("stop listening"))
        assertEquals(VoiceIntent.SkipIntro, CommandParser.parse("skip intro"))
        assertEquals(VoiceIntent.ShortIntroOff, CommandParser.parse("short intro off"))
        assertEquals(VoiceIntent.ShortIntroOn, CommandParser.parse("short intro on"))
        assertEquals(VoiceIntent.CheckStairs, CommandParser.parse("are there stairs"))
        assertEquals(VoiceIntent.CheckCurb, CommandParser.parse("is there a kerb"))
        assertEquals(VoiceIntent.CheckHole, CommandParser.parse("is there a hole"))
        assertEquals(VoiceIntent.ScanBarcode, CommandParser.parse("scan barcode"))
        assertEquals(VoiceIntent.IdentifyColour, CommandParser.parse("what colour is this"))
        assertEquals(VoiceIntent.ReadLabel, CommandParser.parse("read medicine label"))
        assertEquals(VoiceIntent.IdentifyCurrency, CommandParser.parse("identify currency"))
        assertEquals(VoiceIntent.Help, CommandParser.parse("help"))
    }

    @Test
    fun hazardEnginePreservesCocoAndCustomHazardsWhileSupportingStairs() {
        val engine = HazardEngine()

        val car = Detection("car", 0.9f, 0.25f, 0.2f, 0.75f, 0.96f)
        val carAlert = engine.evaluate(listOf(car), nowMs = 5_000L)
        assertNotNull(carAlert)
        assertTrue(carAlert!!.urgent)
        assertFalse(carAlert.isStair)
        assertFalse(carAlert.isCustomHazard)

        val wallAlert = engine.evaluateWall(WallResult(0f, 0f, 1f, 1f, coverage = 0.70f, corridor = 0.8f), nowMs = 5_000L)
        assertNotNull(wallAlert)
        assertTrue(wallAlert!!.urgent)
        assertEquals("wall", wallAlert.label)

        val stairsDown = Detection("stairs_down", 0.7f, 0.3f, 0.6f, 0.7f, 0.85f)
        val downAlert = engine.evaluate(listOf(stairsDown), nowMs = 6_000L)
        assertNotNull(downAlert)
        assertTrue(downAlert!!.urgent)
        assertTrue(downAlert.isStair)
        assertTrue(downAlert.isCustomHazard)
        assertTrue(downAlert.message.contains("stairs going down", ignoreCase = true))

        val genericStairs = Detection("stairs", 0.6f, 0.3f, 0.45f, 0.7f, 0.90f)
        val stairAlert = engine.evaluate(listOf(genericStairs), nowMs = 10_000L)
        assertNotNull(stairAlert)
        assertTrue(stairAlert!!.urgent)
        assertTrue(stairAlert.isStair)
        assertTrue(stairAlert.isCustomHazard)
        assertEquals("Stop. Stairs ahead.", stairAlert.message)

        assertNull(engine.evaluate(listOf(genericStairs), nowMs = 10_500L))
    }

    @Test
    fun hazardEngineSuppressesFalseCocoBenchOverlappingStairs() {
        val engine = HazardEngine()
        val bench = Detection("bench", 0.6f, 0.2f, 0.4f, 0.8f, 0.8f)
        val unrelatedPerson = Detection("person", 0.8f, 0.0f, 0.1f, 0.2f, 0.6f)
        val stairs = Detection("stairs", 0.55f, 0.22f, 0.42f, 0.78f, 0.82f)

        val filtered = engine.suppressCocoFalseBenchForStairs(listOf(bench, unrelatedPerson), listOf(stairs))
        assertEquals(1, filtered.size)
        assertEquals("person", filtered[0].label)
    }

    @Test
    fun sceneDescriberHandlesObjectsWallAndStairs() {
        val desc = SceneDescriber.describe(
            listOf(
                Detection("stairs", 0.6f, 0.35f, 0.5f, 0.65f, 0.9f),
                Detection("chair", 0.7f, 0.05f, 0.4f, 0.25f, 0.8f)
            ),
            wall = null
        )
        assertTrue(desc.startsWith("Stairs ahead."))
        assertTrue(desc.contains("chair on your left"))

        val query = SceneDescriber.describeCustomQuery(
            listOf(Detection("stairs", 0.6f, 0.35f, 0.5f, 0.65f, 0.9f))
        )
        assertEquals("I think there are stairs ahead.", query)
    }

    @Test
    fun yoloWorldParserHandlesCocoObjectsAndStairsWithLetterbox() {
        val prompts = listOf("person", "chair", "staircase", "stairs", "steps")
        val tf = LetterboxTransform.compute(frameWidth = 360, frameHeight = 480, inputSize = 320)
        assertEquals(40f, tf.padX, 0.5f)
        assertEquals(0f, tf.padY, 0.1f)

        // Channels-first [9, 3]:
        // Box 0: stair prompt ("stairs", idx 3) at score 0.31 (>= 0.28 stair threshold, < 0.35 default)
        // Box 1: overlapping "steps" (idx 4) at lower score -> suppressed by NMS
        // Box 2: "person" (idx 0) on the left at score 0.72
        val dim1 = 9
        val dim2 = 3
        val flat = FloatArray(dim1 * dim2)

        flat[0 * dim2 + 0] = 160f; flat[1 * dim2 + 0] = 240f; flat[2 * dim2 + 0] = 120f; flat[3 * dim2 + 0] = 100f
        flat[(4 + 3) * dim2 + 0] = 0.31f

        flat[0 * dim2 + 1] = 162f; flat[1 * dim2 + 1] = 242f; flat[2 * dim2 + 1] = 118f; flat[3 * dim2 + 1] = 98f
        flat[(4 + 4) * dim2 + 1] = 0.29f

        flat[0 * dim2 + 2] = 80f; flat[1 * dim2 + 2] = 160f; flat[2 * dim2 + 2] = 60f; flat[3 * dim2 + 2] = 160f
        flat[(4 + 0) * dim2 + 2] = 0.72f

        val parsed = YoloWorldParser.parse(
            flatOutput = flat,
            dim1 = dim1,
            dim2 = dim2,
            prompts = prompts,
            defaultConfThreshold = 0.35f,
            perClassThresholds = mapOf("stairs" to 0.28f),
            iouThreshold = 0.45f,
            transform = tf,
            frameWidth = 360,
            frameHeight = 480
        )

        assertEquals(2, parsed.size)
        val person = parsed.first { it.label == "person" }
        val stairs = parsed.first { it.label == "stairs" }
        assertEquals(0.72f, person.score, 0.001f)
        assertEquals(0.31f, stairs.score, 0.001f)
        assertEquals(0.25f, stairs.x1, 0.02f)
        assertEquals(0.75f, stairs.x2, 0.02f)
        assertEquals(0.59375f, stairs.y1, 0.02f)
        assertEquals(0.90625f, stairs.y2, 0.02f)
    }

    @Test
    fun yoloWorldParserNormalizesCocoAndStairLabels() {
        assertEquals("person", YoloWorldParser.normalizeLabel("person"))
        assertEquals("dining table", YoloWorldParser.normalizeLabel("dining table"))
        assertEquals("stairs", YoloWorldParser.normalizeLabel("staircase"))
        assertEquals("stairs", YoloWorldParser.normalizeLabel("flight of stairs"))
        assertEquals("stairs_up", YoloWorldParser.normalizeLabel("stairs going up"))
        assertEquals("stairs_down", YoloWorldParser.normalizeLabel("stairs going down"))
    }

    @Test
    fun stairTemporalTrackerConfirmsTwoOfThreeAndFastTracksCloseStairs() {
        val tracker = StairTemporalTracker(entryConf = 0.28f)
        val distant = Detection("stairs", 0.45f, 0.3f, 0.3f, 0.6f, 0.5f)

        assertTrue(tracker.update(listOf(distant)).isEmpty())
        assertEquals(1, tracker.update(listOf(distant)).size)

        val tracker2 = StairTemporalTracker(entryConf = 0.28f)
        val veryClose = Detection("stairs", 0.50f, 0.2f, 0.5f, 0.8f, 0.90f)
        assertEquals(1, tracker2.update(listOf(veryClose)).size)
    }

    @Test
    fun stairFusionCombinesYoloAndClipWithTemporalAndDirectionVoting() {
        val fusion = StairFusion()
        val downClip = ClipResult(up = 0.10f, down = 0.65f)

        // Requires 3 of 5 frames before confirming
        assertFalse(fusion.update(0.25f, downClip).stairs)
        assertFalse(fusion.update(0.25f, downClip).stairs)
        val third = fusion.update(0.25f, downClip)
        assertTrue(third.stairs)
        assertEquals(StairDirection.DOWN, third.direction)
        assertTrue(third.message.contains("down", ignoreCase = true))

        // HazardEngine evaluates confirmed StairVerdict and enforces cooldown
        val engine = HazardEngine()
        val alert = engine.evaluateStairVerdict(third, nowMs = 5_000L)
        assertNotNull(alert)
        assertTrue(alert!!.urgent)
        assertTrue(alert.isStair)
        assertTrue(alert.isCustomHazard)
        assertEquals("stairs_down", alert.label)
        assertNull(engine.evaluateStairVerdict(third, nowMs = 5_500L))
    }
}
