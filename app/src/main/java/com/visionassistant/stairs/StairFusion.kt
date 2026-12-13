package com.visionassistant.stairs

enum class StairDirection { UP, DOWN, UNKNOWN }

data class StairVerdict(
    val stairs: Boolean,
    val direction: StairDirection,
    val message: String,
)

/**
 * Combines:
 *  - yoloBestScore: highest "stairs/staircase/steps" confidence from your existing
 *    YOLO-World detector this frame (0f if nothing found)
 *  - clip: result from ClipSceneClassifier (null if CLIP isn't available)
 * Then requires 3 of the last 5 frames to agree before announcing (temporal confirmation).
 * You can use this next to, or feed it into, your StairTemporalTracker / HazardEngine.
 */
class StairFusion(
    private val yoloStrong: Float = 0.35f,
    private val yoloWeak: Float = 0.20f,
    private val clipStrong: Float = 0.55f,
    private val clipWeak: Float = 0.35f,
    private val directionMargin: Float = 1.5f,
    private val window: Int = 5,
    private val needed: Int = 3,
) {
    private val recentStairs = ArrayDeque<Boolean>()
    private val recentDirs = ArrayDeque<StairDirection>()

    @Synchronized
    fun update(yoloBestScore: Float, clip: ClipResult?): StairVerdict {
        val clipStairs = clip?.stairs ?: 0f
        val frameHasStairs =
            yoloBestScore >= yoloStrong ||
            clipStairs >= clipStrong ||
            (yoloBestScore >= yoloWeak && clipStairs >= clipWeak)

        var dir = StairDirection.UNKNOWN
        if (frameHasStairs && clip != null) {
            dir = when {
                clip.down > clip.up * directionMargin -> StairDirection.DOWN
                clip.up > clip.down * directionMargin -> StairDirection.UP
                else -> StairDirection.UNKNOWN
            }
        }

        recentStairs.addLast(frameHasStairs); if (recentStairs.size > window) recentStairs.removeFirst()
        recentDirs.addLast(dir); if (recentDirs.size > window) recentDirs.removeFirst()

        val confirmed = recentStairs.count { it } >= needed
        if (!confirmed) return StairVerdict(false, StairDirection.UNKNOWN, "No stairs detected")

        // Safety bias: if DOWN was seen in 2+ recent frames, warn about down
        val downVotes = recentDirs.count { it == StairDirection.DOWN }
        val upVotes = recentDirs.count { it == StairDirection.UP }
        val finalDir = when {
            downVotes >= 2 -> StairDirection.DOWN
            upVotes >= 2 -> StairDirection.UP
            else -> StairDirection.UNKNOWN
        }
        val msg = when (finalDir) {
            StairDirection.DOWN -> "Caution, stairs going down ahead"
            StairDirection.UP -> "Stairs going up ahead"
            StairDirection.UNKNOWN -> "Caution, stairs ahead"
        }
        return StairVerdict(true, finalDir, msg)
    }

    @Synchronized
    fun reset() { recentStairs.clear(); recentDirs.clear() }
}
