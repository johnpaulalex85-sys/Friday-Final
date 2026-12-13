package com.visionassistant.app

/**
 * Operating modes for Vision Assistant.
 * Task modes automatically pause non-urgent hazard alerts until the task finishes
 * or the user returns to [WALKING].
 */
enum class AppMode(val modePhrase: String, val statusTag: String) {
    WALKING("Walking", "WALKING"),
    FACE_RECOGNITION("Face mode", "FACE MODE"),
    FACE_REGISTRATION("Face registration", "FACE REG"),
    TEXT("Text mode", "TEXT MODE"),
    LABEL("Label mode", "LABEL MODE"),
    BARCODE("Barcode mode", "BARCODE MODE"),
    COLOUR("Colour mode", "COLOUR MODE")
}

data class ModeTransition(
    val mode: AppMode,
    val alertsOn: Boolean,
    val alertsAutoPaused: Boolean,
    val spokenAnnouncement: String?,
    val cancelledPreviousTask: Boolean
)

/**
 * Pure-Kotlin state machine governing operating modes, automatic alert pausing/restoring,
 * task finish grace period (+3s), and 30s inactivity auto-return to [WALKING].
 */
class ModeController(
    val urgentInTaskMode: Boolean = URGENT_IN_TASK_MODE,
    val taskFinishGraceMs: Long = TASK_FINISH_GRACE_MS,
    val inactivityTimeoutMs: Long = INACTIVITY_TIMEOUT_MS
) {
    var currentMode: AppMode = AppMode.WALKING
        private set

    /** User's own manual alert toggle (persisted/controlled by user). */
    var alertsOn: Boolean = true
        private set

    /** True while a task mode is automatically pausing hazard alerts. */
    var alertsAutoPaused: Boolean = false
        private set

    val effectiveAlertsOn: Boolean
        get() = alertsOn && !alertsAutoPaused

    private var lastInteractionMs: Long = 0L
    private var taskFinishedAtMs: Long? = null

    fun enterMode(target: AppMode, nowMs: Long): ModeTransition {
        if (target == AppMode.WALKING) {
            return returnToWalking(nowMs)
        }
        val prev = currentMode
        lastInteractionMs = nowMs
        taskFinishedAtMs = null

        val announcement = when {
            prev == AppMode.WALKING -> {
                alertsAutoPaused = true
                "${target.modePhrase}. Hazard alerts paused."
            }
            prev != target -> {
                // Direct task-to-task switch keeps alerts paused and announces only the new mode (M6).
                alertsAutoPaused = true
                "${target.modePhrase}."
            }
            else -> {
                alertsAutoPaused = true
                null
            }
        }
        currentMode = target
        return ModeTransition(
            mode = currentMode,
            alertsOn = alertsOn,
            alertsAutoPaused = alertsAutoPaused,
            spokenAnnouncement = announcement,
            cancelledPreviousTask = prev != AppMode.WALKING && prev != target
        )
    }

    fun returnToWalking(nowMs: Long): ModeTransition {
        val prev = currentMode
        currentMode = AppMode.WALKING
        alertsAutoPaused = false
        taskFinishedAtMs = null
        lastInteractionMs = nowMs

        val announcement = if (prev != AppMode.WALKING) {
            if (alertsOn) "Back to walking. Alerts on."
            else "Back to walking. Alerts stay paused."
        } else {
            null
        }
        return ModeTransition(
            mode = currentMode,
            alertsOn = alertsOn,
            alertsAutoPaused = alertsAutoPaused,
            spokenAnnouncement = announcement,
            cancelledPreviousTask = prev != AppMode.WALKING
        )
    }

    /**
     * Handles manual "pause alerts" / "resume alerts" (M10).
     * Resuming inside a task mode clears [alertsAutoPaused] while keeping the current mode.
     */
    fun setManualAlerts(on: Boolean, nowMs: Long): String {
        lastInteractionMs = nowMs
        alertsOn = on
        return if (on) {
            if (currentMode != AppMode.WALKING) {
                alertsAutoPaused = false
                "Alerts resumed. Staying in ${currentMode.modePhrase.lowercase()}."
            } else {
                "Alerts resumed."
            }
        } else {
            "Alerts paused."
        }
    }

    fun recordInteraction(nowMs: Long) {
        lastInteractionMs = nowMs
        taskFinishedAtMs = null
    }

    fun markTaskFinished(nowMs: Long) {
        if (currentMode == AppMode.WALKING) return
        lastInteractionMs = nowMs
        taskFinishedAtMs = nowMs
    }

    /**
     * Evaluates time-based transitions:
     * - Returns to [WALKING] 3s after task completion, or
     * - Returns to [WALKING] after 30s without interaction (unless [holdForActiveFlow] is true).
     */
    fun tick(nowMs: Long, holdForActiveFlow: Boolean = false): ModeTransition? {
        if (currentMode == AppMode.WALKING) return null

        val finishedAt = taskFinishedAtMs
        if (finishedAt != null && nowMs - finishedAt >= taskFinishGraceMs) {
            return returnToWalking(nowMs)
        }
        if (!holdForActiveFlow && nowMs - lastInteractionMs >= inactivityTimeoutMs) {
            return returnToWalking(nowMs)
        }
        return null
    }

    fun shouldSpeakAlert(urgent: Boolean): Boolean {
        if (currentMode == AppMode.TEXT) return false
        if (!alertsOn) return false
        if (!alertsAutoPaused) return true
        return urgentInTaskMode && urgent
    }

    fun resetOnErrorOrStop() {
        currentMode = AppMode.WALKING
        alertsAutoPaused = false
        taskFinishedAtMs = null
    }

    fun statusBadge(): String = when {
        currentMode != AppMode.WALKING && !alertsOn -> "${currentMode.statusTag} | PAUSED (manual)"
        currentMode != AppMode.WALKING && alertsAutoPaused -> "${currentMode.statusTag} | ALERTS PAUSED (task)"
        currentMode != AppMode.WALKING -> "${currentMode.statusTag} | ALERTS ON"
        !alertsOn -> "PAUSED (manual)"
        else -> "WALKING"
    }

    fun notificationText(scanSummary: String): String = when {
        currentMode != AppMode.WALKING && !alertsOn ->
            "${currentMode.statusTag} — Hazard alerts paused (manual)"
        currentMode != AppMode.WALKING && alertsAutoPaused ->
            "${currentMode.statusTag} — Hazard alerts paused"
        currentMode != AppMode.WALKING ->
            "${currentMode.statusTag} — Alerts active"
        !alertsOn -> "Hazard alerts paused (manual)"
        else -> "WALKING — Scanning ($scanSummary)"
    }

    companion object {
        const val URGENT_IN_TASK_MODE = true
        const val TASK_FINISH_GRACE_MS = 3_000L
        const val INACTIVITY_TIMEOUT_MS = 30_000L
    }
}
