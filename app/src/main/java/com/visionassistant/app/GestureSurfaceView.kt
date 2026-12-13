package com.visionassistant.app

import android.content.Context
import android.os.SystemClock
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.accessibility.AccessibilityManager
import androidx.core.view.ViewCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat
import kotlin.math.abs

enum class GestureAction(val label: String, val practiceHint: String) {
    DESCRIBE("Describe scene", "Single tap describes what is in front of you."),
    READ_TEXT("Read text", "Double tap reads text in front of the camera."),
    LISTEN("Speak a command", "Long press starts listening for your voice command."),
    WHO_IS_THIS("Who is this", "Identifies faces in front of you."),
    TOGGLE_ALERTS("Pause or resume alerts", "Swipe up or down pauses or resumes hazard alerts."),
    REPEAT_LAST("Repeat last message", "Two-finger tap repeats the last spoken message."),
    HELP("Help and gesture guide", "Three-finger tap repeats the gesture guide and help."),
    TOGGLE_PRACTICE("Toggle gesture practice", "Practice mode explains each gesture without running it."),
    SCAN_BARCODE("Scan barcode or QR", "Scans for a barcode or QR code."),
    IDENTIFY_COLOUR("What colour is this", "Names the colour in front of the camera."),
    READ_LABEL("Read medicine or package label", "Reads package text and highlights expiry or manufacturing dates."),
    IDENTIFY_CURRENCY("Identify currency note", "Checks the denomination of a currency note."),
    CYCLE_TOOL_NEXT("Next everyday tool", "Two-finger swipe right cycles to the next everyday tool."),
    CYCLE_TOOL_PREV("Previous everyday tool", "Two-finger swipe left cycles to the previous everyday tool."),
    RUN_SELECTED_TOOL("Run selected tool", "Two-finger double tap runs the selected everyday tool."),
    FACE_MODE("Face mode", "Swipe right switches to face recognition mode and pauses hazard alerts."),
    TEXT_MODE("Text mode", "Switches to text reading mode and pauses hazard alerts."),
    WALKING_MODE("Walking mode", "Returns to walking mode and restores hazard alerts.")
}

/**
 * Full-screen blind-friendly gesture surface.
 * - Direct touch mode: single tap, double tap, long press, 4-way swipe, 2-finger tap, 3-finger tap.
 * - TalkBack / Touch Exploration mode: registers TalkBack custom accessibility actions for every command
 *   and treats standard TalkBack double-tap (performClick) as Describe scene.
 */
class GestureSurfaceView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var onAction: ((GestureAction) -> Unit)? = null
    var onTouchStart: (() -> Unit)? = null

    /**
     * Optional multi-finger tool cycling (two-finger swipe left/right to pick tool,
     * two-finger double tap to run). Must be tested with blind users to ensure it does
     * not interfere with two-finger tap to repeat.
     */
    var enableToolCycleGestures: Boolean = true

    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private val swipeMinDistance = 80f * resources.displayMetrics.density
    private val swipeMinVelocity = 150f * resources.displayMetrics.density

    private var maxPointers = 0
    private var downTime = 0L
    private var downX = 0f
    private var downY = 0f
    private var lastX = 0f
    private var lastY = 0f
    private var movedTooMuch = false
    private var multiFingerHandled = false
    private var twoFingerLastTapMs = 0L
    private var pendingTwoFingerRepeat: Runnable? = null

    private val accessibilityManager =
        context.getSystemService(Context.ACCESSIBILITY_SERVICE) as AccessibilityManager

    private val touchExplorationListener =
        AccessibilityManager.TouchExplorationStateChangeListener { updateAccessibilityMode() }

    private val gestureDetector = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent): Boolean = true

        override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
            if (maxPointers <= 1 && !multiFingerHandled) {
                onAction?.invoke(GestureAction.DESCRIBE)
                return true
            }
            return false
        }

        override fun onDoubleTap(e: MotionEvent): Boolean {
            if (maxPointers <= 1 && !multiFingerHandled) {
                onAction?.invoke(GestureAction.READ_TEXT)
                return true
            }
            return false
        }

        override fun onLongPress(e: MotionEvent) {
            if (maxPointers <= 1 && !multiFingerHandled) {
                onAction?.invoke(GestureAction.LISTEN)
            }
        }

        override fun onFling(
            e1: MotionEvent?,
            e2: MotionEvent,
            velocityX: Float,
            velocityY: Float
        ): Boolean {
            if (e1 == null || maxPointers > 1 || multiFingerHandled) return false
            val dx = e2.x - e1.x
            val dy = e2.y - e1.y
            if (abs(dx) > abs(dy)) {
                if (dx > 0 && abs(dx) > swipeMinDistance && abs(velocityX) > swipeMinVelocity) {
                    onAction?.invoke(GestureAction.FACE_MODE)
                    return true
                }
            } else {
                if (abs(dy) > swipeMinDistance && abs(velocityY) > swipeMinVelocity) {
                    onAction?.invoke(GestureAction.TOGGLE_ALERTS)
                    return true
                }
            }
            return false
        }
    })

    init {
        isClickable = true
        isFocusable = true
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES
        registerAccessibilityActions()
        updateAccessibilityMode()
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        accessibilityManager.addTouchExplorationStateChangeListener(touchExplorationListener)
        updateAccessibilityMode()
    }

    override fun onDetachedFromWindow() {
        pendingTwoFingerRepeat?.let { removeCallbacks(it) }
        pendingTwoFingerRepeat = null
        accessibilityManager.removeTouchExplorationStateChangeListener(touchExplorationListener)
        super.onDetachedFromWindow()
    }

    fun isTalkBackTouchExploration(): Boolean =
        accessibilityManager.isEnabled && accessibilityManager.isTouchExplorationEnabled

    private fun updateAccessibilityMode() {
        contentDescription = if (isTalkBackTouchExploration()) {
            "Vision Assistant gesture surface. Double tap to describe surroundings, or open TalkBack actions for all commands."
        } else {
            "Vision Assistant full screen gesture control surface."
        }
    }

    private fun registerAccessibilityActions() {
        GestureAction.entries.forEach { action ->
            ViewCompat.addAccessibilityAction(this, action.label) { _, _ ->
                onTouchStart?.invoke()
                onAction?.invoke(action)
                true
            }
        }
    }

    override fun performClick(): Boolean {
        super.performClick()
        if (isTalkBackTouchExploration()) {
            onTouchStart?.invoke()
            onAction?.invoke(GestureAction.DESCRIBE)
        }
        return true
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (isTalkBackTouchExploration()) {
            return super.onTouchEvent(event)
        }

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                onTouchStart?.invoke()
                maxPointers = 1
                downTime = SystemClock.uptimeMillis()
                downX = event.x
                downY = event.y
                lastX = event.x
                lastY = event.y
                movedTooMuch = false
                multiFingerHandled = false
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                maxPointers = maxOf(maxPointers, event.pointerCount)
                multiFingerHandled = true
                // Cancel single-finger GestureDetector state so long-press/tap doesn't fire after multi-touch
                val cancel = MotionEvent.obtain(event).apply { action = MotionEvent.ACTION_CANCEL }
                gestureDetector.onTouchEvent(cancel)
                cancel.recycle()
            }
            MotionEvent.ACTION_MOVE -> {
                lastX = event.x
                lastY = event.y
                if (!multiFingerHandled && event.pointerCount == 1) {
                    if (abs(event.x - downX) > touchSlop * 2 || abs(event.y - downY) > touchSlop * 2) {
                        movedTooMuch = true
                    }
                } else if (multiFingerHandled) {
                    if (abs(event.x - downX) > touchSlop * 3 || abs(event.y - downY) > touchSlop * 3) {
                        movedTooMuch = true
                    }
                }
            }
            MotionEvent.ACTION_UP -> {
                val elapsed = SystemClock.uptimeMillis() - downTime
                if (multiFingerHandled) {
                    if (enableToolCycleGestures && maxPointers == 2 && elapsed < 700L) {
                        val dx = lastX - downX
                        val dy = lastY - downY
                        if (abs(dx) > swipeMinDistance && abs(dx) > abs(dy)) {
                            pendingTwoFingerRepeat?.let { removeCallbacks(it) }
                            pendingTwoFingerRepeat = null
                            twoFingerLastTapMs = 0L
                            onAction?.invoke(if (dx > 0) GestureAction.CYCLE_TOOL_NEXT else GestureAction.CYCLE_TOOL_PREV)
                            return true
                        }
                    }
                    if (elapsed < 500L && !movedTooMuch) {
                        if (maxPointers == 2) {
                            handleTwoFingerTap()
                        } else if (maxPointers >= 3) {
                            onAction?.invoke(GestureAction.HELP)
                        }
                    }
                    return true
                }
            }
        }

        return if (!multiFingerHandled) {
            gestureDetector.onTouchEvent(event) || super.onTouchEvent(event)
        } else {
            true
        }
    }

    private fun handleTwoFingerTap() {
        if (!enableToolCycleGestures) {
            onAction?.invoke(GestureAction.REPEAT_LAST)
            return
        }
        val now = SystemClock.uptimeMillis()
        if (now - twoFingerLastTapMs < 350L) {
            pendingTwoFingerRepeat?.let { removeCallbacks(it) }
            pendingTwoFingerRepeat = null
            twoFingerLastTapMs = 0L
            onAction?.invoke(GestureAction.RUN_SELECTED_TOOL)
        } else {
            twoFingerLastTapMs = now
            val r = Runnable {
                pendingTwoFingerRepeat = null
                onAction?.invoke(GestureAction.REPEAT_LAST)
            }
            pendingTwoFingerRepeat = r
            postDelayed(r, 320L)
        }
    }
}
