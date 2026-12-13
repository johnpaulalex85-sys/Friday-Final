package com.visionassistant.app

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.provider.Settings
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import android.view.animation.LinearInterpolator

enum class IntroAnim {
    READY,
    TAP,
    DOUBLE_TAP,
    LONG_PRESS,
    SWIPE_RIGHT,
    SWIPE_LEFT,
    SWIPE_VERTICAL,
    TWO_FINGER_TAP,
    THREE_FINGER_TAP
}

data class IntroStep(
    val index: Int,
    val total: Int,
    val text: String,
    val anim: IntroAnim
)

/**
 * High-contrast, speech-driven visual gesture guide for sighted helpers and low-vision users.
 * Marked importantForAccessibility="no" so TalkBack does not double-read what Speaker speaks.
 */
class IntroOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var step: IntroStep? = null
    private var animator: ValueAnimator? = null
    private var progress = 0f

    private val density = resources.displayMetrics.density
    private val scrimPaint = Paint().apply {
        color = Color.argb(215, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val cardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 16, 16, 16)
        style = Paint.Style.FILL
    }
    private val cardBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 255, 255, 255)
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
    }
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 4f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4FC3F7")
        style = Paint.Style.STROKE
        strokeWidth = 6f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 25f, resources.displayMetrics)
    }
    private val stepPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.LTGRAY
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 15f, resources.displayMetrics)
        textAlign = Paint.Align.CENTER
    }
    private val arrowPath = Path()
    private val arcRect = RectF()
    private val cardRect = RectF()

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
        isClickable = false
        isFocusable = false
        visibility = GONE
    }

    fun showStep(newStep: IntroStep?) {
        if (newStep == null) {
            hide()
            return
        }
        val changed = step != newStep
        step = newStep
        // Refresh sp-scaled text size in case system font scale changed
        textPaint.textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 25f, resources.displayMetrics)
        stepPaint.textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 15f, resources.displayMetrics)
        if (visibility != VISIBLE) {
            visibility = VISIBLE
        }
        if (changed || animator == null) {
            startAnimForStep()
        }
        invalidate()
    }

    fun hide() {
        step = null
        stopAnim()
        if (visibility != GONE) {
            visibility = GONE
        }
    }

    private fun isReducedMotion(): Boolean {
        val scale = Settings.Global.getFloat(
            context.contentResolver,
            Settings.Global.ANIMATOR_DURATION_SCALE,
            1f
        )
        return scale <= 0f
    }

    private fun startAnimForStep() {
        stopAnim()
        if (isReducedMotion()) {
            progress = 0.65f
            invalidate()
            return
        }
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = if (step?.anim == IntroAnim.LONG_PRESS) 1800L else 1300L
            repeatCount = ValueAnimator.INFINITE
            repeatMode = ValueAnimator.RESTART
            interpolator = LinearInterpolator()
            addUpdateListener {
                progress = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    private fun stopAnim() {
        animator?.cancel()
        animator = null
    }

    override fun onDetachedFromWindow() {
        stopAnim()
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        val s = step ?: return
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        canvas.drawRect(0f, 0f, w, h, scrimPaint)

        val cx = w / 2f
        val animCy = h * 0.37f
        drawGestureGraphic(canvas, s.anim, cx, animCy, minOf(w, h) * 0.24f)

        // High-contrast text card below the animation
        val cardMargin = 20f * density
        val textPad = 20f * density
        val maxTextW = (w - 2f * (cardMargin + textPad)).toInt().coerceAtLeast(100)
        val layout = StaticLayout.Builder
            .obtain(s.text, 0, s.text.length, textPaint, maxTextW)
            .setAlignment(Layout.Alignment.ALIGN_CENTER)
            .setLineSpacing(4f * density, 1.05f)
            .build()

        val cardTop = h * 0.56f
        val stepLineH = 26f * density
        val cardBottom = (cardTop + textPad * 2f + layout.height + stepLineH).coerceAtMost(h - 24f * density)
        cardRect.set(cardMargin, cardTop, w - cardMargin, cardBottom)
        canvas.drawRoundRect(cardRect, 18f * density, 18f * density, cardPaint)
        canvas.drawRoundRect(cardRect, 18f * density, 18f * density, cardBorderPaint)

        canvas.save()
        canvas.translate(cardMargin + textPad, cardTop + textPad)
        layout.draw(canvas)
        canvas.restore()

        canvas.drawText("${s.index + 1} / ${s.total}", cx, cardBottom - 14f * density, stepPaint)
    }

    private fun drawGestureGraphic(canvas: Canvas, anim: IntroAnim, cx: Float, cy: Float, radius: Float) {
        val p = progress
        when (anim) {
            IntroAnim.READY -> {
                drawPulseCircle(canvas, cx, cy, radius * 0.7f, p)
                dotPaint.alpha = 255
                canvas.drawCircle(cx, cy, 14f * density, dotPaint)
            }
            IntroAnim.TAP -> {
                drawPulseCircle(canvas, cx, cy, radius, p)
                dotPaint.alpha = 255
                canvas.drawCircle(cx, cy, 14f * density, dotPaint)
            }
            IntroAnim.DOUBLE_TAP -> {
                val sub1 = (p * 2f).coerceIn(0f, 1f)
                val sub2 = ((p - 0.35f) * 2f).coerceIn(0f, 1f)
                drawPulseCircle(canvas, cx, cy, radius, sub1)
                if (p >= 0.35f) drawPulseCircle(canvas, cx, cy, radius * 0.9f, sub2)
                dotPaint.alpha = 255
                canvas.drawCircle(cx, cy, 13f * density, dotPaint)
            }
            IntroAnim.LONG_PRESS -> {
                val r = radius * 0.72f
                ringPaint.alpha = 90
                canvas.drawCircle(cx, cy, r, ringPaint)
                arcRect.set(cx - r, cy - r, cx + r, cy + r)
                canvas.drawArc(arcRect, -90f, 360f * p, false, accentPaint)
                drawMicIcon(canvas, cx, cy, r * 0.55f)
            }
            IntroAnim.SWIPE_RIGHT -> {
                val span = radius * 1.4f
                val x = cx - span + 2f * span * p
                drawSwipeLine(canvas, cx - span, cy, cx + span, cy, rightArrow = true, leftArrow = false)
                dotPaint.alpha = 255
                canvas.drawCircle(x, cy, 16f * density, dotPaint)
            }
            IntroAnim.SWIPE_LEFT -> {
                val span = radius * 1.4f
                val x = cx + span - 2f * span * p
                drawSwipeLine(canvas, cx - span, cy, cx + span, cy, rightArrow = false, leftArrow = true)
                dotPaint.alpha = 255
                canvas.drawCircle(x, cy, 16f * density, dotPaint)
            }
            IntroAnim.SWIPE_VERTICAL -> {
                val span = radius * 1.15f
                val t = if (p < 0.5f) p * 2f else (1f - p) * 2f
                val y = cy + span - 2f * span * t
                drawVerticalSwipeTrack(canvas, cx, cy - span, cy + span)
                dotPaint.alpha = 255
                canvas.drawCircle(cx, y, 16f * density, dotPaint)
            }
            IntroAnim.TWO_FINGER_TAP -> {
                val dx = 38f * density
                drawPulseCircle(canvas, cx - dx, cy, radius * 0.65f, p)
                drawPulseCircle(canvas, cx + dx, cy, radius * 0.65f, p)
                dotPaint.alpha = 255
                canvas.drawCircle(cx - dx, cy, 12f * density, dotPaint)
                canvas.drawCircle(cx + dx, cy, 12f * density, dotPaint)
            }
            IntroAnim.THREE_FINGER_TAP -> {
                val dx = 46f * density
                val dy = 26f * density
                val pts = listOf(cx - dx to cy + dy, cx to cy - dy, cx + dx to cy + dy)
                for ((px, py) in pts) {
                    drawPulseCircle(canvas, px, py, radius * 0.55f, p)
                    dotPaint.alpha = 255
                    canvas.drawCircle(px, py, 11f * density, dotPaint)
                }
            }
        }
    }

    private fun drawPulseCircle(canvas: Canvas, cx: Float, cy: Float, maxR: Float, t: Float) {
        val r = 14f * density + (maxR - 14f * density) * t
        ringPaint.alpha = ((1f - t) * 230f).toInt().coerceIn(0, 255)
        canvas.drawCircle(cx, cy, r, ringPaint)
    }

    private fun drawSwipeLine(
        canvas: Canvas,
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        rightArrow: Boolean,
        leftArrow: Boolean
    ) {
        ringPaint.alpha = 140
        canvas.drawLine(x1, y1, x2, y2, ringPaint)
        val head = 16f * density
        if (rightArrow) {
            arrowPath.reset()
            arrowPath.moveTo(x2 - head, y2 - head)
            arrowPath.lineTo(x2, y2)
            arrowPath.lineTo(x2 - head, y2 + head)
            canvas.drawPath(arrowPath, accentPaint)
        }
        if (leftArrow) {
            arrowPath.reset()
            arrowPath.moveTo(x1 + head, y1 - head)
            arrowPath.lineTo(x1, y1)
            arrowPath.lineTo(x1 + head, y1 + head)
            canvas.drawPath(arrowPath, accentPaint)
        }
    }

    private fun drawVerticalSwipeTrack(canvas: Canvas, x: Float, yTop: Float, yBottom: Float) {
        ringPaint.alpha = 140
        canvas.drawLine(x, yTop, x, yBottom, ringPaint)
        val head = 14f * density
        arrowPath.reset()
        arrowPath.moveTo(x - head, yTop + head)
        arrowPath.lineTo(x, yTop)
        arrowPath.lineTo(x + head, yTop + head)
        arrowPath.moveTo(x - head, yBottom - head)
        arrowPath.lineTo(x, yBottom)
        arrowPath.lineTo(x + head, yBottom - head)
        canvas.drawPath(arrowPath, accentPaint)
    }

    private fun drawMicIcon(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        dotPaint.alpha = 255
        val bw = s * 0.42f
        val bh = s * 0.72f
        val body = RectF(cx - bw, cy - bh, cx + bw, cy + bh * 0.35f)
        canvas.drawRoundRect(body, bw, bw, dotPaint)

        ringPaint.alpha = 255
        val cup = RectF(cx - bw * 1.55f, cy - bh * 0.3f, cx + bw * 1.55f, cy + bh * 0.75f)
        canvas.drawArc(cup, 0f, 180f, false, ringPaint)
        canvas.drawLine(cx, cy + bh * 0.75f, cx, cy + bh * 1.15f, ringPaint)
        canvas.drawLine(cx - bw, cy + bh * 1.15f, cx + bw, cy + bh * 1.15f, ringPaint)
    }
}
