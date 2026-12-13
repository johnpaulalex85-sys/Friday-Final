package com.visionassistant.app

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.os.Looper
import android.provider.Settings
import android.util.AttributeSet
import android.view.View
import android.view.animation.LinearInterpolator
import androidx.core.content.ContextCompat

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private var dets: List<Detection> = emptyList()
    private var wallDanger: DangerLevel = DangerLevel.NONE
    private var frameW = 1
    private var frameH = 1

    private val density = resources.displayMetrics.density
    private val normalColor = ContextCompat.getColor(context, R.color.box_normal)
    private val amberColor = ContextCompat.getColor(context, R.color.box_hazard_amber)
    private val dangerColor = ContextCompat.getColor(context, R.color.box_danger)
    private val dangerFillColor = ContextCompat.getColor(context, R.color.box_danger_fill)
    private val dangerLabelColor = ContextCompat.getColor(context, R.color.box_danger_label)
    private val baseFillAlpha = Color.alpha(dangerFillColor)

    private val box = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = normalColor
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = normalColor
        textSize = 42f
        style = Paint.Style.FILL
    }
    private val amberBox = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = amberColor
        style = Paint.Style.STROKE
        strokeWidth = 7f
    }
    private val amberText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = amberColor
        textSize = 44f
        style = Paint.Style.FILL
    }

    private val dangerBox = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = dangerColor
        style = Paint.Style.STROKE
        strokeWidth = 9f
    }
    private val dangerFill = Paint().apply {
        color = dangerFillColor
        style = Paint.Style.FILL
    }
    private val dangerLabelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = dangerLabelColor
        style = Paint.Style.FILL
    }
    private val dangerLabelText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 42f
        isFakeBoldText = true
        style = Paint.Style.FILL
    }
    private val wallFramePaint = Paint().apply {
        color = dangerColor
        style = Paint.Style.STROKE
        strokeWidth = 12f
    }

    private val labelBgRect = RectF()
    private val wallRect = RectF()
    private val textBounds = Rect()

    private var pulseAnimator: ValueAnimator? = null
    private var pulseFactor = 1f

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    fun update(d: List<Detection>, w: Int, h: Int, wall: DangerLevel = DangerLevel.NONE) {
        dets = d
        frameW = w
        frameH = h
        wallDanger = wall
        updatePulseState()
        postInvalidate()
    }

    private fun isReducedMotion(): Boolean =
        Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) <= 0f

    private fun hasUrgentDanger(): Boolean {
        if (wallDanger == DangerLevel.VERY_CLOSE) return true
        for (i in dets.indices) {
            if (dets[i].danger == DangerLevel.VERY_CLOSE) return true
        }
        return false
    }

    private fun updatePulseState() {
        val shouldPulse = hasUrgentDanger() && !isReducedMotion()
        if (shouldPulse) {
            if (pulseAnimator == null) {
                val startAnim = {
                    if (pulseAnimator == null && hasUrgentDanger() && !isReducedMotion()) {
                        pulseAnimator = ValueAnimator.ofFloat(0.45f, 1f).apply {
                            duration = 250L // ~2 Hz full cycle (250ms up, 250ms down)
                            repeatCount = ValueAnimator.INFINITE
                            repeatMode = ValueAnimator.REVERSE
                            interpolator = LinearInterpolator()
                            addUpdateListener {
                                pulseFactor = it.animatedValue as Float
                                invalidate()
                            }
                            start()
                        }
                    }
                }
                if (Looper.myLooper() == Looper.getMainLooper()) startAnim() else post(startAnim)
            }
        } else {
            pulseFactor = 1f
            if (pulseAnimator != null) {
                val stopAnim = {
                    pulseAnimator?.cancel()
                    pulseAnimator = null
                    pulseFactor = 1f
                }
                if (Looper.myLooper() == Looper.getMainLooper()) stopAnim() else post(stopAnim)
            }
        }
    }

    override fun onDetachedFromWindow() {
        pulseAnimator?.cancel()
        pulseAnimator = null
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        // PreviewView uses FILL_CENTER: the frame is scaled to cover the view and cropped.
        val scale = maxOf(width / frameW.toFloat(), height / frameH.toFloat())
        val dx = (width - frameW * scale) / 2f
        val dy = (height - frameH * scale) / 2f

        // Pass 1: non-danger boxes (green / normal stair colors)
        for (i in dets.indices) {
            val d = dets[i]
            if (d.danger != DangerLevel.NONE || d.label == "wall") continue
            val l = d.x1 * frameW * scale + dx
            val t = d.y1 * frameH * scale + dy
            val r = d.x2 * frameW * scale + dx
            val b = d.y2 * frameH * scale + dy
            val isCustom = HazardEngine.isCustomHazardLabel(d.label)
            val boxPaint = if (isCustom) amberBox else box
            val textPaint = if (isCustom) amberText else text
            val shownName = d.displayName ?: d.label
            canvas.drawRect(l, t, r, b, boxPaint)
            canvas.drawText("$shownName ${(d.score * 100).toInt()}%", l + 6f, t + 44f, textPaint)
        }

        // Pass 2: red danger boxes drawn on top of green boxes
        for (i in dets.indices) {
            val d = dets[i]
            if (d.danger == DangerLevel.NONE || d.label == "wall") continue
            val l = d.x1 * frameW * scale + dx
            val t = d.y1 * frameH * scale + dy
            val r = d.x2 * frameW * scale + dx
            val b = d.y2 * frameH * scale + dy

            val urgent = d.danger == DangerLevel.VERY_CLOSE
            val alphaScale = if (urgent) pulseFactor else 1f
            dangerFill.alpha = (baseFillAlpha * alphaScale).toInt().coerceIn(0, 255)
            dangerBox.alpha = (255f * alphaScale).toInt().coerceIn(0, 255)
            dangerBox.strokeWidth = if (urgent) 10f else 8.5f

            canvas.drawRect(l, t, r, b, dangerFill)
            canvas.drawRect(l, t, r, b, dangerBox)

            val shownName = d.displayName ?: d.label
            val label = "! $shownName ${(d.score * 100).toInt()}%"
            dangerLabelText.getTextBounds(label, 0, label.length, textBounds)
            val padX = 10f * density
            val padY = 6f * density
            val labelW = textBounds.width() + padX * 2f
            val labelH = textBounds.height() + padY * 2f
            val bgLeft = l.coerceIn(0f, (width - labelW).coerceAtLeast(0f))
            val bgTop = (t - labelH).coerceAtLeast(0f)
            labelBgRect.set(bgLeft, bgTop, bgLeft + labelW, bgTop + labelH)
            canvas.drawRect(labelBgRect, dangerLabelBg)
            canvas.drawText(label, bgLeft + padX, bgTop + padY + textBounds.height(), dangerLabelText)
        }

        // Wall alert: red frame around screen edge + "Wall ahead" banner at the top
        if (wallDanger != DangerLevel.NONE) {
            val urgentWall = wallDanger == DangerLevel.VERY_CLOSE
            val wallStroke = if (urgentWall) 7f * density else 4f * density
            val alphaScale = if (urgentWall) pulseFactor else 1f
            wallFramePaint.strokeWidth = wallStroke
            wallFramePaint.alpha = (255f * alphaScale).toInt().coerceIn(0, 255)
            val half = wallStroke / 2f
            wallRect.set(half, half, width - half, height - half)
            canvas.drawRect(wallRect, wallFramePaint)

            val wallText = "Wall ahead"
            dangerLabelText.getTextBounds(wallText, 0, wallText.length, textBounds)
            val padX = 16f * density
            val padY = 8f * density
            val bw = textBounds.width() + padX * 2f
            val bh = textBounds.height() + padY * 2f
            val bx = (width - bw) / 2f
            val by = 58f * density // sit cleanly below the top status bar
            labelBgRect.set(bx, by, bx + bw, by + bh)
            canvas.drawRoundRect(labelBgRect, 8f * density, 8f * density, dangerLabelBg)
            canvas.drawText(wallText, bx + padX, by + padY + textBounds.height(), dangerLabelText)
        }
    }
}
