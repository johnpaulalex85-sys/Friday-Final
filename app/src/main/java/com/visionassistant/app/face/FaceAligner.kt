package com.visionassistant.app.face

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

data class SimilarityParams(
    val a: Float,
    val b: Float,
    val tx: Float,
    val ty: Float
) {
    fun transformPoint(x: Float, y: Float): Pair<Float, Float> =
        (a * x - b * y + tx) to (b * x + a * y + ty)
}

/**
 * Aligns a face to a square 112x112 crop suitable for MobileFaceNet:
 * - Primary: similarity transform mapping the two eye landmarks to (38.3, 51.7) and (73.5, 51.5).
 * - Fallback: square crop (1.2x longer box side) rotated by roll angle, never stretched.
 */
object FaceAligner {
    const val OUTPUT_SIZE = 112
    const val REF_LEFT_EYE_X = 38.3f
    const val REF_LEFT_EYE_Y = 51.7f
    const val REF_RIGHT_EYE_X = 73.5f
    const val REF_RIGHT_EYE_Y = 51.5f
    const val FALLBACK_SCALE = 1.2f

    /**
     * Computes exact 2D similarity matrix parameters (scale + rotation + translation, no shear/stretch)
     * mapping (srcLeftX, srcLeftY) -> (38.3, 51.7) and (srcRightX, srcRightY) -> (73.5, 51.5).
     */
    fun computeSimilarityParams(
        srcLeftX: Float,
        srcLeftY: Float,
        srcRightX: Float,
        srcRightY: Float
    ): SimilarityParams? {
        val sdx = srcRightX - srcLeftX
        val sdy = srcRightY - srcLeftY
        val srcDistSq = sdx * sdx + sdy * sdy
        if (srcDistSq < 1e-4f) return null

        val ddx = REF_RIGHT_EYE_X - REF_LEFT_EYE_X
        val ddy = REF_RIGHT_EYE_Y - REF_LEFT_EYE_Y

        val a = (sdx * ddx + sdy * ddy) / srcDistSq
        val b = (sdx * ddy - sdy * ddx) / srcDistSq
        val tx = REF_LEFT_EYE_X - (a * srcLeftX - b * srcLeftY)
        val ty = REF_LEFT_EYE_Y - (b * srcLeftX + a * srcLeftY)
        return SimilarityParams(a = a, b = b, tx = tx, ty = ty)
    }

    /**
     * Computes fallback similarity matrix parameters for a square crop of side
     * `1.2 * max(boxW, boxH)` centered on `(boxCx, boxCy)` rotated by `-rollDeg` to upright.
     */
    fun computeFallbackParams(
        boxLeft: Float,
        boxTop: Float,
        boxRight: Float,
        boxBottom: Float,
        rollDeg: Float
    ): SimilarityParams {
        val w = (boxRight - boxLeft).coerceAtLeast(1f)
        val h = (boxBottom - boxTop).coerceAtLeast(1f)
        val side = FALLBACK_SCALE * max(w, h)
        val scale = OUTPUT_SIZE / side
        val cx = (boxLeft + boxRight) * 0.5f
        val cy = (boxTop + boxBottom) * 0.5f
        val rad = Math.toRadians((-rollDeg).toDouble())
        val c = (scale * cos(rad)).toFloat()
        val s = (scale * sin(rad)).toFloat()
        val half = OUTPUT_SIZE * 0.5f
        val tx = half - (c * cx - s * cy)
        val ty = half - (s * cx + c * cy)
        return SimilarityParams(a = c, b = s, tx = tx, ty = ty)
    }

    fun align(source: Bitmap, face: FaceObservation): Bitmap {
        val params = resolveParams(face)
        val matrix = Matrix().apply {
            setValues(
                floatArrayOf(
                    params.a, -params.b, params.tx,
                    params.b, params.a, params.ty,
                    0f, 0f, 1f
                )
            )
        }
        val out = Bitmap.createBitmap(OUTPUT_SIZE, OUTPUT_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(source, matrix, paint)
        return out
    }

    private fun resolveParams(face: FaceObservation): SimilarityParams {
        val lx = face.leftEyeX
        val ly = face.leftEyeY
        val rx = face.rightEyeX
        val ry = face.rightEyeY
        if (lx != null && ly != null && rx != null && ry != null && hypot((lx - rx).toDouble(), (ly - ry).toDouble()) >= 4.0) {
            // In image coordinates, the eye on the viewer's left has smaller X (subject's right eye).
            val (imgLeftX, imgLeftY, imgRightX, imgRightY) = if (rx <= lx) {
                Quad(rx, ry, lx, ly)
            } else {
                Quad(lx, ly, rx, ry)
            }
            computeSimilarityParams(imgLeftX, imgLeftY, imgRightX, imgRightY)?.let { return it }
        }
        return computeFallbackParams(face.left, face.top, face.right, face.bottom, face.rollDeg)
    }

    private data class Quad(val x1: Float, val y1: Float, val x2: Float, val y2: Float)
}
