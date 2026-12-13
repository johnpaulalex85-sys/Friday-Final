package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.pow

data class ColourSample(val r: Float, val g: Float, val b: Float, val luma: Float)

/**
 * Pure-Kotlin everyday colour namer:
 * samples the central ~20% of the camera frame, averages across multiple frames,
 * and matches perceptual CIE Lab distance against ~32 everyday colours with light/dark variants.
 */
object ColourNamer {

    private data class NamedLab(val name: String, val l: Float, val a: Float, val b: Float)

    private val palette: List<NamedLab> = listOf(
        entry("black", 20, 20, 20),
        entry("dark grey", 75, 75, 75),
        entry("grey", 135, 135, 135),
        entry("light grey", 195, 195, 195),
        entry("white", 242, 242, 242),
        entry("cream", 245, 236, 208),
        entry("dark red", 125, 22, 22),
        entry("red", 205, 38, 38),
        entry("light red", 235, 110, 110),
        entry("dark pink", 180, 45, 105),
        entry("pink", 235, 125, 170),
        entry("light pink", 248, 190, 212),
        entry("dark orange", 185, 80, 15),
        entry("orange", 235, 130, 30),
        entry("light orange", 248, 185, 115),
        entry("dark brown", 78, 46, 26),
        entry("brown", 132, 82, 46),
        entry("tan", 198, 162, 118),
        entry("dark yellow", 178, 148, 22),
        entry("yellow", 238, 212, 48),
        entry("light yellow", 250, 240, 155),
        entry("dark green", 22, 88, 36),
        entry("green", 46, 158, 66),
        entry("light green", 142, 218, 146),
        entry("olive", 112, 122, 48),
        entry("teal", 24, 132, 136),
        entry("cyan", 65, 205, 220),
        entry("navy", 20, 38, 92),
        entry("dark blue", 24, 62, 148),
        entry("blue", 46, 118, 222),
        entry("light blue", 135, 192, 245),
        entry("dark purple", 76, 28, 112),
        entry("purple", 135, 62, 182),
        entry("light purple", 192, 152, 228)
    )

    private fun entry(name: String, r: Int, g: Int, b: Int): NamedLab {
        val (l, la, lb) = rgbToLab(r.toFloat(), g.toFloat(), b.toFloat())
        return NamedLab(name, l, la, lb)
    }

    /** Samples the center ~20% area (~45% width x ~45% height) on a 20x20 grid. */
    fun sampleCenter(frame: Bitmap): ColourSample {
        val w = frame.width
        val h = frame.height
        val x0 = (w * 0.275f).toInt()
        val x1 = (w * 0.725f).toInt().coerceAtLeast(x0 + 1)
        val y0 = (h * 0.275f).toInt()
        val y1 = (h * 0.725f).toInt().coerceAtLeast(y0 + 1)

        val stepX = max(1, (x1 - x0) / 20)
        val stepY = max(1, (y1 - y0) / 20)

        var rSum = 0.0
        var gSum = 0.0
        var bSum = 0.0
        var count = 0

        var y = y0
        while (y < y1) {
            var x = x0
            while (x < x1) {
                val p = frame.getPixel(x, y)
                rSum += (p shr 16) and 0xFF
                gSum += (p shr 8) and 0xFF
                bSum += p and 0xFF
                count++
                x += stepX
            }
            y += stepY
        }

        if (count == 0) return ColourSample(0f, 0f, 0f, 0f)
        val r = (rSum / count).toFloat()
        val g = (gSum / count).toFloat()
        val b = (bSum / count).toFloat()
        val luma = (77f * r + 150f * g + 29f * b) / 256f
        return ColourSample(r, g, b, luma)
    }

    fun nameColour(context: Context, samples: List<ColourSample>): String {
        if (samples.isEmpty()) return context.getString(R.string.colour_too_dark)
        val r = samples.map { it.r }.average().toFloat()
        val g = samples.map { it.g }.average().toFloat()
        val b = samples.map { it.b }.average().toFloat()
        val luma = samples.map { it.luma }.average().toFloat()
        if (luma < MIN_LUMA) {
            return context.getString(R.string.colour_too_dark)
        }
        val (l, la, lb) = rgbToLab(r, g, b)
        val nearest = palette.minByOrNull { c ->
            val dl = l - c.l
            val da = la - c.a
            val db = lb - c.b
            dl * dl + da * da + db * db
        }?.name ?: "grey"
        return context.getString(R.string.colour_result, nearest)
    }

    private fun rgbToLab(r255: Float, g255: Float, b255: Float): Triple<Float, Float, Float> {
        fun lin(c: Float): Double {
            val v = (c / 255.0).coerceIn(0.0, 1.0)
            return if (v <= 0.04045) v / 12.92 else ((v + 0.055) / 1.055).pow(2.4)
        }
        val r = lin(r255)
        val g = lin(g255)
        val b = lin(b255)

        // sRGB (D65) -> XYZ
        val x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047
        val y = (r * 0.2126 + g * 0.7152 + b * 0.0722) / 1.00000
        val z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883

        fun f(t: Double): Double = if (t > 0.008856) t.pow(1.0 / 3.0) else (7.787 * t + 16.0 / 116.0)
        val fx = f(x)
        val fy = f(y)
        val fz = f(z)

        val l = (116.0 * fy - 16.0).toFloat()
        val a = (500.0 * (fx - fy)).toFloat()
        val lb = (200.0 * (fy - fz)).toFloat()
        return Triple(l, a, lb)
    }

    const val MIN_LUMA = 32f
}
