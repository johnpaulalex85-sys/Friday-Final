package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.util.Log
import org.tensorflow.lite.Delegate
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp

/**
 * Optional TFLite currency note classifier (assets/currency.tflite + currency_labels.txt).
 * Aggregates up to 10 frames and requires >= 4 agreeing frames with average confidence >= 0.80.
 * Never claims a note is genuine or counterfeit.
 */
class CurrencyRecognizer(context: Context) {

    private val appContext = context.applicationContext
    private val interpreter: Interpreter?
    private var nnApiDelegate: Delegate? = null
    private val labels: List<String>
    private val inSize: Int
    private val numClasses: Int
    private val input: ByteBuffer?
    private val pixels: IntArray?

    val available: Boolean get() = interpreter != null && labels.isNotEmpty()

    init {
        val loadedLabels = try {
            appContext.assets.open(LABELS_FILE).bufferedReader().readLines().filter { it.isNotBlank() }
        } catch (_: Exception) {
            emptyList()
        }
        labels = loadedLabels

        var created: Interpreter? = null
        if (loadedLabels.isNotEmpty()) {
            try {
                val fd = appContext.assets.openFd(MODEL_FILE)
                val mapped = fd.createInputStream().channel
                    .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    try {
                        val d = NnApiDelegate()
                        created = Interpreter(mapped, Interpreter.Options().apply { addDelegate(d); setNumThreads(4) })
                        nnApiDelegate = d
                    } catch (_: Throwable) {
                        nnApiDelegate?.close()
                        nnApiDelegate = null
                        created = null
                    }
                }
                if (created == null) {
                    created = Interpreter(mapped, Interpreter.Options().apply { setNumThreads(4); setUseXNNPACK(true) })
                }
            } catch (e: Exception) {
                Log.i(TAG, "$MODEL_FILE missing or unreadable (${e.javaClass.simpleName}); currency disabled.")
                created = null
            }
        } else {
            Log.i(TAG, "$LABELS_FILE missing; currency disabled.")
        }

        interpreter = created
        if (created != null) {
            inSize = created.getInputTensor(0).shape()[1]
            numClasses = created.getOutputTensor(0).shape()[1]
            input = ByteBuffer.allocateDirect(4 * inSize * inSize * 3).order(ByteOrder.nativeOrder())
            pixels = IntArray(inSize * inSize)
        } else {
            inSize = 224
            numClasses = 0
            input = null
            pixels = null
        }
    }

    @Synchronized
    fun classifyFrame(frame: Bitmap): Pair<String, Float>? {
        val it = interpreter ?: return null
        val buf = input ?: return null
        val px = pixels ?: return null

        val scaled = if (frame.width == inSize && frame.height == inSize) frame
        else Bitmap.createScaledBitmap(frame, inSize, inSize, true)
        scaled.getPixels(px, 0, inSize, 0, 0, inSize, inSize)
        if (scaled !== frame) scaled.recycle()

        buf.rewind()
        val inv255 = 1f / 255f
        for (p in px) {
            buf.putFloat(((p shr 16) and 0xFF) * inv255)
            buf.putFloat(((p shr 8) and 0xFF) * inv255)
            buf.putFloat((p and 0xFF) * inv255)
        }
        buf.rewind()

        val out = Array(1) { FloatArray(numClasses) }
        it.run(buf, out)
        val probs = toProbabilities(out[0])

        var bestIdx = -1
        var bestProb = -1f
        for (i in probs.indices) {
            if (probs[i] > bestProb) {
                bestProb = probs[i]
                bestIdx = i
            }
        }
        if (bestIdx < 0) return null
        val label = labels.getOrElse(bestIdx) { "background" }
        return label to bestProb
    }

    private fun toProbabilities(raw: FloatArray): FloatArray {
        var sum = 0f
        var minVal = Float.MAX_VALUE
        for (v in raw) {
            sum += v
            if (v < minVal) minVal = v
        }
        if (minVal >= 0f && sum in 0.98f..1.02f) return raw

        var maxLogit = Float.NEGATIVE_INFINITY
        for (v in raw) if (v > maxLogit) maxLogit = v
        val probs = FloatArray(raw.size)
        var expSum = 0.0
        for (i in raw.indices) {
            val e = exp((raw[i] - maxLogit).toDouble())
            probs[i] = e.toFloat()
            expSum += e
        }
        val inv = (1.0 / expSum.coerceAtLeast(1e-9)).toFloat()
        for (i in probs.indices) probs[i] *= inv
        return probs
    }

    class VoteSession(private val recognizer: CurrencyRecognizer, private val context: Context) {
        private var framesSeen = 0
        private val counts = HashMap<String, Int>()
        private val confSums = HashMap<String, Float>()

        /** Returns a spoken result string once decided or after MAX_FRAMES, or null to keep scanning. */
        fun addFrame(frame: Bitmap): String? {
            if (!recognizer.available) {
                return context.getString(R.string.currency_not_installed)
            }
            framesSeen++
            val pred = recognizer.classifyFrame(frame)
            if (pred != null) {
                val (label, conf) = pred
                val lower = label.lowercase()
                if (lower != "background" && lower != "none" && lower != "other" && conf >= MIN_FRAME_CONF) {
                    val value = extractValueName(label)
                    counts[value] = (counts[value] ?: 0) + 1
                    confSums[value] = (confSums[value] ?: 0f) + conf
                }
            }

            // Early success if a value has >= 4 agreeing frames with average confidence >= 0.80
            for ((value, count) in counts) {
                val avg = (confSums[value] ?: 0f) / count
                if (count >= MIN_AGREE_FRAMES && avg >= MIN_AVG_CONFIDENCE) {
                    return context.getString(R.string.currency_result, value)
                }
            }

            if (framesSeen >= MAX_FRAMES) {
                return context.getString(R.string.currency_unclear)
            }
            return null
        }

        private fun extractValueName(label: String): String {
            val digits = Regex("\\d+").find(label)?.value
            return digits ?: label.replace('_', ' ').trim()
        }
    }

    @Synchronized
    fun close() {
        interpreter?.close()
        nnApiDelegate?.close()
        nnApiDelegate = null
    }

    companion object {
        private const val TAG = "CurrencyRecognizer"
        const val MODEL_FILE = "currency.tflite"
        const val LABELS_FILE = "currency_labels.txt"

        const val MAX_FRAMES = 10
        const val MIN_AGREE_FRAMES = 4
        const val MIN_AVG_CONFIDENCE = 0.80f
        const val MIN_FRAME_CONF = 0.55f
    }
}
