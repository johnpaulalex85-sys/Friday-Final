package com.visionassistant.stairs

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class StairDetection(val label: String, val score: Float, val box: RectF)

/**
 * Optional secondary stair detector (assets/stairs.tflite + assets/stairs_labels.txt).
 * If the model or labels are missing or fail to load, create() returns null and the
 * app should keep using YOLO-World only. It never throws.
 *
 * Expects an Ultralytics YOLOv8/11 TFLite export (float32 input 0..1, NHWC).
 * Box coordinates in the output are assumed normalized 0..1 (the usual TFLite export).
 *
 * Gradle: implementation("org.tensorflow:tensorflow-lite:2.14.0")
 */
class StairsDetector private constructor(
    private val interpreter: Interpreter,
    private val labels: List<String>,
    private val inputSize: Int,
    private val outShape: IntArray,
) {
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3).order(ByteOrder.nativeOrder())
    private val pixels = IntArray(inputSize * inputSize)

    fun detect(
        bitmap: Bitmap,
        scoreThreshold: Float = 0.5f,
        iouThreshold: Float = 0.45f,
    ): List<StairDetection> {
        return try {
            runInference(bitmap, scoreThreshold, iouThreshold)
        } catch (e: Exception) {
            Log.e(TAG, "Inference failed", e)
            emptyList()
        }
    }

    private fun runInference(bitmap: Bitmap, scoreThr: Float, iouThr: Float): List<StairDetection> {
        val scaled = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        scaled.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        inputBuffer.rewind()
        for (p in pixels) {
            inputBuffer.putFloat(((p shr 16) and 0xFF) / 255f)
            inputBuffer.putFloat(((p shr 8) and 0xFF) / 255f)
            inputBuffer.putFloat((p and 0xFF) / 255f)
        }
        if (scaled !== bitmap) scaled.recycle()

        // Output is [1, 4+nc, N] (usual) or [1, N, 4+nc]
        val channelsFirst = outShape[1] < outShape[2]
        val numCh = if (channelsFirst) outShape[1] else outShape[2]
        val numBoxes = if (channelsFirst) outShape[2] else outShape[1]
        val output = Array(1) { Array(outShape[1]) { FloatArray(outShape[2]) } }
        interpreter.run(inputBuffer, output)

        fun v(ch: Int, i: Int) = if (channelsFirst) output[0][ch][i] else output[0][i][ch]

        val raw = ArrayList<StairDetection>()
        for (i in 0 until numBoxes) {
            var best = -1
            var bestScore = 0f
            for (c in 4 until numCh) {
                val s = v(c, i)
                if (s > bestScore) { bestScore = s; best = c - 4 }
            }
            if (best < 0 || bestScore < scoreThr) continue
            val cx = v(0, i); val cy = v(1, i); val w = v(2, i); val h = v(3, i)
            raw.add(
                StairDetection(
                    labels.getOrElse(best) { "class_$best" },
                    bestScore,
                    RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), // normalized 0..1
                )
            )
        }
        return nms(raw, iouThr)
    }

    private fun nms(dets: List<StairDetection>, iouThr: Float): List<StairDetection> {
        val sorted = dets.sortedByDescending { it.score }.toMutableList()
        val keep = ArrayList<StairDetection>()
        while (sorted.isNotEmpty()) {
            val top = sorted.removeAt(0)
            keep.add(top)
            sorted.removeAll { it.label == top.label && iou(it.box, top.box) > iouThr }
        }
        return keep
    }

    private fun iou(a: RectF, b: RectF): Float {
        val l = maxOf(a.left, b.left); val t = maxOf(a.top, b.top)
        val r = minOf(a.right, b.right); val bt = minOf(a.bottom, b.bottom)
        val inter = maxOf(0f, r - l) * maxOf(0f, bt - t)
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }

    fun close() = interpreter.close()

    companion object {
        private const val TAG = "StairsDetector"
        private const val MODEL = "stairs.tflite"
        private const val LABELS = "stairs_labels.txt"

        /** Returns null if the optional model is absent or unusable. */
        fun create(context: Context, numThreads: Int = 2): StairsDetector? {
            return try {
                val assetList = context.assets.list("") ?: emptyArray()
                if (MODEL !in assetList || LABELS !in assetList) {
                    Log.i(TAG, "stairs.tflite not bundled; using YOLO-World only")
                    return null
                }
                val labels = context.assets.open(LABELS).bufferedReader()
                    .readLines().map { it.trim() }.filter { it.isNotEmpty() }
                val interpreter = Interpreter(
                    loadModel(context),
                    Interpreter.Options().setNumThreads(numThreads),
                )
                val inShape = interpreter.getInputTensor(0).shape() // [1, H, W, 3]
                val outShape = interpreter.getOutputTensor(0).shape()
                if (inShape.size != 4 || outShape.size != 3) {
                    Log.w(TAG, "Unexpected tensor shapes, disabling stairs model")
                    interpreter.close()
                    return null
                }
                StairsDetector(interpreter, labels, inShape[1], outShape)
            } catch (e: Exception) {
                Log.e(TAG, "Could not load stairs model; using YOLO-World only", e)
                null
            }
        }

        private fun loadModel(context: Context): MappedByteBuffer {
            val fd = context.assets.openFd(MODEL)
            fd.createInputStream().channel.use { ch ->
                return ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
    }
}

// Usage:
//   val stairs = StairsDetector.create(context)        // null if model not bundled
//   val hits = stairs?.detect(frameBitmap).orEmpty()   // feed into StairTemporalTracker
//   // Treat "stairs_down" as the highest-priority hazard.
// Keep assets/stairs.tflite uncompressed: in build.gradle
//   android { androidResources { noCompress += "tflite" } }
