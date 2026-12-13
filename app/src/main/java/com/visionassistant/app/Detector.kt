package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import org.tensorflow.lite.Delegate
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

enum class DangerLevel { NONE, CLOSE, VERY_CLOSE }

enum class DelegatePreference { AUTO_NNAPI, CPU_XNNPACK }

data class DetectorConfig(
    val modelAsset: String = "yolov8n.tflite",
    val labelsAsset: String = "labels.txt",
    val inputSize: Int = 0, // 0 = use model's tensor input size
    val defaultConfThreshold: Float = 0.40f,
    val perClassThresholds: Map<String, Float> = emptyMap(),
    val iouThreshold: Float = 0.45f,
    val delegatePreference: DelegatePreference = DelegatePreference.AUTO_NNAPI,
    val numThreads: Int = 4,
    val classAgnosticNms: Boolean = true
)

/** Box coordinates are normalized 0..1 relative to the (upright) camera frame. */
data class Detection(
    val label: String, val score: Float,
    val x1: Float, val y1: Float, val x2: Float, val y2: Float,
    val danger: DangerLevel = DangerLevel.NONE,
    val displayName: String? = null
)

class Detector(context: Context, val config: DetectorConfig = DetectorConfig()) {

    constructor(context: Context, modelFile: String) : this(context, DetectorConfig(modelAsset = modelFile))

    private val labels: List<String> =
        context.assets.open(config.labelsAsset).bufferedReader().readLines().filter { it.isNotBlank() }

    private val interpreter: Interpreter
    private var nnApiDelegate: Delegate? = null
    val delegateName: String

    private val size: Int
    private val input: ByteBuffer
    private val pixels: IntArray
    private val output: Array<Array<FloatArray>>
    private val channelsFirst: Boolean
    private val numBoxes: Int
    private val numChannels: Int

    var confThreshold = config.defaultConfThreshold
    var iouThreshold = config.iouThreshold

    init {
        val fd = context.assets.openFd(config.modelAsset)
        val mapped = fd.createInputStream().channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)

        var created: Interpreter? = null
        var activeDelegate = "CPU-XNNPACK"
        if (config.delegatePreference == DelegatePreference.AUTO_NNAPI && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            try {
                val delegate = NnApiDelegate()
                val opts = Interpreter.Options().apply {
                    addDelegate(delegate)
                    setNumThreads(config.numThreads)
                }
                created = Interpreter(mapped, opts)
                nnApiDelegate = delegate
                activeDelegate = "NNAPI"
            } catch (_: Throwable) {
                nnApiDelegate?.close()
                nnApiDelegate = null
                created = null
            }
        }
        if (created == null) {
            val opts = Interpreter.Options().apply {
                setNumThreads(config.numThreads)
                setUseXNNPACK(true)
            }
            created = Interpreter(mapped, opts)
            activeDelegate = "CPU-XNNPACK"
        }
        interpreter = created
        delegateName = activeDelegate

        var tensorSize = interpreter.getInputTensor(0).shape()[1] // [1, H, W, 3]
        if (config.inputSize > 0 && config.inputSize != tensorSize) {
            try {
                interpreter.resizeInput(0, intArrayOf(1, config.inputSize, config.inputSize, 3))
                interpreter.allocateTensors()
                tensorSize = interpreter.getInputTensor(0).shape()[1]
            } catch (_: Throwable) {
                // Keep model's fixed tensor size if dynamic resize is unsupported.
            }
        }
        size = tensorSize
        input = ByteBuffer.allocateDirect(4 * size * size * 3).order(ByteOrder.nativeOrder())
        pixels = IntArray(size * size)

        val s = interpreter.getOutputTensor(0).shape() // [1, 84, N] or [1, N, 84]
        channelsFirst = s[1] < s[2]
        numChannels = if (channelsFirst) s[1] else s[2]
        numBoxes = if (channelsFirst) s[2] else s[1]
        output = Array(1) { Array(s[1]) { FloatArray(s[2]) } }
    }

    private fun v(c: Int, i: Int) = if (channelsFirst) output[0][c][i] else output[0][i][c]

    fun detect(frame: Bitmap): List<Detection> {
        val floorConf = minOf(confThreshold, config.perClassThresholds.values.minOrNull() ?: confThreshold)
        val filtered = runRaw(frame, floorConf).filter { d ->
            val req = config.perClassThresholds[d.label] ?: confThreshold
            d.score >= req
        }
        return nms(filtered, iouThreshold, config.classAgnosticNms)
    }

    fun runRaw(frame: Bitmap, minScore: Float): List<Detection> {
        val scaled = if (frame.width == size && frame.height == size) frame
        else Bitmap.createScaledBitmap(frame, size, size, true)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled !== frame) scaled.recycle()

        input.rewind()
        val inv255 = 1f / 255f
        for (p in pixels) {
            input.putFloat(((p shr 16) and 0xFF) * inv255)
            input.putFloat(((p shr 8) and 0xFF) * inv255)
            input.putFloat((p and 0xFF) * inv255)
        }
        input.rewind()
        interpreter.run(input, output)

        val numClasses = numChannels - 4
        data class Raw(val cls: Int, val score: Float, val cx: Float, val cy: Float, val w: Float, val h: Float)
        val raws = ArrayList<Raw>()
        var maxCoord = 0f
        for (i in 0 until numBoxes) {
            var best = 0
            var bestScore = 0f
            for (c in 0 until numClasses) {
                val sc = v(4 + c, i)
                if (sc > bestScore) {
                    bestScore = sc
                    best = c
                }
            }
            if (bestScore < minScore) continue
            val r = Raw(best, bestScore, v(0, i), v(1, i), v(2, i), v(3, i))
            maxCoord = maxOf(maxCoord, r.cx, r.cy, r.w, r.h)
            raws.add(r)
        }
        // Some exports emit pixel coordinates, newer ones emit 0..1.
        val k = if (maxCoord <= 1.5f) 1f else 1f / size

        return raws.map {
            Detection(
                labels.getOrElse(it.cls) { "object" },
                it.score,
                ((it.cx - it.w / 2) * k).coerceIn(0f, 1f),
                ((it.cy - it.h / 2) * k).coerceIn(0f, 1f),
                ((it.cx + it.w / 2) * k).coerceIn(0f, 1f),
                ((it.cy + it.h / 2) * k).coerceIn(0f, 1f)
            )
        }
    }

    fun close() {
        interpreter.close()
        nnApiDelegate?.close()
        nnApiDelegate = null
    }

    companion object {
        fun nms(dets: List<Detection>, iouThreshold: Float, classAgnostic: Boolean = true): List<Detection> {
            val kept = ArrayList<Detection>()
            for (d in dets.sortedByDescending { it.score }) {
                if (kept.none { (classAgnostic || it.label == d.label) && iou(it, d) > iouThreshold }) {
                    kept.add(d)
                }
            }
            return kept
        }

        fun iou(a: Detection, b: Detection): Float {
            val iw = minOf(a.x2, b.x2) - maxOf(a.x1, b.x1)
            val ih = minOf(a.y2, b.y2) - maxOf(a.y1, b.y1)
            if (iw <= 0f || ih <= 0f) return 0f
            val inter = iw * ih
            val ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
            return if (ua <= 0f) 0f else inter / ua
        }
    }
}
