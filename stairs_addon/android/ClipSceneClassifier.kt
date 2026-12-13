package com.visionassistant.stairs

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.exp

data class ClipResult(val up: Float, val down: Float) {
    val stairs: Float get() = up + down
}

/**
 * Pretrained CLIP zero-shot scene check: "looking up stairs" / "looking down stairs" / other.
 * Needs assets: clip_image_encoder.onnx, clip_text_embeds.bin
 * (made by export_clip_for_android.py). Scene index 0 = up, 1 = down.
 *
 * Gradle: implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.1")
 *         android { androidResources { noCompress += listOf("onnx", "bin") } }
 *
 * create() returns null if assets are missing, so the app can keep running without it.
 * Call classify() off the main thread (about 100-300 ms per frame on a mid-range phone).
 */
class ClipSceneClassifier private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val textEmbeds: Array<FloatArray>,
) {
    private val size = 224
    private val mean = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
    private val std = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
    private val pixels = IntArray(size * size)
    private val inputName = session.inputNames.first()

    fun classify(bitmap: Bitmap): ClipResult? = try {
        val data = preprocess(bitmap)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong()))
            .use { input ->
                session.run(mapOf(inputName to input)).use { out ->
                    @Suppress("UNCHECKED_CAST")
                    val emb = (out[0].value as Array<FloatArray>)[0]
                    scoreAgainstText(emb)
                }
            }
    } catch (e: Exception) {
        Log.e(TAG, "CLIP inference failed", e)
        null
    }

    // Resize shortest side to 224, center-crop, normalize, NCHW (matches CLIP preprocessing)
    private fun preprocess(src: Bitmap): FloatArray {
        val scale = size.toFloat() / minOf(src.width, src.height)
        val w = maxOf(size, (src.width * scale).toInt())
        val h = maxOf(size, (src.height * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(src, w, h, true)
        val cropped = Bitmap.createBitmap(scaled, (w - size) / 2, (h - size) / 2, size, size)
        cropped.getPixels(pixels, 0, size, 0, 0, size, size)
        val plane = size * size
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = pixels[i]
            out[i] = (((p shr 16) and 0xFF) / 255f - mean[0]) / std[0]
            out[plane + i] = (((p shr 8) and 0xFF) / 255f - mean[1]) / std[1]
            out[2 * plane + i] = ((p and 0xFF) / 255f - mean[2]) / std[2]
        }
        if (scaled !== src) scaled.recycle()
        if (cropped !== scaled) cropped.recycle()
        return out
    }

    private fun scoreAgainstText(img: FloatArray): ClipResult {
        // Embeddings are already L2-normalized; CLIP logit scale is 100
        val logits = FloatArray(textEmbeds.size) { i ->
            var dot = 0f
            for (j in img.indices) dot += img[j] * textEmbeds[i][j]
            100f * dot
        }
        val mx = logits.max()
        val ex = logits.map { exp((it - mx).toDouble()).toFloat() }
        val sum = ex.sum()
        return ClipResult(up = ex[0] / sum, down = ex[1] / sum)
    }

    fun close() { session.close() }

    companion object {
        private const val TAG = "ClipScene"
        private const val DIM = 512

        fun create(context: Context): ClipSceneClassifier? = try {
            val names = context.assets.list("")?.toSet() ?: emptySet()
            if ("clip_image_encoder.onnx" !in names || "clip_text_embeds.bin" !in names) {
                Log.i(TAG, "CLIP assets not bundled; skipping scene check")
                null
            } else {
                val env = OrtEnvironment.getEnvironment()
                val modelBytes = context.assets.open("clip_image_encoder.onnx").readBytes()
                val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
                val session = env.createSession(modelBytes, opts)

                val raw = context.assets.open("clip_text_embeds.bin").readBytes()
                val fb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                val n = raw.size / 4 / DIM
                val embeds = Array(n) { FloatArray(DIM).also { fb.get(it) } }
                ClipSceneClassifier(env, session, embeds)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Could not load CLIP", e)
            null
        }
    }
}
