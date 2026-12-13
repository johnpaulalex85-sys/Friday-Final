package com.visionassistant.app

import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import dev.soloread.ocr.OfflineReader

data class OcrResult(
    val text: String,
    val guidance: String?,
    val success: Boolean
)

/**
 * On-device OCR powered by SoloRead's [OfflineReader] (`:ocr` module),
 * preserving Vision Assistant's framing and low-light guidance contract
 * and formatting multi-line text for smooth full-page speech.
 */
class TextReader {
    private val main = Handler(Looper.getMainLooper())
    private var reader: OfflineReader? = null

    private fun getOrCreateReader(): OfflineReader =
        reader ?: OfflineReader().also { reader = it }

    fun read(
        frame: Bitmap,
        meanLuma: Float = 128f,
        rotation: Int = 0,
        onResult: (OcrResult) -> Unit
    ) {
        val task = Runnable {
            val engine = getOrCreateReader()
            val accepted = engine.read(frame, rotation) { reading ->
                val cleaned = formatForSpeech(reading.text)
                if (cleaned.isBlank()) {
                    val guidance = if (meanLuma < 45f) {
                        "Too dark to read clearly. Turn on a light or move to a brighter place."
                    } else {
                        reading.hint.ifBlank { "No readable text. Check lighting and hold steady." }
                    }
                    onResult(OcrResult("", guidance, false))
                } else {
                    val guidance = reading.hint.ifBlank { null }
                    onResult(OcrResult(cleaned, guidance, true))
                }
            }
            if (!accepted) {
                onResult(OcrResult("", "Still reading text. Please wait.", false))
            }
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            task.run()
        } else {
            main.post(task)
        }
    }

    fun close() {
        val task = Runnable {
            reader?.close()
            reader = null
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            task.run()
        } else {
            main.post(task)
        }
    }

    companion object {
        fun formatForSpeech(raw: String): String {
            if (raw.isBlank()) return ""
            val normalized = raw
                .replace("\r\n", "\n")
                .replace('\r', '\n')
                .replace(Regex("-\\n\\s*"), "")
                .trim()
            if (normalized.isEmpty()) return ""

            val paragraphs = normalized.split(Regex("\\n{2,}"))
            val joinedParagraphs = paragraphs.mapNotNull { para ->
                val lines = para.lines().map { it.trim() }.filter { it.isNotEmpty() }
                if (lines.isEmpty()) return@mapNotNull null
                val sb = StringBuilder()
                for (line in lines) {
                    if (sb.isNotEmpty()) {
                        val lastChar = sb[sb.length - 1]
                        if (lastChar !in ".!?:;,") sb.append(' ') else sb.append(' ')
                    }
                    sb.append(line)
                }
                sb.toString()
            }
            val out = StringBuilder()
            for (para in joinedParagraphs) {
                if (out.isNotEmpty()) {
                    val prev = out[out.length - 1]
                    if (prev !in ".!?:;") out.append('.')
                    out.append(' ')
                }
                out.append(para)
            }
            return out.toString()
                .replace(Regex("\\s+"), " ")
                .trim()
        }
    }
}
