package dev.soloread.ocr

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions

data class Reading(val text: String, val hint: String = "")

/** Main thread API. Caller owns the bitmap and must leave it unchanged until completion. */
class OfflineReader : AutoCloseable {
    private val engine = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    private var busy = false
    private var closed = false

    /** Returns false if busy or closed. Closing suppresses pending delivery. */
    fun read(bitmap: Bitmap, rotation: Int = 0, callback: (Reading) -> Unit): Boolean {
        if (closed || busy) return false
        busy = true
        val error = Reading("", "Reading failed. Please try again.")
        val task = try {
            engine.process(InputImage.fromBitmap(bitmap, rotation))
        } catch (_: Exception) {
            busy = false
            callback(error)
            return true
        }
        task.addOnCompleteListener { t ->
            busy = false
            if (closed) {
                engine.close()
                return@addOnCompleteListener
            }
            if (!t.isSuccessful) {
                callback(error)
                return@addOnCompleteListener
            }
            val result = t.result
            val w = if (rotation % 180 == 0) bitmap.width else bitmap.height
            val h = if (rotation % 180 == 0) bitmap.height else bitmap.width
            val sortedBlocks = result.textBlocks.sortedWith(
                compareBy<com.google.mlkit.vision.text.Text.TextBlock> { block ->
                    val b = block.boundingBox
                    if (b == null) Int.MAX_VALUE else b.top / 24
                }.thenBy { block -> block.boundingBox?.left ?: Int.MAX_VALUE }
            )
            val orderedText = if (sortedBlocks.isEmpty()) {
                result.text.trim()
            } else {
                sortedBlocks.joinToString("\n\n") { it.text.trim() }.trim()
            }
            val boxes = result.textBlocks.mapNotNull { it.boundingBox }
            val hint = when {
                orderedText.isBlank() -> "No readable text. Check lighting and hold steady."
                boxes.any { it.left < w*.03 || it.top < h*.03 || it.right > w*.97 || it.bottom > h*.97 } ->
                    "Text may be cut off. Move the phone back slightly."
                else -> ""
            }
            callback(Reading(orderedText, hint))
        }
        return true
    }

    override fun close() {
        if (closed) return
        closed = true
        if (!busy) engine.close()
    }
}
