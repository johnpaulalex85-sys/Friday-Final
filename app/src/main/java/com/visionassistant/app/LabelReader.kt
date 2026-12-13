package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap

/**
 * Reads medicine strips and package labels by reusing TextReader,
 * prioritizing expiry, manufacturing date, batch number, and MRP before the rest of the text.
 * Never interprets dosage or claims a product is safe or expired.
 */
class LabelReader(
    context: Context,
    private val textReader: TextReader
) {
    private val appContext = context.applicationContext

    fun read(
        frame: Bitmap,
        meanLuma: Float,
        rotation: Int = 0,
        onResult: (success: Boolean, spokenText: String) -> Unit
    ) {
        textReader.read(frame, meanLuma, rotation) ocr@{ res ->
            if (!res.success && res.text.isBlank()) {
                val base = res.guidance ?: appContext.getString(R.string.label_no_date)
                val full = "$base ${appContext.getString(R.string.label_disclaimer)}"
                onResult(false, full)
                return@ocr
            }

            val raw = res.text
            val exp = extract(EXP_REGEX, raw)?.let(::speakableDate)
            val mfg = extract(MFG_REGEX, raw)?.let(::speakableDate)
            val batch = extract(BATCH_REGEX, raw)
            val mrp = extract(MRP_REGEX, raw)

            val parts = ArrayList<String>()
            if (exp != null) parts.add(appContext.getString(R.string.label_expiry, exp))
            if (mfg != null) parts.add(appContext.getString(R.string.label_mfg, mfg))
            if (batch != null) parts.add(appContext.getString(R.string.label_batch, batch))
            if (mrp != null) parts.add(appContext.getString(R.string.label_mrp, mrp))
            if (exp == null && mfg == null) {
                parts.add(appContext.getString(R.string.label_no_date))
            }

            if (raw.isNotBlank()) parts.add("$raw.")
            if (!res.guidance.isNullOrBlank()) parts.add(res.guidance)
            parts.add(appContext.getString(R.string.label_disclaimer))

            onResult(true, parts.joinToString(" "))
        }
    }

    private fun extract(regex: Regex, text: String): String? =
        regex.find(text)?.groupValues?.getOrNull(1)?.trim()?.takeIf { it.isNotBlank() }

    private fun speakableDate(raw: String): String =
        raw.replace(Regex("[/\\-.]+"), " ").replace(Regex("\\s+"), " ").trim()

    companion object {
        private const val DATE_PATTERN =
            "([0-3]?\\d[\\s./\\-](?:[01]?\\d|[a-zA-Z]{3,9})[\\s./\\-](?:20)?\\d{2}|(?:0?\\d|1[0-2]|[a-zA-Z]{3,9})[\\s./\\-](?:20)?\\d{2})"

        private val EXP_REGEX = Regex(
            "(?:exp(?:iry)?(?:\\s*date)?|use\\s*(?:before|by)|best\\s*before)\\s*[:.\\-]?\\s*$DATE_PATTERN",
            RegexOption.IGNORE_CASE
        )
        private val MFG_REGEX = Regex(
            "(?:mfg|mfd|manufactured)(?:\\s*date)?\\s*[:.\\-]?\\s*$DATE_PATTERN",
            RegexOption.IGNORE_CASE
        )
        private val BATCH_REGEX = Regex(
            "(?:batch(?:\\s*no)?|b\\.?\\s*no|lot(?:\\s*no)?)\\s*[:.\\-]?\\s*([a-zA-Z0-9][a-zA-Z0-9\\-/]{1,15})",
            RegexOption.IGNORE_CASE
        )
        private val MRP_REGEX = Regex(
            "(?:m\\.?\\s*r\\.?\\s*p\\.?)\\s*[:.\\-]?\\s*(?:rs\\.?|inr|₹)?\\s*(\\d+(?:\\.\\d{1,2})?)",
            RegexOption.IGNORE_CASE
        )
    }
}
