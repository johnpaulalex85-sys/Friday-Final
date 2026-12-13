package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.google.mlkit.vision.barcode.BarcodeScanning
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.common.InputImage

/**
 * Optional hook for future local/offline product database lookup by barcode digits.
 * Networking is intentionally omitted so the app remains 100% offline.
 */
fun interface ProductLookupHook {
    fun lookupProductName(barcodeDigits: String): String?
}

/**
 * On-device barcode and QR reader using bundled ML Kit barcode scanning.
 * Never opens URLs or initiates payments.
 */
class BarcodeReader(
    context: Context,
    var productLookupHook: ProductLookupHook? = null
) {
    private val appContext = context.applicationContext
    private val scanner = BarcodeScanning.getClient()

    fun scanFrame(frame: Bitmap, onResult: (String?) -> Unit) {
        scanner.process(InputImage.fromBitmap(frame, 0))
            .addOnSuccessListener { barcodes ->
                val first = barcodes.firstOrNull()
                if (first == null) {
                    onResult(null)
                } else {
                    onResult(formatBarcode(first))
                }
            }
            .addOnFailureListener {
                onResult(null)
            }
    }

    private fun formatBarcode(b: Barcode): String {
        val raw = (b.rawValue ?: b.displayValue ?: "").trim()
        val lower = raw.lowercase()

        // 1. Payment QR codes (UPI / Indian payment URIs) - read payee info only, never start payment.
        if (isPaymentCode(lower)) {
            val payee = extractPayee(raw)
            return if (!payee.isNullOrBlank()) {
                appContext.getString(R.string.barcode_payment_to, payee)
            } else {
                appContext.getString(R.string.barcode_payment)
            }
        }

        // 2. Web links - speak domain only, never open URL.
        if (b.valueType == Barcode.TYPE_URL || lower.startsWith("http://") || lower.startsWith("https://")) {
            val url = b.url?.url ?: raw
            val domain = try {
                Uri.parse(url).host?.removePrefix("www.")?.takeIf { it.isNotBlank() } ?: url
            } catch (_: Exception) {
                url
            }
            return appContext.getString(R.string.barcode_link, domain)
        }

        // 3. Product barcodes - speak digits in groups and call optional offline lookup hook.
        if (isProductBarcode(b, raw)) {
            val digits = raw.filter { it.isDigit() }.ifBlank { raw }
            val grouped = formatDigitGroups(digits)
            val productName = productLookupHook?.lookupProductName(digits)
            return if (!productName.isNullOrBlank()) {
                appContext.getString(R.string.barcode_product_named, productName, grouped)
            } else {
                appContext.getString(R.string.barcode_product, grouped)
            }
        }

        val text = (b.displayValue ?: raw).ifBlank { "empty" }
        return if (b.format == Barcode.FORMAT_QR_CODE) {
            appContext.getString(R.string.barcode_qr_text, text)
        } else {
            appContext.getString(R.string.barcode_other, text)
        }
    }

    private fun isPaymentCode(lower: String): Boolean =
        lower.startsWith("upi://") ||
            lower.startsWith("paytm://") ||
            lower.startsWith("phonepe://") ||
            lower.startsWith("gpay://") ||
            lower.startsWith("tez://") ||
            lower.startsWith("bhim://") ||
            "upi://pay" in lower

    private fun extractPayee(raw: String): String? {
        return try {
            val uri = Uri.parse(raw)
            uri.getQueryParameter("pn")?.trim()?.takeIf { it.isNotBlank() }
                ?: uri.getQueryParameter("pa")?.trim()?.takeIf { it.isNotBlank() }
        } catch (_: Exception) {
            null
        }
    }

    private fun isProductBarcode(b: Barcode, raw: String): Boolean {
        if (b.valueType == Barcode.TYPE_PRODUCT) return true
        return when (b.format) {
            Barcode.FORMAT_EAN_13,
            Barcode.FORMAT_EAN_8,
            Barcode.FORMAT_UPC_A,
            Barcode.FORMAT_UPC_E,
            Barcode.FORMAT_ITF,
            Barcode.FORMAT_CODABAR -> true
            Barcode.FORMAT_CODE_128,
            Barcode.FORMAT_CODE_39 -> raw.isNotEmpty() && raw.all { it.isDigit() }
            else -> false
        }
    }

    private fun formatDigitGroups(digits: String): String {
        val sb = StringBuilder()
        var idx = 0
        while (idx < digits.length) {
            if (idx > 0) sb.append(", ")
            val end = minOf(idx + 4, digits.length)
            for (i in idx until end) {
                if (i > idx) sb.append(' ')
                sb.append(digits[i])
            }
            idx = end
        }
        return sb.toString()
    }

    fun close() {
        try { scanner.close() } catch (_: Exception) {}
    }
}
