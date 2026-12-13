package dev.soloread.ocr

import android.graphics.*
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class ReaderTest {
    @Test fun readsPrintedSample() {
        val device = InstrumentationRegistry.getInstrumentation()
        val image = Bitmap.createBitmap(900, 250, Bitmap.Config.ARGB_8888)
        Canvas(image).apply {
            drawColor(Color.WHITE)
            drawText("ROOM 204", 90f, 165f, Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.BLACK
                textSize = 110f
            })
        }
        val done = CountDownLatch(1)
        var text = ""
        lateinit var reader: OfflineReader
        device.runOnMainSync {
            reader = OfflineReader()
            reader.read(image) {
                text = it.text
                done.countDown()
            }
        }
        try {
            assertTrue(done.await(30, TimeUnit.SECONDS))
            assertTrue(text.contains("ROOM", true) && text.contains("204"))
        } finally {
            device.runOnMainSync { reader.close() }
        }
    }
}
