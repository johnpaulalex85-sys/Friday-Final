package com.visionassistant.app

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

class Speaker(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private val pending = ArrayList<Triple<String, Boolean, (() -> Unit)?>>()
    private val callbacks = ConcurrentHashMap<String, () -> Unit>()
    @Volatile private var ready = false
    @Volatile var speechRate: Float = prefs.getFloat(KEY_SPEECH_RATE, DEFAULT_RATE).coerceIn(MIN_RATE, MAX_RATE)
        private set
    @Volatile var lastSpoken: String = ""
        private set
    private lateinit var tts: TextToSpeech

    init {
        tts = TextToSpeech(context.applicationContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts.language = Locale.getDefault()
                tts.setSpeechRate(speechRate)
                tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(id: String?) {}
                    override fun onDone(id: String?) { finish(id) }
                    @Deprecated("Deprecated in Java")
                    override fun onError(id: String?) { finish(id) }
                    override fun onStop(id: String?, interrupted: Boolean) { id?.let { callbacks.remove(it) } }
                })
                ready = true
                synchronized(pending) {
                    pending.forEach { speak(it.first, it.second, onDone = it.third) }
                    pending.clear()
                }
            } else {
                val dropped = synchronized(pending) {
                    val copy = pending.toList()
                    pending.clear()
                    copy
                }
                dropped.forEach { (_, _, cb) -> cb?.let { main.post(it) } }
            }
        }
    }

    private fun finish(id: String?) {
        id?.let { callbacks.remove(it) }?.let { main.post(it) }
    }

    /** interrupt = true cuts off whatever is being said. onDone runs on the main thread. */
    fun speak(
        text: String,
        interrupt: Boolean = false,
        remember: Boolean = true,
        onDone: (() -> Unit)? = null
    ) {
        if (remember && text.isNotBlank()) lastSpoken = text
        if (!ready) {
            synchronized(pending) { pending.add(Triple(text, interrupt, onDone)) }
            return
        }
        val baseMode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        val limit = (TextToSpeech.getMaxSpeechInputLength() - 1).coerceAtLeast(500)
        if (text.length <= limit) {
            val id = "va-${System.nanoTime()}"
            onDone?.let { callbacks[id] = it }
            tts.speak(text, baseMode, null, id)
            return
        }

        // Split long OCR text at word boundaries (matching SoloRead) so TTS never truncates/fails.
        val chunks = ArrayList<String>()
        var start = 0
        while (start < text.length) {
            var end = minOf(start + limit, text.length)
            if (end < text.length) {
                if (text[end - 1].isHighSurrogate()) end--
                val space = text.lastIndexOf(' ', end - 1)
                if (space > start + limit / 2) end = space + 1
            }
            chunks.add(text.substring(start, end))
            start = end
        }
        chunks.forEachIndexed { idx, chunk ->
            val mode = if (idx == 0) baseMode else TextToSpeech.QUEUE_ADD
            val isLast = idx == chunks.lastIndex
            val id = "va-${System.nanoTime()}-$idx"
            if (isLast) onDone?.let { callbacks[id] = it }
            tts.speak(chunk, mode, null, id)
        }
    }

    /** Hazard alerts: urgent ones interrupt, normal ones are dropped if speech is busy (no stale queue). */
    fun alert(text: String, urgent: Boolean) {
        if (!ready) return
        if (urgent) speak(text, interrupt = true, remember = true)
        else if (!tts.isSpeaking) speak(text, interrupt = false, remember = true)
    }

    fun adjustRate(delta: Float): Float {
        speechRate = (speechRate + delta).coerceIn(MIN_RATE, MAX_RATE)
        prefs.edit().putFloat(KEY_SPEECH_RATE, speechRate).apply()
        if (ready) tts.setSpeechRate(speechRate)
        return speechRate
    }

    fun resetRate(): Float {
        speechRate = DEFAULT_RATE
        prefs.edit().putFloat(KEY_SPEECH_RATE, speechRate).apply()
        if (ready) tts.setSpeechRate(speechRate)
        return speechRate
    }

    fun repeatLast(onEmpty: String = "Nothing has been spoken yet.") {
        val msg = lastSpoken.ifBlank { onEmpty }
        speak(msg, interrupt = true, remember = false)
    }

    fun stop() {
        synchronized(pending) { pending.clear() }
        callbacks.clear()
        if (ready) tts.stop()
    }

    fun shutdown() {
        callbacks.clear()
        if (::tts.isInitialized) { tts.stop(); tts.shutdown() }
    }

    companion object {
        private const val KEY_SPEECH_RATE = "speech_rate"
        private const val DEFAULT_RATE = 1.1f
        private const val MIN_RATE = 0.75f
        private const val MAX_RATE = 1.85f
    }
}
