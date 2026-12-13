package com.visionassistant.app

import android.content.Context
import android.content.Intent
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import java.util.Locale

/** Wraps Android SpeechRecognizer. Call listen() from the main thread. Prefers offline recognition. */
class VoiceController(
    private val context: Context,
    private val onText: (String) -> Unit,
    private val onError: (String, Int) -> Unit
) {
    private val main = Handler(Looper.getMainLooper())
    private var timeoutRunnable: Runnable? = null
    private var recognizer: SpeechRecognizer? = null
    @Volatile var listening = false
        private set

    private val listener = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
            try { ToneGenerator(AudioManager.STREAM_MUSIC, 70).startTone(ToneGenerator.TONE_PROP_BEEP, 120) } catch (_: Exception) {}
        }
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onPartialResults(partialResults: Bundle?) {}
        override fun onEvent(eventType: Int, params: Bundle?) {}
        override fun onError(error: Int) {
            clearTimeout()
            listening = false
            val msg = when (error) {
                SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
                    "I didn't catch that. Say help for commands."
                SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
                    "Microphone permission is needed for voice commands."
                else ->
                    "Voice recognition problem. Please try again."
            }
            onError(msg, error)
        }
        override fun onResults(results: Bundle?) {
            clearTimeout()
            listening = false
            val list = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
            if (list.isNullOrEmpty()) {
                onError("I didn't catch that. Say help for commands.", SpeechRecognizer.ERROR_NO_MATCH)
            } else {
                onText(list[0])
            }
        }
    }

    private fun clearTimeout() {
        timeoutRunnable?.let { main.removeCallbacks(it) }
        timeoutRunnable = null
    }

    fun available() = SpeechRecognizer.isRecognitionAvailable(context)

    fun listen(maxDurationMs: Long = 0L) {
        if (listening) return
        if (!available()) {
            onError("Speech recognition is not available on this phone.", -1)
            return
        }
        val r = recognizer ?: SpeechRecognizer.createSpeechRecognizer(context).also {
            it.setRecognitionListener(listener); recognizer = it
        }
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
        }
        listening = true
        clearTimeout()
        if (maxDurationMs > 0L) {
            val task = Runnable {
                if (listening) {
                    listening = false
                    try { recognizer?.cancel() } catch (_: Exception) {}
                    onError("I didn't catch that.", SpeechRecognizer.ERROR_SPEECH_TIMEOUT)
                }
            }
            timeoutRunnable = task
            main.postDelayed(task, maxDurationMs)
        }
        r.startListening(intent)
    }

    fun stop() {
        clearTimeout()
        if (!listening) return
        listening = false
        try { recognizer?.cancel() } catch (_: Exception) {}
    }

    fun destroy() {
        clearTimeout()
        try { recognizer?.destroy() } catch (_: Exception) {}
        recognizer = null
        listening = false
    }
}
