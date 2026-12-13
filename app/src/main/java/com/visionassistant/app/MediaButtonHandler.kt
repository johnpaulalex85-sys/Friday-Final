package com.visionassistant.app

import android.content.Context
import android.content.Intent
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.view.KeyEvent

/**
 * Listens for wired headset / Bluetooth earbud media button presses via MediaSession.
 * Single press triggers voice command listening; double press triggers scene description.
 */
class MediaButtonHandler(
    context: Context,
    private val onSinglePress: () -> Unit,
    private val onDoublePress: () -> Unit,
    private val onImmediatePress: (() -> Unit)? = null
) {
    private val main = Handler(Looper.getMainLooper())
    private var pendingSingle: Runnable? = null
    private var lastPressTime = 0L

    private val session = MediaSession(context.applicationContext, "VisionAssistantMedia").apply {
        @Suppress("DEPRECATION")
        setFlags(MediaSession.FLAG_HANDLES_MEDIA_BUTTONS or MediaSession.FLAG_HANDLES_TRANSPORT_CONTROLS)
        setPlaybackState(
            PlaybackState.Builder()
                .setActions(
                    PlaybackState.ACTION_PLAY_PAUSE or
                        PlaybackState.ACTION_PLAY or
                        PlaybackState.ACTION_PAUSE
                )
                .setState(PlaybackState.STATE_PLAYING, 0L, 1f)
                .build()
        )
        setCallback(object : MediaSession.Callback() {
            override fun onMediaButtonEvent(mediaButtonIntent: Intent): Boolean {
                val event = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    mediaButtonIntent.getParcelableExtra(Intent.EXTRA_KEY_EVENT, KeyEvent::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    mediaButtonIntent.getParcelableExtra(Intent.EXTRA_KEY_EVENT)
                } ?: return super.onMediaButtonEvent(mediaButtonIntent)

                if (event.action == KeyEvent.ACTION_DOWN && event.repeatCount == 0 && isMediaToggle(event.keyCode)) {
                    handlePress()
                    return true
                }
                return super.onMediaButtonEvent(mediaButtonIntent)
            }

            override fun onPlay() { handlePress() }
            override fun onPause() { handlePress() }
        })
        isActive = true
    }

    private fun isMediaToggle(keyCode: Int) = keyCode == KeyEvent.KEYCODE_HEADSETHOOK ||
        keyCode == KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE ||
        keyCode == KeyEvent.KEYCODE_MEDIA_PLAY ||
        keyCode == KeyEvent.KEYCODE_MEDIA_PAUSE

    private fun handlePress() {
        main.post { onImmediatePress?.invoke() }
        val now = System.currentTimeMillis()
        if (now - lastPressTime < DOUBLE_PRESS_MS) {
            pendingSingle?.let { main.removeCallbacks(it) }
            pendingSingle = null
            lastPressTime = 0L
            main.post { onDoublePress() }
        } else {
            lastPressTime = now
            val r = Runnable {
                pendingSingle = null
                onSinglePress()
            }
            pendingSingle = r
            main.postDelayed(r, DOUBLE_PRESS_MS)
        }
    }

    fun release() {
        pendingSingle?.let { main.removeCallbacks(it) }
        pendingSingle = null
        session.isActive = false
        session.release()
    }

    companion object {
        private const val DOUBLE_PRESS_MS = 340L
    }
}
