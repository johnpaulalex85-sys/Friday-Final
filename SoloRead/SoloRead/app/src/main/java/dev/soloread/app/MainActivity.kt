package dev.soloread.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.view.*
import android.widget.*
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import dev.soloread.ocr.OfflineReader
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val reader = OfflineReader()
    private val worker = Executors.newSingleThreadExecutor()
    private val ui by lazy { ContextCompat.getMainExecutor(this) }
    private lateinit var preview: PreviewView
    private lateinit var output: TextView
    private lateinit var audio: TextView
    private lateinit var readButton: Button
    private lateinit var speech: TextToSpeech
    private var voiceReady = false
    private var capture: ImageCapture? = null
    private var last = ""
    private var generation = 0
    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) connect() else show("Camera permission required. Tap Read to retry or enable Camera in Settings.")
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(9,24,34))
            setPadding(24,24,24,24)
        }
        fun label(size: Float) = TextView(this).apply {
            textSize = size
            setTextColor(Color.WHITE)
            setPadding(8,12,8,12)
        }
        panel.addView(label(26f).apply { text = "SoloRead" })
        audio = label(16f).apply {
            text = "Starting offline speech…"
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        panel.addView(audio)
        preview = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        panel.addView(preview, LinearLayout.LayoutParams(-1,0,1.3f))
        output = label(22f)
        panel.addView(ScrollView(this).apply { addView(output) }, LinearLayout.LayoutParams(-1,0,1f))
        fun button(title: String, action: () -> Unit) = Button(this).apply {
            text = title
            textSize = 20f
            minHeight = (64 * resources.displayMetrics.density).toInt()
            setOnClickListener { action() }
        }
        readButton = button("Read text") { scan() }.apply {
            setBackgroundColor(Color.rgb(99,237,206))
            setTextColor(Color.BLACK)
        }
        panel.addView(readButton, -1, -2)
        val controls = LinearLayout(this)
        controls.addView(button("Repeat") { show(last.ifBlank { "No previous reading." }) },
            LinearLayout.LayoutParams(0,-2,1f))
        controls.addView(button("Stop") { cancelReading() }, LinearLayout.LayoutParams(0,-2,1f))
        panel.addView(controls)
        setContentView(panel)
        speech = TextToSpeech(applicationContext) { status ->
            ui.execute {
                if (isDestroyed) return@execute
                val voice = if (status == TextToSpeech.SUCCESS) speech.voices?.filter {
                    it.locale.language == "en" && !it.isNetworkConnectionRequired &&
                        "notInstalled" !in it.features.orEmpty()
                }?.maxByOrNull { it.quality } else null
                voiceReady = voice != null && speech.setVoice(voice) == TextToSpeech.SUCCESS
                audio.text = if (voiceReady) "English • Offline speech" else
                    "Install an offline English voice in Android TTS settings and reopen SoloRead."
                output.accessibilityLiveRegion = if (voiceReady) View.ACCESSIBILITY_LIVE_REGION_NONE
                    else View.ACCESSIBILITY_LIVE_REGION_POLITE
            }
        }
        requestCamera()
    }

    private fun requestCamera() {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
            connect() else permission.launch(Manifest.permission.CAMERA)
    }

    private fun connect() {
        readButton.isEnabled = false
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (!isDestroyed) {
                try {
                    val provider = future.get()
                    val view = Preview.Builder().build()
                    view.setSurfaceProvider(preview.surfaceProvider)
                    val photo = ImageCapture.Builder()
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build()
                    val lens = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA))
                        CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                    provider.bindToLifecycle(this, lens, view, photo)
                    capture = photo
                    show("Point at printed text and tap Read text.")
                } catch (_: Exception) {
                    show("Camera unavailable. Tap Read to retry.")
                }
                readButton.isEnabled = true
            }
        }, ui)
    }

    private fun scan() {
        val camera = capture ?: return requestCamera()
        if (!readButton.isEnabled) return
        val token = ++generation
        readButton.isEnabled = false
        show("Reading.")
        camera.targetRotation = preview.display?.rotation ?: Surface.ROTATION_0
        fun finish(message: String) {
            if (generation != token) return
            readButton.isEnabled = true
            show(message)
        }
        camera.takePicture(worker, object : ImageCapture.OnImageCapturedCallback() {
            override fun onError(exception: ImageCaptureException) {
                ui.execute { finish("Capture failed. Try again.") }
            }

            override fun onCaptureSuccess(image: ImageProxy) {
                val angle = image.imageInfo.rotationDegrees
                val bitmap = try { image.toBitmap() } catch (_: Exception) { null }
                    finally { image.close() }
                ui.execute {
                    if (generation != token) return@execute
                    if (bitmap == null) {
                        finish("Image unavailable. Try again.")
                        return@execute
                    }
                    val accepted = reader.read(bitmap, angle) { result ->
                        if (generation == token) {
                            val message = listOf(result.hint, result.text)
                                .filter { it.isNotBlank() }.joinToString("\n")
                            if (result.text.isNotEmpty()) last = message
                            finish(message)
                        }
                    }
                    if (!accepted) finish("Still processing. Please try again.")
                }
            }
        })
    }

    private fun show(message: String) {
        output.text = message
        (output.parent as ScrollView).scrollTo(0,0)
        if (!voiceReady || !lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) return
        speech.stop()
        val limit = TextToSpeech.getMaxSpeechInputLength() - 1
        var start = 0
        while (start < message.length) {
            var end = minOf(start + limit, message.length)
            if (end < message.length) {
                if (message[end-1].isHighSurrogate()) end--
                val space = message.lastIndexOf(' ', end-1)
                if (space > start + limit/2) end = space + 1
            }
            if (speech.speak(message.substring(start,end), TextToSpeech.QUEUE_ADD, null,
                    "read-$generation-$start") == TextToSpeech.ERROR) {
                audio.text = "Speech unavailable. Check installed English voice data."
                break
            }
            start = end
        }
    }

    private fun cancelReading() {
        generation++
        if (!readButton.isEnabled && capture != null) {
            readButton.isEnabled = true
            output.text = last.ifBlank { "Reading stopped." }
        }
        speech.stop()
    }

    override fun onStop() {
        cancelReading()
        super.onStop()
    }

    override fun onDestroy() {
        reader.close()
        worker.shutdown()
        speech.shutdown()
        super.onDestroy()
    }
}
