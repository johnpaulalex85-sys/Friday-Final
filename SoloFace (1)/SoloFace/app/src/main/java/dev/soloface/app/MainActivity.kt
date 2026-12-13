package dev.soloface.app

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
import dev.soloface.faces.FaceEngine
import android.app.AlertDialog
import android.graphics.Bitmap
import android.graphics.Matrix
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val engine = lazy { FaceEngine(applicationContext) }
    private var front = false
    @Volatile private var closed = false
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
    @Volatile private var generation = 0
    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) connect() else show("Camera permission required. Tap Identify to retry or enable Camera in Settings.")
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
        panel.addView(label(26f).apply { text = "SoloFace" })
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
            textSize = 17f
            minHeight = (54 * resources.displayMetrics.density).toInt()
            setOnClickListener { action() }
        }
        readButton = button("Identify face") { scan() }.apply {
            setBackgroundColor(Color.rgb(99,237,206))
            setTextColor(Color.BLACK)
        }
        panel.addView(readButton, -1, -2)
        fun row(left: Button, right: Button) {
            val controls = LinearLayout(this)
            controls.addView(left, LinearLayout.LayoutParams(0,-2,1f))
            controls.addView(right, LinearLayout.LayoutParams(0,-2,1f))
            panel.addView(controls)
        }
        row(button("Register") { register() }, button("People") { people() })
        row(button("Switch lens") {
            if (readButton.isEnabled) {
                front = !front
                connect()
            }
        }, button("Repeat") { show(last.ifBlank { "No previous result." }) })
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
                    "Install an offline English voice in Android TTS settings and reopen SoloFace."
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
                    val desired = if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
                    val lens = if (provider.hasCamera(desired)) desired else
                        if (front) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                    front = lens == CameraSelector.DEFAULT_FRONT_CAMERA
                    capture = null
                    provider.unbindAll()
                    provider.bindToLifecycle(this, lens, view, photo)
                    capture = photo
                    show((if (front) "Front camera. " else "Rear camera. ") + "Frame one person and tap Identify.")
                } catch (_: Exception) {
                    show("Camera unavailable. Tap Identify to retry.")
                }
                readButton.isEnabled = true
            }
        }, ui)
    }

    private fun register() {
        if (!readButton.isEnabled) return
        if (capture == null) return requestCamera()
        val field = EditText(this).apply {
            hint = "Person’s name"
            setSingleLine()
            filters = arrayOf(android.text.InputFilter.LengthFilter(48))
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
        }
        AlertDialog.Builder(this).setTitle("Register a face")
            .setMessage("Ask permission first. Centre one face. The name and face data stay on this phone. Use the same name to add a sample.")
            .setView(field).setNegativeButton("Cancel",null)
            .setPositiveButton("Save face") { _, _ ->
                val name = field.text.toString().trim()
                if (name.isEmpty()) show("Please enter a name.") else scan(name)
            }.show()
    }

    private fun people() {
        if (!readButton.isEnabled) return
        val token = generation
        worker.execute {
            val names = runCatching { engine.value.names() }.getOrNull()
            ui.execute {
                if (generation == token && !isFinishing) {
                    when {
                        names == null -> show("Cannot open saved profiles.")
                        names.isEmpty() -> show("No saved people.")
                        else -> AlertDialog.Builder(this).setTitle("Select a person to remove")
                            .setItems(names.toTypedArray()) { _, index -> confirmDelete(names[index]) }
                            .setNegativeButton("Close",null).show()
                    }
                }
            }
        }
    }

    private fun confirmDelete(name: String) {
        AlertDialog.Builder(this).setTitle("Delete all samples for $name?")
            .setNegativeButton("Cancel",null).setPositiveButton("Delete") { _, _ ->
                val token = ++generation
                worker.execute {
                    val ok = runCatching { engine.value.delete(name) }.isSuccess
                    ui.execute {
                        if (generation == token) {
                            last = ""
                            show(if (ok) "Profile removed." else "Could not remove profile.")
                        }
                    }
                }
            }.show()
    }

    private fun scan(name: String? = null) {
        val camera = capture ?: return requestCamera()
        if (!readButton.isEnabled) return
        val token = ++generation
        readButton.isEnabled = false
        show("Hold steady.")
        camera.targetRotation = preview.display?.rotation ?: Surface.ROTATION_0
        fun finish(message: String) {
            if (generation != token) return
            readButton.isEnabled = true
            last = message
            show(message)
        }
        camera.takePicture(ui, object : ImageCapture.OnImageCapturedCallback() {
            override fun onError(exception: ImageCaptureException) {
                finish("Capture failed. Try again.")
            }

            override fun onCaptureSuccess(image: ImageProxy) {
                if (closed || generation != token) {
                    image.close()
                    return
                }
                worker.execute {
                    val message = try {
                        val angle = image.imageInfo.rotationDegrees
                        val raw = image.toBitmap()
                        val upright = if (angle == 0) raw else Bitmap.createBitmap(
                            raw,0,0,raw.width,raw.height,Matrix().apply { postRotate(angle.toFloat()) },true)
                        if (token == generation) engine.value.scan(upright,name) else ""
                    } catch (_: Exception) {
                        "Could not process the face or open saved data. Try again."
                    } finally {
                        image.close()
                    }
                    ui.execute { finish(message) }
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

    private fun cancelScan() {
        generation++
        if (!readButton.isEnabled && capture != null) {
            readButton.isEnabled = true
            output.text = last.ifBlank { "Scan stopped." }
        }
        speech.stop()
    }

    override fun onStop() {
        cancelScan()
        super.onStop()
    }

    override fun onDestroy() {
        closed = true
        generation++
        worker.execute { if (engine.isInitialized()) engine.value.close() }
        worker.shutdown()
        speech.shutdown()
        super.onDestroy()
    }
}
