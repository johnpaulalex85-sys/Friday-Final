package com.visionassistant.app

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.KeyEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var introOverlay: IntroOverlayView
    private lateinit var gestureSurface: GestureSurfaceView
    private lateinit var status: TextView
    private lateinit var helperPanel: LinearLayout
    private lateinit var btnToggleHelpers: Button
    private lateinit var btnAlerts: Button
    private lateinit var btnPractice: Button
    private lateinit var textModeBar: LinearLayout
    private lateinit var tvTextModeContent: TextView
    private lateinit var btnTextReadAgain: Button
    private lateinit var btnTextStop: Button
    private lateinit var faceModeBar: LinearLayout
    private lateinit var tvFaceModeContent: TextView
    private lateinit var btnFaceIdentifyAgain: Button
    private lateinit var btnFaceStop: Button

    private var service: VisionService? = null
    private var bound = false
    private var nameDialog: AlertDialog? = null
    private var nameInputField: EditText? = null

    private val main = Handler(Looper.getMainLooper())
    private var lastVolUpMs = 0L
    private var lastVolDownMs = 0L
    private var pendingVolUp: Runnable? = null
    private var pendingVolDown: Runnable? = null

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        if (has(Manifest.permission.CAMERA)) {
            startAndBindVisionService()
        } else {
            status.text = "Camera permission is required."
        }
    }

    private fun has(p: String) = ContextCompat.checkSelfPermission(this, p) == PackageManager.PERMISSION_GRANTED

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val s = (binder as? VisionService.LocalBinder)?.service() ?: return
            service = s
            bound = true
            s.onUiUpdate = { state -> renderUi(state) }
            s.onNameDialogState = { visible, errorHint -> updateNameDialog(visible, errorHint) }
            s.setUiVisibility(!isStoppedState())
            s.attachPreview(previewView)
            if (has(Manifest.permission.CAMERA)) s.ensureCameraStarted()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
            bound = false
        }
    }

    private fun isStoppedState(): Boolean =
        !lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.STARTED)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
        overlay = findViewById(R.id.overlay)
        introOverlay = findViewById(R.id.introOverlay)
        gestureSurface = findViewById(R.id.gestureSurface)
        status = findViewById(R.id.status)
        helperPanel = findViewById(R.id.helperPanel)
        btnToggleHelpers = findViewById(R.id.btnToggleHelpers)
        btnAlerts = findViewById(R.id.btnAlerts)
        btnPractice = findViewById(R.id.btnPractice)
        textModeBar = findViewById(R.id.textModeBar)
        tvTextModeContent = findViewById(R.id.tvTextModeContent)
        btnTextReadAgain = findViewById(R.id.btnTextReadAgain)
        btnTextStop = findViewById(R.id.btnTextStop)
        faceModeBar = findViewById(R.id.faceModeBar)
        tvFaceModeContent = findViewById(R.id.tvFaceModeContent)
        btnFaceIdentifyAgain = findViewById(R.id.btnFaceIdentifyAgain)
        btnFaceStop = findViewById(R.id.btnFaceStop)

        gestureSurface.onTouchStart = { service?.stopIntroIfPlaying() }
        gestureSurface.onAction = { action -> service?.performAction(action) }

        btnToggleHelpers.setOnClickListener {
            service?.stopIntroIfPlaying()
            val show = helperPanel.visibility != View.VISIBLE
            helperPanel.visibility = if (show) View.VISIBLE else View.GONE
            btnToggleHelpers.text = if (show) "Hide" else "Buttons"
        }

        findViewById<Button>(R.id.btnListen).setOnClickListener { service?.performAction(GestureAction.LISTEN) }
        findViewById<Button>(R.id.btnRead).setOnClickListener { service?.performAction(GestureAction.READ_TEXT) }
        findViewById<Button>(R.id.btnDescribe).setOnClickListener { service?.performAction(GestureAction.DESCRIBE) }
        findViewById<Button>(R.id.btnWho).setOnClickListener { service?.performAction(GestureAction.WHO_IS_THIS) }
        btnAlerts.setOnClickListener { service?.performAction(GestureAction.TOGGLE_ALERTS) }
        btnPractice.setOnClickListener { service?.performAction(GestureAction.TOGGLE_PRACTICE) }
        findViewById<Button>(R.id.btnHelp).setOnClickListener { service?.performAction(GestureAction.HELP) }
        findViewById<Button>(R.id.btnBarcode).setOnClickListener { service?.performAction(GestureAction.SCAN_BARCODE) }
        findViewById<Button>(R.id.btnColour).setOnClickListener { service?.performAction(GestureAction.IDENTIFY_COLOUR) }
        findViewById<Button>(R.id.btnLabel).setOnClickListener { service?.performAction(GestureAction.READ_LABEL) }
        findViewById<Button>(R.id.btnCurrency).setOnClickListener { service?.performAction(GestureAction.IDENTIFY_CURRENCY) }
        findViewById<Button>(R.id.btnFaceMode).setOnClickListener { service?.performAction(GestureAction.FACE_MODE) }
        findViewById<Button>(R.id.btnTextMode).setOnClickListener { service?.performAction(GestureAction.TEXT_MODE) }
        findViewById<Button>(R.id.btnWalkingMode).setOnClickListener { service?.performAction(GestureAction.WALKING_MODE) }
        btnTextReadAgain.setOnClickListener { service?.performAction(GestureAction.READ_TEXT) }
        btnTextStop.setOnClickListener { service?.performAction(GestureAction.WALKING_MODE) }
        btnFaceIdentifyAgain.setOnClickListener { service?.performAction(GestureAction.FACE_MODE) }
        btnFaceStop.setOnClickListener { service?.performAction(GestureAction.WALKING_MODE) }

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                when {
                    service?.isFaceFlowActive() == true -> service?.cancelFaceFlow()
                    service?.currentMode == AppMode.TEXT ||
                        service?.currentMode == AppMode.FACE_RECOGNITION ->
                        service?.performAction(GestureAction.WALKING_MODE)
                    else -> {
                        isEnabled = false
                        onBackPressedDispatcher.onBackPressed()
                    }
                }
            }
        })

        val needed = buildList {
            if (!has(Manifest.permission.CAMERA)) add(Manifest.permission.CAMERA)
            if (!has(Manifest.permission.RECORD_AUDIO)) add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && !has(Manifest.permission.POST_NOTIFICATIONS)) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        if (needed.isEmpty()) {
            startAndBindVisionService()
        } else {
            permissions.launch(needed.toTypedArray())
        }
    }

    private fun startAndBindVisionService() {
        val intent = Intent(this, VisionService::class.java)
        ContextCompat.startForegroundService(this, intent)
        bindService(intent, connection, Context.BIND_AUTO_CREATE)
    }

    override fun onStart() {
        super.onStart()
        service?.setUiVisibility(true)
        if (has(Manifest.permission.CAMERA) && !bound) {
            bindService(Intent(this, VisionService::class.java), connection, Context.BIND_AUTO_CREATE)
        } else {
            service?.attachPreview(previewView)
        }
    }

    override fun onStop() {
        dismissNameDialog()
        service?.setUiVisibility(false)
        service?.detachPreview()
        super.onStop()
    }

    override fun onDestroy() {
        pendingVolUp?.let { main.removeCallbacks(it) }
        pendingVolDown?.let { main.removeCallbacks(it) }
        dismissNameDialog()
        service?.onUiUpdate = null
        service?.onNameDialogState = null
        if (bound) {
            unbindService(connection)
            bound = false
        }
        super.onDestroy()
    }

    private fun renderUi(state: UiState) {
        overlay.update(state.detections, state.frameWidth, state.frameHeight, state.wallDanger)
        introOverlay.showStep(state.introStep)
        status.text = state.statusText
        btnAlerts.text = when {
            !state.alertsOn -> "Alerts: PAUSED"
            state.alertsAutoPaused -> "Alerts: AUTO-PAUSED"
            else -> "Alerts: ON"
        }
        btnPractice.text = if (state.practiceMode) "Exit Prac" else "Practice"
        if (state.mode == AppMode.TEXT) {
            if (helperPanel.visibility == View.VISIBLE) {
                helperPanel.visibility = View.GONE
                btnToggleHelpers.text = "Buttons"
            }
            if (textModeBar.visibility != View.VISIBLE) {
                textModeBar.visibility = View.VISIBLE
            }
            tvTextModeContent.text = state.textModeSnippet?.takeIf { it.isNotBlank() }
                ?: getString(R.string.text_mode_listening_hint)
        } else if (textModeBar.visibility != View.GONE) {
            textModeBar.visibility = View.GONE
        }

        if (state.mode == AppMode.FACE_RECOGNITION) {
            if (helperPanel.visibility == View.VISIBLE) {
                helperPanel.visibility = View.GONE
                btnToggleHelpers.text = "Buttons"
            }
            if (faceModeBar.visibility != View.VISIBLE) {
                faceModeBar.visibility = View.VISIBLE
            }
            tvFaceModeContent.text = state.faceModeSnippet?.takeIf { it.isNotBlank() }
                ?: getString(R.string.face_mode_listening_hint)
        } else if (faceModeBar.visibility != View.GONE) {
            faceModeBar.visibility = View.GONE
        }
    }

    private fun updateNameDialog(visible: Boolean, errorHint: String?) {
        if (!visible) {
            dismissNameDialog()
            return
        }
        if (isFinishing || isDestroyed) return

        val existing = nameDialog
        if (existing != null && existing.isShowing) {
            nameInputField?.let { et ->
                et.error = errorHint
                if (errorHint != null) {
                    et.announceForAccessibility(errorHint)
                }
            }
            return
        }

        val pad = (16 * resources.displayMetrics.density).toInt()
        val container = FrameLayout(this).apply {
            setPadding(pad, pad / 2, pad, 0)
        }
        val editText = EditText(this).apply {
            hint = getString(R.string.face_dialog_hint)
            contentDescription = getString(R.string.face_dialog_hint)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS
            imeOptions = EditorInfo.IME_ACTION_DONE
            isSingleLine = true
            if (errorHint != null) error = errorHint
        }
        container.addView(
            editText,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT
            )
        )

        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.face_dialog_title)
            .setView(container)
            .setCancelable(true)
            .setPositiveButton(R.string.face_dialog_save, null)
            .setNegativeButton(R.string.face_dialog_cancel) { _, _ ->
                service?.cancelFaceFlow()
            }
            .setOnCancelListener {
                service?.cancelFaceFlow()
            }
            .create()

        dialog.setOnShowListener {
            dialog.window?.setLayout(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.WRAP_CONTENT
            )
            dialog.window?.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE)

            val saveBtn = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
            val cancelBtn = dialog.getButton(AlertDialog.BUTTON_NEGATIVE)
            saveBtn.contentDescription = getString(R.string.face_dialog_save)
            cancelBtn.contentDescription = getString(R.string.face_dialog_cancel)

            saveBtn.setOnClickListener {
                service?.submitTypedName(editText.text?.toString().orEmpty())
            }
            editText.addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable?) {
                    service?.onNameTypingActivity()
                }
            })
            editText.setOnEditorActionListener { _, actionId, event ->
                val isImeAction = actionId == EditorInfo.IME_ACTION_DONE ||
                    actionId == EditorInfo.IME_ACTION_GO ||
                    actionId == EditorInfo.IME_ACTION_SEND ||
                    actionId == EditorInfo.IME_ACTION_NEXT
                val isEnterKey = event != null &&
                    (event.keyCode == KeyEvent.KEYCODE_ENTER || event.keyCode == KeyEvent.KEYCODE_NUMPAD_ENTER)
                val shouldSubmit = if (event == null) {
                    isImeAction || actionId == EditorInfo.IME_ACTION_UNSPECIFIED
                } else {
                    event.action == KeyEvent.ACTION_DOWN && (isImeAction || isEnterKey)
                }
                if (shouldSubmit) {
                    service?.submitTypedName(editText.text?.toString().orEmpty())
                    true
                } else {
                    false
                }
            }
            editText.requestFocus()
            editText.announceForAccessibility(getString(R.string.face_dialog_open_announcement))
        }

        nameInputField = editText
        nameDialog = dialog
        dialog.show()
    }

    private fun dismissNameDialog() {
        nameDialog?.let {
            if (it.isShowing) it.dismiss()
        }
        nameDialog = null
        nameInputField = null
    }

    /**
     * Hardware keys for eyes-free use:
     * - Volume Down: single press = voice command, double press = pause/resume alerts
     * - Volume Up: single press = describe scene, double press = read text
     */
    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event?.repeatCount != 0) {
            if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN || keyCode == KeyEvent.KEYCODE_VOLUME_UP) return true
            return super.onKeyDown(keyCode, event)
        }
        val now = System.currentTimeMillis()
        when (keyCode) {
            KeyEvent.KEYCODE_VOLUME_DOWN -> {
                service?.stopIntroIfPlaying()
                if (now - lastVolDownMs < DOUBLE_KEY_MS) {
                    pendingVolDown?.let { main.removeCallbacks(it) }
                    pendingVolDown = null
                    lastVolDownMs = 0L
                    service?.performAction(GestureAction.TOGGLE_ALERTS)
                } else {
                    lastVolDownMs = now
                    val r = Runnable {
                        pendingVolDown = null
                        service?.performAction(GestureAction.LISTEN)
                    }
                    pendingVolDown = r
                    main.postDelayed(r, DOUBLE_KEY_MS)
                }
                return true
            }
            KeyEvent.KEYCODE_VOLUME_UP -> {
                service?.stopIntroIfPlaying()
                if (now - lastVolUpMs < DOUBLE_KEY_MS) {
                    pendingVolUp?.let { main.removeCallbacks(it) }
                    pendingVolUp = null
                    lastVolUpMs = 0L
                    service?.performAction(GestureAction.READ_TEXT)
                } else {
                    lastVolUpMs = now
                    val r = Runnable {
                        pendingVolUp = null
                        service?.performAction(GestureAction.DESCRIBE)
                    }
                    pendingVolUp = r
                    main.postDelayed(r, DOUBLE_KEY_MS)
                }
                return true
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    companion object {
        private const val DOUBLE_KEY_MS = 320L
    }
}
