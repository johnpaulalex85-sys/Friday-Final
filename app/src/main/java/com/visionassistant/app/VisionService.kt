package com.visionassistant.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.BatteryManager
import android.os.Binder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.speech.SpeechRecognizer
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import com.visionassistant.app.detection.StairTemporalTracker
import com.visionassistant.app.detection.YoloWorldDetector
import com.visionassistant.app.face.NameInvalidReason
import com.visionassistant.app.face.NameValidationResult
import com.visionassistant.app.face.NameValidator
import com.visionassistant.stairs.ClipResult
import com.visionassistant.stairs.ClipSceneClassifier
import com.visionassistant.stairs.StairDirection
import com.visionassistant.stairs.StairFusion
import com.visionassistant.stairs.StairsDetector
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class UiState(
    val detections: List<Detection>,
    val frameWidth: Int,
    val frameHeight: Int,
    val statusText: String,
    val alertsOn: Boolean,
    val alertsAutoPaused: Boolean,
    val mode: AppMode,
    val practiceMode: Boolean,
    val introStep: IntroStep? = null,
    val wallDanger: DangerLevel = DangerLevel.NONE,
    val textModeSnippet: String? = null,
    val faceModeSnippet: String? = null
)

/**
 * Foreground service hosting the camera, ML pipeline, speech, haptics, media button,
 * mode manager, and motion sensors so Vision Assistant keeps protecting the user even with the screen off.
 */
class VisionService : Service(), LifecycleOwner {

    inner class LocalBinder : Binder() {
        fun service(): VisionService = this@VisionService
    }

    private val binder = LocalBinder()
    private lateinit var lifecycleRegistry: LifecycleRegistry
    override val lifecycle: Lifecycle get() = lifecycleRegistry

    private val main = Handler(Looper.getMainLooper())
    private lateinit var analysisExecutor: ExecutorService
    private lateinit var hazardExecutor: ExecutorService
    private lateinit var clipExecutor: ExecutorService
    private lateinit var bgExecutor: ExecutorService

    private var detector: YoloWorldDetector? = null
    private var hazardDetector: HazardDetector? = null
    private var stairsDetector: StairsDetector? = null
    private var clipClassifier: ClipSceneClassifier? = null
    private val stairTracker = StairTemporalTracker()
    private val stairFusion = StairFusion()
    private val walls = WallDetector()
    private val engine = HazardEngine()
    private val modeController = ModeController()

    private lateinit var speaker: Speaker
    private lateinit var feedback: FeedbackEngine
    private lateinit var textReader: TextReader
    private lateinit var barcodeReader: BarcodeReader
    private lateinit var labelReader: LabelReader
    private lateinit var currencyRecognizer: CurrencyRecognizer
    private lateinit var faces: FaceRecognizer
    private lateinit var voice: VoiceController
    private var mediaButtons: MediaButtonHandler? = null
    private var motion: MotionMonitor? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private lateinit var powerManager: PowerManager
    private lateinit var audioManager: AudioManager
    private var audioFocusRequest: AudioFocusRequest? = null

    private var cameraProvider: ProcessCameraProvider? = null
    private var previewUseCase: Preview? = null
    private var imageCapture: ImageCapture? = null
    private var camera: Camera? = null
    private var pendingPreviewView: PreviewView? = null
    private var cameraStarted = false

    @Volatile private var latestFrame: Bitmap? = null
    @Volatile private var latestLuma: Float = 128f
    @Volatile private var latestDets: List<Detection> = emptyList()
    @Volatile private var latestCustomHazards: List<Detection> = emptyList()
    @Volatile private var latestWall: WallResult? = null
    @Volatile private var latestWallDanger: DangerLevel = DangerLevel.NONE
    @Volatile private var lastClipResult: ClipResult? = null
    private val hazardBusy = AtomicBoolean(false)
    private val clipBusy = AtomicBoolean(false)
    private val clipClosing = AtomicBoolean(false)

    val alertsOn: Boolean get() = modeController.alertsOn
    val alertsAutoPaused: Boolean get() = modeController.alertsAutoPaused
    val currentMode: AppMode get() = modeController.currentMode

    @Volatile var practiceMode: Boolean = false
        private set
    @Volatile var introPlaying: Boolean = false
        private set
    @Volatile private var continuousListening = false
    @Volatile private var quietUntil = 0L
    @Volatile private var uiVisible = false

    private var launchIntroStarted = false
    private var introToken = 0L
    @Volatile private var currentIntroStep: IntroStep? = null

    private var autoTorch = true
    private var torchForcedOn = false
    private var torchOn = false
    private var darkTorchFrames = 0
    private var brightTorchFrames = 0
    private var coveredFrames = 0
    private var lastCoveredWarnMs = 0L
    private var lastBatteryCheckMs = 0L
    private var lastBatteryWarnMs = 0L

    private val faceBusy = AtomicBoolean(false)
    private var lastFaceRun = 0L
    private val faceSpoken = HashMap<String, Long>()
    private data class NamedFaceTrack(
        val name: String,
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val expiresAtMs: Long
    )
    @Volatile private var recentNamedFaces: List<NamedFaceTrack> = emptyList()

    // --- Staged Face Registration state (SoloFace) ---
    private enum class RegStage { IDLE, CAPTURING, AWAITING_NAME, AWAITING_CONFIRM, AWAITING_EXISTING_CHOICE }
    @Volatile private var regStage = RegStage.IDLE
    private var regLastGuidanceMs = 0L
    private var regLastGuidanceMsg = ""
    private var pendingRegBitmap: Bitmap? = null
    private var pendingRegCapturedAtMs = 0L
    private var preSuppliedName: String? = null
    private var candidateName: String? = null
    private var nameTries = 0
    private var confirmPromptRetries = 0
    private var nameFlowLastActivityMs = 0L
    private var regPrivacyNoticeSpoken = false
    @Volatile private var regSourceWasFaceMode = false
    @Volatile private var nameTypedStarted = false

    // --- Exclusive Continuous Face Recognition Mode state (SoloFace) ---
    @Volatile private var faceModeActive = false
    private var faceModeGeneration = 0L
    private var faceModeLastSpoken = ""
    private var faceModeLastMissSpeakMs = 0L
    private var faceModeUiSnippet = ""
    private var faceModeRescanRunnable: Runnable? = null
    private var faceModeRegDismissedUntilMs = 0L

    // --- Management confirmation state ---
    private enum class ManageConfirm { NONE, FORGET_ONE, FORGET_ALL_1, FORGET_ALL_2 }
    @Volatile private var manageConfirm = ManageConfirm.NONE
    private var manageTargetName: String? = null

    private enum class ActiveTool { NONE, BARCODE, COLOUR, CURRENCY }
    @Volatile private var activeTool = ActiveTool.NONE
    private var toolDeadlineMs = 0L
    private val toolFrameBusy = AtomicBoolean(false)
    private val colourSamples = ArrayList<ColourSample>(4)
    private var colourWarmupFrames = 0
    private var colourTorchTried = false
    private var currencySession: CurrencyRecognizer.VoteSession? = null
    private var selectedToolIndex = 0

    private var frameIndex = 0
    private var lastFrameMs = 0L
    private var fps = 0f

    // --- Exclusive Continuous Text Recognition Mode state ---
    @Volatile private var textModeActive = false
    private var textModeGeneration = 0L
    private var textModeLastSpoken = ""
    private var textModeNoTextMisses = 0
    private var textModeLastMissSpeakMs = 0L
    private var textModeUiSnippet = ""
    private var textModeRescanRunnable: Runnable? = null

    var onUiUpdate: ((UiState) -> Unit)? = null
    var onNameDialogState: ((visible: Boolean, errorHint: String?) -> Unit)? = null
    private var lastStatus = "Starting..."
    private var scanSummary = "CPU"

    private val audioFocusListener = AudioManager.OnAudioFocusChangeListener { change ->
        if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
            if (isFaceFlowActive()) {
                main.post { cancelFaceFlow() }
            }
        }
    }

    private val modeTickRunnable = object : Runnable {
        override fun run() {
            val now = SystemClock.elapsedRealtime()
            checkFaceFlowTimeouts(now)
            val holdForFlow = modeController.currentMode == AppMode.TEXT ||
                modeController.currentMode == AppMode.FACE_RECOGNITION ||
                isFaceFlowActive() ||
                activeTool != ActiveTool.NONE ||
                voice.listening
            val transition = modeController.tick(now, holdForActiveFlow = holdForFlow)
            if (transition != null) {
                applyModeTransition(transition)
            }
            main.postDelayed(this, MODE_TICK_INTERVAL_MS)
        }
    }

    override fun onCreate() {
        super.onCreate()
        lifecycleRegistry = LifecycleRegistry(this)
        lifecycleRegistry.currentState = Lifecycle.State.CREATED

        powerManager = getSystemService(POWER_SERVICE) as PowerManager
        audioManager = getSystemService(AUDIO_SERVICE) as AudioManager

        analysisExecutor = Executors.newSingleThreadExecutor()
        hazardExecutor = Executors.newSingleThreadExecutor { r ->
            Thread({
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                r.run()
            }, "HazardDetectorThread").apply { priority = Thread.MIN_PRIORITY + 1 }
        }
        clipExecutor = Executors.newSingleThreadExecutor { r ->
            Thread({
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                r.run()
            }, "ClipSceneThread").apply { priority = Thread.MIN_PRIORITY + 1 }
        }
        bgExecutor = Executors.newSingleThreadExecutor()
        speaker = Speaker(this)
        feedback = FeedbackEngine(this)
        textReader = TextReader()
        barcodeReader = BarcodeReader(this)
        labelReader = LabelReader(this, textReader)
        currencyRecognizer = CurrencyRecognizer(this)
        faces = FaceRecognizer(this)
        voice = VoiceController(
            this,
            onText = { handleVoiceResult(it) },
            onError = { msg, code -> handleVoiceError(msg, code) }
        )

        mediaButtons = MediaButtonHandler(
            this,
            onSinglePress = {
                stopIntroIfPlaying()
                listen()
            },
            onDoublePress = {
                stopIntroIfPlaying()
                describe()
            },
            onImmediatePress = { stopIntroIfPlaying() }
        )

        motion = MotionMonitor(
            this,
            onShake = {
                stopIntroIfPlaying()
                feedback.playTick()
                describe(prefix = "Emergency check. ")
            },
            onTiltWarning = { msg ->
                val inExclusiveMode = modeController.currentMode == AppMode.TEXT ||
                    modeController.currentMode == AppMode.FACE_RECOGNITION ||
                    modeController.currentMode == AppMode.FACE_REGISTRATION
                if (!inExclusiveMode &&
                    modeController.effectiveAlertsOn &&
                    !voice.listening &&
                    !isFaceFlowActive() &&
                    !practiceMode &&
                    !introPlaying
                ) {
                    speaker.alert(msg, false)
                }
            }
        ).also { it.start() }

        wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VisionAssistant::ScanLock").apply {
            setReferenceCounted(false)
            acquire(60 * 60 * 1000L)
        }

        detector = try { YoloWorldDetector(this).takeIf { it.available } } catch (_: Throwable) { null }
        hazardDetector = HazardDetector(this)
        stairsDetector = StairsDetector.create(this)
        clipExecutor.execute {
            if (!clipClosing.get()) {
                clipClassifier = ClipSceneClassifier.create(this)
            }
        }
        createNotificationChannel()
        main.postDelayed(modeTickRunnable, MODE_TICK_INTERVAL_MS)

        lifecycleRegistry.currentState = Lifecycle.State.STARTED
        lifecycleRegistry.currentState = Lifecycle.State.RESUMED

        announceStartup()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_TOGGLE_ALERTS -> setAlerts(!alertsOn)
            ACTION_STOP_SERVICE -> {
                modeController.resetOnErrorOrStop()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }
        }
        startAsForeground()
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder = binder

    fun isFaceFlowActive(): Boolean =
        regStage != RegStage.IDLE || manageConfirm != ManageConfirm.NONE

    fun setUiVisibility(visible: Boolean) {
        uiVisible = visible
        if (!visible && isFaceFlowActive()) {
            // Screen off (NFR4): keep voice flow alive, dismiss dialog.
            // App switched to background while screen is ON (NFR5): cancel and drop pending face.
            if (powerManager.isInteractive) {
                cancelFaceFlow()
            } else {
                onNameDialogState?.invoke(false, null)
            }
        }
    }

    private fun startAsForeground() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(
            CHANNEL_ID,
            "Vision Assistant Active",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Keeps obstacle detection and voice commands active with screen off."
            setShowBadge(false)
        }
        nm.createNotificationChannel(ch)
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val toggleIntent = PendingIntent.getService(
            this, 1, Intent(this, VisionService::class.java).setAction(ACTION_TOGGLE_ALERTS),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this, 2, Intent(this, VisionService::class.java).setAction(ACTION_STOP_SERVICE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val alertActionTitle = if (alertsOn) "Pause alerts" else "Resume alerts"
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Vision Assistant active")
            .setContentText(modeController.notificationText(scanSummary))
            .setOngoing(true)
            .setContentIntent(openIntent)
            .addAction(0, alertActionTitle, toggleIntent)
            .addAction(0, "Stop", stopIntent)
            .build()
    }

    private fun refreshNotification() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification())
    }

    private fun announceStartup() {
        if (launchIntroStarted) return
        launchIntroStarted = true

        val storeStatus = faces.loadStatus
        if (storeStatus.corruptedReset) {
            say(getString(R.string.face_store_corrupted), remember = false)
        } else if (storeStatus.modelMismatchDetected) {
            say(getString(R.string.face_store_model_changed), remember = false)
        }

        if (detector == null) {
            lastStatus = "Model missing: put yolo_world.onnx in app/src/main/assets"
            feedback.playError()
            say("The detection model is missing.")
            return
        }
        val prefs = getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
        val firstRun = !prefs.getBoolean(KEY_ONBOARDING_DONE, false)
        val shortIntroEnabled = prefs.getBoolean(KEY_SHORT_INTRO, true)
        when {
            firstRun -> {
                prefs.edit().putBoolean(KEY_ONBOARDING_DONE, true).apply()
                say("$READY_LINE $GESTURE_GUIDE")
            }
            shortIntroEnabled -> startShortIntro()
            else -> say(READY_LINE)
        }
    }

    fun startShortIntro() {
        main.post {
            val token = ++introToken
            introPlaying = true
            quietUntil = SystemClock.elapsedRealtime() + SHORT_INTRO_STEPS.size * 5000L
            playIntroStep(0, token)
        }
    }

    private fun playIntroStep(index: Int, token: Long) {
        if (!introPlaying || token != introToken) return
        if (index >= SHORT_INTRO_STEPS.size) {
            introPlaying = false
            currentIntroStep = null
            quietUntil = 0L
            emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
            return
        }
        val step = SHORT_INTRO_STEPS[index]
        currentIntroStep = step
        quietUntil = SystemClock.elapsedRealtime() + (SHORT_INTRO_STEPS.size - index) * 5000L
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        speaker.speak(step.text, interrupt = (index == 0), remember = true) {
            playIntroStep(index + 1, token)
        }
    }

    fun stopIntroIfPlaying(): Boolean {
        if (!introPlaying) return false
        introToken++
        introPlaying = false
        currentIntroStep = null
        quietUntil = 0L
        speaker.stop()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        return true
    }

    fun ensureCameraStarted() {
        if (cameraStarted) return
        cameraStarted = true
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                val preview = Preview.Builder().build().also { p ->
                    pendingPreviewView?.let { pv -> p.setSurfaceProvider(pv.surfaceProvider) }
                }
                previewUseCase = preview
                @Suppress("DEPRECATION")
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(480, 360))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(analysisExecutor) { analyze(it) }
                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()
                provider.unbindAll()
                camera = try {
                    imageCapture = capture
                    provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis, capture)
                } catch (_: IllegalArgumentException) {
                    // Fallback on devices limited to 2 concurrent camera streams.
                    imageCapture = null
                    provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                }
                scanSummary = detector?.delegateName ?: "CPU"
                lastStatus = "${modeController.statusBadge()} | Scanning ($scanSummary)..."
                emitUi(latestDets, latestWallDanger, 1, 1)
            } catch (_: Exception) {
                cameraStarted = false
                resetAllFlowsOnError()
                lastStatus = "${modeController.statusBadge()} | Camera failed to start."
                feedback.playError()
                say("Could not start the camera.")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    fun attachPreview(previewView: PreviewView) {
        pendingPreviewView = previewView
        previewUseCase?.setSurfaceProvider(previewView.surfaceProvider)
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
    }

    fun detachPreview() {
        pendingPreviewView = null
        previewUseCase?.setSurfaceProvider(null)
    }

    private fun analyze(image: ImageProxy) {
        try {
            val det = detector ?: return
            val raw = image.toBitmap()
            val rot = image.imageInfo.rotationDegrees
            val frame = if (rot == 0) raw else {
                val m = Matrix().apply { postRotate(rot.toFloat()) }
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true).also { raw.recycle() }
            }

            frameIndex++
            val luma = walls.estimateLuma(frame)
            latestLuma = luma

            // In exclusive TEXT, FACE_RECOGNITION, or FACE_REGISTRATION mode, halt YOLO-World, CLIP,
            // hazard/stair/wall detectors, lighting/battery/tilt alerts, and other background processes.
            val activeMode = modeController.currentMode
            if (activeMode == AppMode.TEXT ||
                activeMode == AppMode.FACE_RECOGNITION ||
                activeMode == AppMode.FACE_REGISTRATION
            ) {
                latestFrame = frame
                latestDets = emptyList()
                latestCustomHazards = emptyList()
                latestWall = null
                latestWallDanger = DangerLevel.NONE
                val now = SystemClock.elapsedRealtime()
                handleLightingAndSafety(luma, now, silentOnly = true)
                if (activeMode == AppMode.FACE_REGISTRATION) {
                    processFacePipelineFrame(frame, now)
                }
                if (lastFrameMs != 0L) {
                    val inst = 1000f / (now - lastFrameMs).coerceAtLeast(1)
                    fps = if (fps == 0f) inst else fps * 0.85f + inst * 0.15f
                }
                lastFrameMs = now
                scanSummary = if (activeMode == AppMode.TEXT) "SoloRead OCR" else "SoloFace"
                val modeTag = if (torchOn) "${modeController.statusBadge()} | TORCH | " else "${modeController.statusBadge()} | "
                lastStatus = when (activeMode) {
                    AppMode.TEXT -> "${modeTag}Reading only | ${"%.1f".format(fps)} FPS"
                    AppMode.FACE_REGISTRATION -> "${modeTag}Registering face only | ${"%.1f".format(fps)} FPS"
                    else -> "${modeTag}Identifying only | ${"%.1f".format(fps)} FPS"
                }
                emitUi(emptyList(), DangerLevel.NONE, frame.width, frame.height)
                return
            }

            val rawAll = det.detect(frame)
            val (rawWorldStairs, cocoDets) = rawAll.partition { HazardEngine.isStairLabel(it.label) }
            val tfliteStairs = stairsDetector?.detect(frame).orEmpty().map { s ->
                Detection(
                    label = s.label,
                    score = s.score,
                    x1 = s.box.left.coerceIn(0f, 1f),
                    y1 = s.box.top.coerceIn(0f, 1f),
                    x2 = s.box.right.coerceIn(0f, 1f),
                    y2 = s.box.bottom.coerceIn(0f, 1f)
                )
            }
            val yoloStairScore = maxOf(
                rawWorldStairs.maxOfOrNull { it.score } ?: 0f,
                tfliteStairs.maxOfOrNull { it.score } ?: 0f
            )
            val clip = clipClassifier
            if (clip != null && frameIndex % 3 == 0 && !clipClosing.get() && !clipBusy.getAndSet(true)) {
                clipExecutor.execute {
                    try {
                        if (!clipClosing.get()) {
                            lastClipResult = clip.classify(frame)
                        }
                    } finally {
                        clipBusy.set(false)
                    }
                }
            }
            val stairVerdict = stairFusion.update(yoloStairScore, lastClipResult)

            val trackedWorldStairs = stairTracker.update(rawWorldStairs)
            val worldStairs = if (stairVerdict.stairs && stairVerdict.direction != StairDirection.UNKNOWN) {
                val dirLabel = if (stairVerdict.direction == StairDirection.DOWN) "stairs_down" else "stairs_up"
                trackedWorldStairs.map { d -> if (d.label == "stairs") d.copy(label = dirLabel) else d }
            } else {
                trackedWorldStairs
            }

            val hd = hazardDetector
            if (hd != null && hd.shouldRunOnFrame(frameIndex, fps) && !hazardBusy.getAndSet(true)) {
                val fpsSnapshot = fps
                hazardExecutor.execute {
                    try {
                        latestCustomHazards = hd.detectAndTrack(frame, fpsSnapshot)
                    } finally {
                        hazardBusy.set(false)
                    }
                }
            }
            val customHazards = if (hd == null || hd.gateState == HazardDetector.GateState.DISABLED) {
                emptyList()
            } else {
                latestCustomHazards
            }
            val baseCustomHazards = mergeCustomHazards(customHazards, tfliteStairs)
            val mergedCustomHazards = mergeCustomHazards(baseCustomHazards, worldStairs)
            val filteredCoco = engine.suppressCocoFalseBenchForStairs(cocoDets, mergedCustomHazards)
            val allDets = if (mergedCustomHazards.isEmpty()) filteredCoco else filteredCoco + mergedCustomHazards
            val wall = if (frameIndex % 3 == 1 || latestWall == null) {
                walls.detect(frame, allDets)
            } else {
                latestWall
            }

            latestFrame = frame
            latestDets = allDets
            latestWall = wall

            val now = SystemClock.elapsedRealtime()
            handleLightingAndSafety(luma, now, silentOnly = false)
            processActiveToolFrame(frame, now)
            processFacePipelineFrame(frame, now)

            val namedDets = attachPersonNames(allDets, now)
            val alert = engine.evaluate(namedDets, now)
                ?: (if (stairVerdict.stairs && mergedCustomHazards.none { HazardEngine.isStairLabel(it.label) }) {
                    engine.evaluateStairVerdict(stairVerdict, now)
                } else {
                    null
                })
                ?: wall?.let { engine.evaluateWall(it, now) }

            if (introPlaying) {
                if (alert != null && alert.isCustomHazard && alert.urgent) {
                    stopIntroIfPlaying()
                    engine.notifySpoken(alert, now)
                    feedback.playCustomHazardCue(alert.label, alert.zone, urgent = true)
                    speaker.alert(alert.message, urgent = true)
                }
            } else if (!voice.listening && !practiceMode) {
                // Defer a generic non-urgent "person" alert while SoloFace is actively checking so we speak the saved name first.
                val waitForFaceName = alert != null &&
                    !alert.urgent &&
                    alert.label == "person" &&
                    alert.displayName == null &&
                    faces.available &&
                    faces.hasSavedFaces() &&
                    recentNamedFaces.none { it.expiresAtMs >= now } &&
                    (faceBusy.get() || now - lastFaceRun >= 1000L)

                if (alert != null && !waitForFaceName && modeController.shouldSpeakAlert(alert.urgent)) {
                    val canSpeakNonUrgent = activeTool == ActiveTool.NONE &&
                        regStage == RegStage.IDLE &&
                        !faceModeActive &&
                        now >= quietUntil
                    if (alert.urgent || canSpeakNonUrgent) {
                        engine.notifySpoken(alert, now)
                        alert.displayName?.let { faceSpoken[it] = now }
                        if (alert.isCustomHazard) {
                            feedback.playCustomHazardCue(alert.label, alert.zone, alert.urgent)
                        } else {
                            feedback.playObstacleCue(alert.zone, alert.urgent)
                        }
                        speaker.alert(alert.message, alert.urgent)
                    }
                }
                if (modeController.currentMode == AppMode.WALKING &&
                    activeTool == ActiveTool.NONE &&
                    !isFaceFlowActive()
                ) {
                    maybeIdentifyFaces(frame, filteredCoco, now)
                }
            }

            val flaggedDets = engine.annotateDanger(namedDets, now)
            val wallDanger = engine.wallDanger(wall, now)
            latestDets = flaggedDets
            latestWallDanger = wallDanger

            if (lastFrameMs != 0L) {
                val inst = 1000f / (now - lastFrameMs).coerceAtLeast(1)
                fps = if (fps == 0f) inst else fps * 0.85f + inst * 0.15f
            }
            lastFrameMs = now
            scanSummary = det.delegateName
            val modeBadge = modeController.statusBadge()
            val modeTag = buildString {
                if (practiceMode) append("PRACTICE | ")
                append(modeBadge).append(" | ")
                if (torchOn) append("TORCH | ")
            }
            val nearCount = flaggedDets.count { it.danger != DangerLevel.NONE }
            val objWord = if (flaggedDets.size == 1) "object" else "objects"
            val nearPart = if (nearCount > 0) ", $nearCount near" else ""
            val wallPart = if (wallDanger != DangerLevel.NONE) " + wall" else ""
            val gateNote = hd?.metricsNote.orEmpty()
            val gatePart = if (gateNote.isNotBlank()) " | $gateNote" else ""
            lastStatus = "$modeTag${flaggedDets.size} $objWord$nearPart$wallPart | ${"%.1f".format(fps)} FPS (${det.delegateName})$gatePart"
            emitUi(flaggedDets, wallDanger, frame.width, frame.height)
        } catch (_: Throwable) {
            resetAllFlowsOnError()
        } finally {
            image.close()
        }
    }

    private fun emitUi(dets: List<Detection>, wallDanger: DangerLevel, w: Int, h: Int) {
        val state = UiState(
            detections = dets,
            frameWidth = w,
            frameHeight = h,
            statusText = lastStatus,
            alertsOn = modeController.alertsOn,
            alertsAutoPaused = modeController.alertsAutoPaused,
            mode = modeController.currentMode,
            practiceMode = practiceMode,
            introStep = currentIntroStep,
            wallDanger = wallDanger,
            textModeSnippet = if (modeController.currentMode == AppMode.TEXT) textModeUiSnippet else null,
            faceModeSnippet = if (modeController.currentMode == AppMode.FACE_RECOGNITION) faceModeUiSnippet else null
        )
        main.post { onUiUpdate?.invoke(state) }
    }

    private fun handleLightingAndSafety(luma: Float, now: Long, silentOnly: Boolean = false) {
        if (!silentOnly) {
            if (luma < 12f) {
                coveredFrames++
                if (coveredFrames == 6 && now - lastCoveredWarnMs > 22_000L && now >= quietUntil && !introPlaying) {
                    lastCoveredWarnMs = now
                    if (modeController.effectiveAlertsOn && !practiceMode && !isFaceFlowActive()) {
                        feedback.playError()
                        speaker.alert("Camera lens may be covered or pitch dark.", false)
                    }
                }
            } else {
                coveredFrames = 0
            }
        } else {
            coveredFrames = 0
        }

        if (autoTorch && !torchForcedOn) {
            if (luma < 42f) {
                darkTorchFrames++
                brightTorchFrames = 0
                if (darkTorchFrames >= 5 && !torchOn) {
                    val confirm = if (introPlaying || silentOnly) null else "Low light. Turning on flashlight."
                    setTorch(true, spokenConfirm = confirm)
                }
            } else if (luma > 110f) {
                brightTorchFrames++
                darkTorchFrames = 0
                if (brightTorchFrames >= 15 && torchOn) {
                    setTorch(false, spokenConfirm = null)
                }
            } else {
                darkTorchFrames = 0
                brightTorchFrames = 0
            }
        }

        if (!silentOnly && now - lastBatteryCheckMs > 60_000L) {
            lastBatteryCheckMs = now
            val bm = getSystemService(BATTERY_SERVICE) as BatteryManager
            val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
            val charging = bm.isCharging
            if (pct in 1..15 && !charging && !introPlaying && now - lastBatteryWarnMs > 10 * 60_000L) {
                lastBatteryWarnMs = now
                speaker.alert("Battery low, $pct percent remaining.", false)
            }
        }
    }

    private fun setTorch(on: Boolean, spokenConfirm: String?) {
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) return
        torchOn = on
        main.post { cam.cameraControl.enableTorch(on) }
        if (!spokenConfirm.isNullOrBlank()) {
            speaker.alert(spokenConfirm, false)
        }
    }

    // ---------------------------------------------------------------- Mode Management

    private fun enterTaskMode(target: AppMode): ModeTransition {
        val now = SystemClock.elapsedRealtime()
        val transition = modeController.enterMode(target, now)
        if (transition.cancelledPreviousTask) {
            clearActiveTaskState(silent = true)
        }
        refreshNotification()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        return transition
    }

    private fun switchToWalkingMode() {
        val wasExclusiveMode = modeController.currentMode == AppMode.TEXT ||
            modeController.currentMode == AppMode.FACE_RECOGNITION
        clearActiveTaskState(silent = true)
        if (wasExclusiveMode) speaker.stop()
        val transition = modeController.returnToWalking(SystemClock.elapsedRealtime())
        applyModeTransition(transition)
    }

    private fun applyModeTransition(transition: ModeTransition) {
        if (transition.mode == AppMode.WALKING && transition.cancelledPreviousTask) {
            clearActiveTaskState(silent = true)
        }
        refreshNotification()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        transition.spokenAnnouncement?.let { msg ->
            say(msg, remember = false) { maybeContinueListening() }
        }
    }

    private fun clearActiveTaskState(silent: Boolean) {
        activeTool = ActiveTool.NONE
        stopTextModeInternal()
        stopFaceModeInternal()
        if (!silent && regStage != RegStage.IDLE) {
            cancelFaceFlow()
        } else {
            resetRegState()
            manageConfirm = ManageConfirm.NONE
            manageTargetName = null
            main.post { onNameDialogState?.invoke(false, null) }
        }
    }

    private fun resetAllFlowsOnError() {
        clearActiveTaskState(silent = true)
        modeController.resetOnErrorOrStop()
        main.post {
            refreshNotification()
            emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        }
    }

    // ---------------------------------------------------------------- Actions

    fun performAction(action: GestureAction) {
        stopIntroIfPlaying()
        if (practiceMode && action != GestureAction.TOGGLE_PRACTICE && action != GestureAction.HELP) {
            feedback.playTick()
            say(action.practiceHint)
            return
        }
        if (modeController.currentMode == AppMode.TEXT &&
            action !in setOf(
                GestureAction.READ_TEXT,
                GestureAction.TEXT_MODE,
                GestureAction.LISTEN,
                GestureAction.REPEAT_LAST,
                GestureAction.HELP,
                GestureAction.WALKING_MODE
            )
        ) {
            leaveTextModeForNextInstruction()
        }
        if (modeController.currentMode == AppMode.FACE_RECOGNITION &&
            action !in setOf(
                GestureAction.WHO_IS_THIS,
                GestureAction.FACE_MODE,
                GestureAction.LISTEN,
                GestureAction.REPEAT_LAST,
                GestureAction.HELP,
                GestureAction.WALKING_MODE
            )
        ) {
            leaveFaceModeForNextInstruction()
        }
        when (action) {
            GestureAction.DESCRIBE -> {
                feedback.playTick()
                describe()
            }
            GestureAction.READ_TEXT -> {
                feedback.playTick()
                readText()
            }
            GestureAction.LISTEN -> {
                feedback.playTick()
                listen()
            }
            GestureAction.WHO_IS_THIS -> {
                feedback.playTick()
                identifyFaces()
            }
            GestureAction.TOGGLE_ALERTS -> {
                feedback.playTick()
                setAlerts(!alertsOn)
            }
            GestureAction.REPEAT_LAST -> {
                feedback.playTick()
                repeatLast()
            }
            GestureAction.HELP -> {
                feedback.playTick()
                startShortIntro()
            }
            GestureAction.TOGGLE_PRACTICE -> {
                feedback.playTick()
                togglePractice()
            }
            GestureAction.SCAN_BARCODE -> {
                feedback.playTick()
                startBarcodeScan()
            }
            GestureAction.IDENTIFY_COLOUR -> {
                feedback.playTick()
                startColourNaming()
            }
            GestureAction.READ_LABEL -> {
                feedback.playTick()
                startLabelRead()
            }
            GestureAction.IDENTIFY_CURRENCY -> {
                feedback.playTick()
                startCurrencyCheck()
            }
            GestureAction.CYCLE_TOOL_NEXT -> {
                feedback.playTick()
                cycleTool(1)
            }
            GestureAction.CYCLE_TOOL_PREV -> {
                feedback.playTick()
                cycleTool(-1)
            }
            GestureAction.RUN_SELECTED_TOOL -> {
                feedback.playTick()
                runSelectedTool()
            }
            GestureAction.FACE_MODE -> {
                feedback.playTick()
                identifyFaces()
            }
            GestureAction.TEXT_MODE -> {
                feedback.playTick()
                enterTextModeOnly()
            }
            GestureAction.WALKING_MODE -> {
                feedback.playTick()
                switchToWalkingMode()
            }
        }
    }

    fun togglePractice() {
        practiceMode = !practiceMode
        if (practiceMode) {
            say("Gesture practice mode on. Try any gesture to hear what it does. Three-finger tap or say exit practice to leave.")
        } else {
            say("Gesture practice mode off.")
        }
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
    }

    fun repeatLast() {
        speaker.repeatLast()
    }

    private fun say(text: String, remember: Boolean = true, onDone: (() -> Unit)? = null) {
        quietUntil = SystemClock.elapsedRealtime() + (text.length * 65L / speaker.speechRate).toLong() + 1000L
        speaker.speak(text, interrupt = true, remember = remember, onDone = onDone)
    }

    private fun sayQueued(text: String, remember: Boolean = true, onDone: (() -> Unit)? = null) {
        quietUntil = SystemClock.elapsedRealtime() + (text.length * 65L / speaker.speechRate).toLong() + 1000L
        speaker.speak(text, interrupt = false, remember = remember, onDone = onDone)
    }

    private fun leaveTextModeForNextInstruction() {
        if (modeController.currentMode != AppMode.TEXT) return
        stopTextModeInternal()
        speaker.stop()
        modeController.returnToWalking(SystemClock.elapsedRealtime())
        refreshNotification()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
    }

    private fun stopTextModeInternal() {
        textModeActive = false
        textModeGeneration++
        textModeRescanRunnable?.let { main.removeCallbacks(it) }
        textModeRescanRunnable = null
        textModeLastSpoken = ""
        textModeNoTextMisses = 0
        textModeUiSnippet = ""
    }

    fun enterTextModeOnly() {
        readText()
    }

    private fun captureOcrFrame(
        onReady: (bitmap: Bitmap, luma: Float, rotation: Int, ownsBitmap: Boolean) -> Unit,
        onUnavailable: () -> Unit
    ) {
        val cap = imageCapture
        val fallback = latestFrame
        val luma = latestLuma
        if (cap == null) {
            if (fallback != null) onReady(fallback, luma, 0, false) else onUnavailable()
            return
        }
        cap.takePicture(bgExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onError(exception: ImageCaptureException) {
                main.post {
                    val fb = latestFrame
                    if (fb != null) onReady(fb, latestLuma, 0, false) else onUnavailable()
                }
            }

            override fun onCaptureSuccess(image: ImageProxy) {
                val angle = image.imageInfo.rotationDegrees
                val bmp = try {
                    image.toBitmap()
                } catch (_: Exception) {
                    null
                } finally {
                    image.close()
                }
                main.post {
                    if (bmp != null) {
                        onReady(bmp, latestLuma, angle, true)
                    } else {
                        val fb = latestFrame
                        if (fb != null) onReady(fb, latestLuma, 0, false) else onUnavailable()
                    }
                }
            }
        })
    }

    fun readText() {
        val alreadyInTextMode = modeController.currentMode == AppMode.TEXT
        val transition = enterTaskMode(AppMode.TEXT)
        textModeActive = true
        textModeLastSpoken = ""
        textModeNoTextMisses = 0
        textModeLastMissSpeakMs = 0L
        textModeUiSnippet = getString(R.string.text_mode_listening_hint)
        val gen = ++textModeGeneration
        textModeRescanRunnable?.let { main.removeCallbacks(it) }
        textModeRescanRunnable = null
        emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)

        if (latestFrame == null && imageCapture == null) {
            say(getString(R.string.tool_camera_not_ready), remember = false) {
                scheduleNextTextScan(gen, TEXT_RESCAN_NO_TEXT_MS)
            }
            return
        }

        if (!alreadyInTextMode) {
            val announce = transition.spokenAnnouncement?.let { "$it Reading text." }
                ?: getString(R.string.text_mode_starting)
            say(announce, remember = false) {
                runTextModeScan(gen, forceRead = true)
            }
        } else {
            runTextModeScan(gen, forceRead = true)
        }
    }

    private fun runTextModeScan(gen: Long, forceRead: Boolean = false) {
        if (!textModeActive || gen != textModeGeneration || modeController.currentMode != AppMode.TEXT) return
        if (voice.listening) {
            scheduleNextTextScan(gen, TEXT_RESCAN_NO_TEXT_MS)
            return
        }
        captureOcrFrame(
            onReady = { frame, luma, rotation, ownsBitmap ->
                if (!textModeActive || gen != textModeGeneration || modeController.currentMode != AppMode.TEXT) {
                    if (ownsBitmap && !frame.isRecycled) frame.recycle()
                    return@captureOcrFrame
                }
                textReader.read(frame, luma, rotation) { res ->
                    if (ownsBitmap && !frame.isRecycled) frame.recycle()
                    if (!textModeActive || gen != textModeGeneration || modeController.currentMode != AppMode.TEXT) {
                        return@read
                    }
                    if (res.success && res.text.isNotBlank()) {
                        val shouldSpeak = forceRead ||
                            textModeLastSpoken.isBlank() ||
                            isSignificantlyDifferentText(res.text, textModeLastSpoken)
                        if (shouldSpeak) {
                            textModeLastSpoken = res.text
                            textModeNoTextMisses = 0
                            textModeUiSnippet = res.text
                            emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
                            feedback.playSuccess()
                            val fullMsg = if (res.guidance != null) "${res.text}. ${res.guidance}" else res.text
                            say(fullMsg, remember = true) {
                                scheduleNextTextScan(gen, TEXT_RESCAN_AFTER_SPEAK_MS)
                            }
                        } else {
                            scheduleNextTextScan(gen, TEXT_RESCAN_SAME_TEXT_MS)
                        }
                    } else {
                        textModeNoTextMisses++
                        val guidance = res.guidance ?: "No readable text. Check lighting and hold steady."
                        textModeUiSnippet = guidance
                        emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
                        if (luma < 45f && !torchOn && camera?.cameraInfo?.hasFlashUnit() == true) {
                            setTorch(true, spokenConfirm = null)
                        }
                        val now = SystemClock.elapsedRealtime()
                        val shouldSpeakMiss = forceRead ||
                            textModeNoTextMisses == 1 ||
                            now - textModeLastMissSpeakMs >= TEXT_MISS_SPEAK_INTERVAL_MS
                        if (shouldSpeakMiss) {
                            textModeLastMissSpeakMs = now
                            feedback.playError()
                            say("$guidance Say stop to exit.", remember = false) {
                                scheduleNextTextScan(gen, TEXT_RESCAN_NO_TEXT_MS)
                            }
                        } else {
                            scheduleNextTextScan(gen, TEXT_RESCAN_NO_TEXT_MS)
                        }
                    }
                }
            },
            onUnavailable = {
                scheduleNextTextScan(gen, TEXT_RESCAN_NO_TEXT_MS)
            }
        )
    }

    private fun scheduleNextTextScan(gen: Long, delayMs: Long) {
        if (!textModeActive || gen != textModeGeneration || modeController.currentMode != AppMode.TEXT) return
        textModeRescanRunnable?.let { main.removeCallbacks(it) }
        val r = Runnable { runTextModeScan(gen, forceRead = false) }
        textModeRescanRunnable = r
        main.postDelayed(r, delayMs)
    }

    private fun isSignificantlyDifferentText(a: String, b: String): Boolean {
        val na = a.lowercase().replace(Regex("[^a-z0-9 ]"), "").trim()
        val nb = b.lowercase().replace(Regex("[^a-z0-9 ]"), "").trim()
        if (na == nb) return false
        if (na.isEmpty() || nb.isEmpty()) return true
        val wordsA = na.split(Regex("\\s+")).toSet()
        val wordsB = nb.split(Regex("\\s+")).toSet()
        val inter = wordsA.intersect(wordsB).size
        val union = wordsA.union(wordsB).size.coerceAtLeast(1)
        val jaccard = inter.toFloat() / union.toFloat()
        return jaccard < 0.72f
    }

    fun describe(prefix: String = "") {
        if (latestFrame == null) {
            feedback.playError()
            say("The camera is not ready yet.") { maybeContinueListening() }
            return
        }
        val text = prefix + SceneDescriber.describe(latestDets, latestWall)
        feedback.playSuccess()
        say(text) { maybeContinueListening() }
    }

    private fun mergeCustomHazards(existingCustom: List<Detection>, worldStairs: List<Detection>): List<Detection> {
        if (worldStairs.isEmpty()) return existingCustom
        if (existingCustom.isEmpty()) return worldStairs
        val existingStairs = existingCustom.filter { HazardEngine.isStairLabel(it.label) }
        if (existingStairs.isEmpty()) return existingCustom + worldStairs
        val extra = worldStairs.filter { ws ->
            existingStairs.none { es -> Detector.iou(es, ws) > 0.25f }
        }
        return if (extra.isEmpty()) existingCustom else existingCustom + extra
    }

    fun checkCustomHazard(filterLabels: Set<String>) {
        val hd = hazardDetector
        val sd = stairsDetector
        val det = detector
        val clip = clipClassifier
        val wantsStairs = filterLabels.any { HazardEngine.isStairLabel(it) }
        val hdAvailable = hd != null && hd.available
        val sdAvailable = wantsStairs && sd != null
        val worldAvailable = wantsStairs && det != null && det.available
        val clipAvailable = wantsStairs && clip != null
        if (!hdAvailable && !sdAvailable && !worldAvailable && !clipAvailable) {
            feedback.playError()
            say("Hazard detection is unavailable because the hazards model is missing.") { maybeContinueListening() }
            return
        }
        val frame = latestFrame ?: return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        hazardExecutor.execute {
            val hdMatches = if (hdAvailable) hd!!.detectSingleFrame(frame, filterLabels) else emptyList()
            val sdMatches = if (sdAvailable) {
                sd!!.detect(frame).map { s ->
                    Detection(
                        label = s.label,
                        score = s.score,
                        x1 = s.box.left.coerceIn(0f, 1f),
                        y1 = s.box.top.coerceIn(0f, 1f),
                        x2 = s.box.right.coerceIn(0f, 1f),
                        y2 = s.box.bottom.coerceIn(0f, 1f)
                    )
                }.filter { it.label in filterLabels }
            } else {
                emptyList()
            }
            val worldMatches = if (worldAvailable) {
                det!!.detect(frame).filter { HazardEngine.isStairLabel(it.label) }
            } else {
                emptyList()
            }
            val clipRes = if (clipAvailable) clip!!.classify(frame) else null
            val clipDirLabel = when {
                clipRes == null -> null
                clipRes.down > clipRes.up * 1.5f -> "stairs_down"
                clipRes.up > clipRes.down * 1.5f -> "stairs_up"
                else -> null
            }
            val rawMatches = mergeCustomHazards(mergeCustomHazards(hdMatches, sdMatches), worldMatches)
            val matches = if (clipDirLabel != null) {
                rawMatches.map { d -> if (d.label == "stairs") d.copy(label = clipDirLabel) else d }
            } else {
                rawMatches
            }
            if (matches.isEmpty()) {
                val clipSaysStairs = clipRes != null && clipRes.stairs >= 0.55f
                if (clipSaysStairs) {
                    val label = clipDirLabel ?: "stairs"
                    val msg = when (label) {
                        "stairs_down" -> "I think there are stairs going down ahead."
                        "stairs_up" -> "I think there are stairs going up ahead."
                        else -> "I think there are stairs ahead."
                    }
                    feedback.playCustomHazardCue(label, "ahead", urgent = label == "stairs_down")
                    say(msg) { maybeContinueListening() }
                } else {
                    feedback.playSuccess()
                    say("I don't see any.") { maybeContinueListening() }
                }
            } else {
                val top = matches.maxByOrNull { it.y2 }!!
                val cx = (top.x1 + top.x2) / 2f
                val zone = if (cx < 0.32f) "left" else if (cx > 0.68f) "right" else "ahead"
                feedback.playCustomHazardCue(top.label, zone, urgent = false)
                say(SceneDescriber.describeCustomQuery(matches)) { maybeContinueListening() }
            }
        }
    }

    // ---------------------------------------------------------------- Everyday Tools

    private fun processActiveToolFrame(frame: Bitmap, now: Long) {
        when (activeTool) {
            ActiveTool.NONE -> Unit
            ActiveTool.BARCODE -> {
                if (now >= toolDeadlineMs) {
                    activeTool = ActiveTool.NONE
                    modeController.markTaskFinished(now)
                    feedback.playError()
                    say(getString(R.string.barcode_not_found)) { maybeContinueListening() }
                } else if (!toolFrameBusy.getAndSet(true)) {
                    barcodeReader.scanFrame(frame) { result ->
                        toolFrameBusy.set(false)
                        if (activeTool == ActiveTool.BARCODE && result != null) {
                            activeTool = ActiveTool.NONE
                            modeController.markTaskFinished(SystemClock.elapsedRealtime())
                            feedback.playSuccess()
                            say(result) { maybeContinueListening() }
                        }
                    }
                }
            }
            ActiveTool.COLOUR -> {
                if (colourWarmupFrames > 0) {
                    colourWarmupFrames--
                    return
                }
                val sample = ColourNamer.sampleCenter(frame)
                if (colourSamples.isEmpty() && sample.luma < ColourNamer.MIN_LUMA && !colourTorchTried) {
                    colourTorchTried = true
                    if (camera?.cameraInfo?.hasFlashUnit() == true && !torchOn) {
                        setTorch(true, spokenConfirm = null)
                        colourWarmupFrames = 3
                        say(getString(R.string.colour_torch_on), remember = false)
                        return
                    }
                }
                colourSamples.add(sample)
                if (colourSamples.size >= COLOUR_SAMPLE_FRAMES) {
                    activeTool = ActiveTool.NONE
                    modeController.markTaskFinished(now)
                    val result = ColourNamer.nameColour(this, colourSamples.toList())
                    if (result == getString(R.string.colour_too_dark)) feedback.playError() else feedback.playSuccess()
                    say(result) { maybeContinueListening() }
                }
            }
            ActiveTool.CURRENCY -> {
                if (!toolFrameBusy.getAndSet(true)) {
                    bgExecutor.execute {
                        try {
                            val result = currencySession?.addFrame(frame)
                            if (result != null && activeTool == ActiveTool.CURRENCY) {
                                activeTool = ActiveTool.NONE
                                if (result == getString(R.string.currency_unclear) ||
                                    result == getString(R.string.currency_not_installed)
                                ) {
                                    feedback.playError()
                                } else {
                                    feedback.playSuccess()
                                }
                                say(result) { maybeContinueListening() }
                            }
                        } finally {
                            toolFrameBusy.set(false)
                        }
                    }
                }
            }
        }
    }

    fun startBarcodeScan() {
        val transition = enterTaskMode(AppMode.BARCODE)
        if (latestFrame == null) {
            modeController.markTaskFinished(SystemClock.elapsedRealtime())
            return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        }
        activeTool = ActiveTool.BARCODE
        toolDeadlineMs = SystemClock.elapsedRealtime() + BARCODE_TIMEOUT_MS
        toolFrameBusy.set(false)
        val prefix = transition.spokenAnnouncement?.let { "$it " } ?: ""
        say("$prefix${getString(R.string.barcode_scanning)}", remember = false)
    }

    fun startColourNaming() {
        val transition = enterTaskMode(AppMode.COLOUR)
        if (latestFrame == null) {
            modeController.markTaskFinished(SystemClock.elapsedRealtime())
            return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        }
        colourSamples.clear()
        colourWarmupFrames = 0
        colourTorchTried = false
        activeTool = ActiveTool.COLOUR
        val prefix = transition.spokenAnnouncement?.let { "$it " } ?: ""
        say("$prefix${getString(R.string.colour_checking)}", remember = false)
    }

    fun startLabelRead() {
        val transition = enterTaskMode(AppMode.LABEL)
        activeTool = ActiveTool.NONE
        if (latestFrame == null && imageCapture == null) {
            modeController.markTaskFinished(SystemClock.elapsedRealtime())
            return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        }
        val prefix = transition.spokenAnnouncement?.let { "$it " } ?: ""
        say("$prefix${getString(R.string.label_reading)}", remember = false)
        captureOcrFrame(
            onReady = { frame, luma, rotation, ownsBitmap ->
                labelReader.read(frame, luma, rotation) { ok, spoken ->
                    if (ownsBitmap && !frame.isRecycled) frame.recycle()
                    modeController.markTaskFinished(SystemClock.elapsedRealtime())
                    if (ok) feedback.playSuccess() else feedback.playError()
                    say(spoken) { maybeContinueListening() }
                }
            },
            onUnavailable = {
                modeController.markTaskFinished(SystemClock.elapsedRealtime())
                feedback.playError()
                say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
            }
        )
    }

    fun startCurrencyCheck() {
        if (!currencyRecognizer.available) {
            activeTool = ActiveTool.NONE
            feedback.playError()
            say(getString(R.string.currency_not_installed)) { maybeContinueListening() }
            return
        }
        if (latestFrame == null) return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        currencySession = CurrencyRecognizer.VoteSession(currencyRecognizer, this)
        toolFrameBusy.set(false)
        activeTool = ActiveTool.CURRENCY
        say(getString(R.string.currency_checking), remember = false)
    }

    private fun cycleTool(delta: Int) {
        val count = TOOL_NAMES.size
        selectedToolIndex = (selectedToolIndex + delta + count) % count
        val toolName = getString(TOOL_NAMES[selectedToolIndex])
        say(getString(R.string.tool_selected, toolName), remember = false)
    }

    private fun runSelectedTool() {
        when (selectedToolIndex) {
            0 -> startBarcodeScan()
            1 -> startColourNaming()
            2 -> startLabelRead()
            3 -> startCurrencyCheck()
        }
    }

    // ---------------------------------------------------------------- Face Registration & Recognition

    private fun faceModelMissing(): Boolean {
        if (faces.available) return false
        feedback.playError()
        say(getString(R.string.face_model_missing)) { maybeContinueListening() }
        return true
    }

    private fun requestAudioFocusForFlow() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setOnAudioFocusChangeListener(audioFocusListener)
                .build()
            audioFocusRequest = req
            audioManager.requestAudioFocus(req)
        }
    }

    private fun abandonAudioFocusForFlow() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            audioFocusRequest?.let { audioManager.abandonAudioFocusRequest(it) }
            audioFocusRequest = null
        }
    }

    private fun leaveFaceModeForNextInstruction() {
        if (modeController.currentMode != AppMode.FACE_RECOGNITION) return
        stopFaceModeInternal()
        resetRegState()
        manageConfirm = ManageConfirm.NONE
        manageTargetName = null
        abandonAudioFocusForFlow()
        main.post { onNameDialogState?.invoke(false, null) }
        speaker.stop()
        modeController.returnToWalking(SystemClock.elapsedRealtime())
        refreshNotification()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
    }

    private fun stopFaceModeInternal() {
        faceModeActive = false
        faceModeGeneration++
        faceModeRescanRunnable?.let { main.removeCallbacks(it) }
        faceModeRescanRunnable = null
        faceModeLastSpoken = ""
        faceModeUiSnippet = ""
        faceModeRegDismissedUntilMs = 0L
    }

    private fun captureUprightFaceFrame(
        onReady: (upright: Bitmap, ownsBitmap: Boolean) -> Unit,
        onUnavailable: () -> Unit
    ) {
        val cap = imageCapture
        val fallback = latestFrame
        if (cap == null) {
            if (fallback != null) onReady(fallback, false) else onUnavailable()
            return
        }
        cap.takePicture(bgExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onError(exception: ImageCaptureException) {
                main.post {
                    val fb = latestFrame
                    if (fb != null) onReady(fb, false) else onUnavailable()
                }
            }

            override fun onCaptureSuccess(image: ImageProxy) {
                val angle = image.imageInfo.rotationDegrees
                val upright = try {
                    val raw = image.toBitmap()
                    if (angle == 0) raw
                    else Bitmap.createBitmap(
                        raw, 0, 0, raw.width, raw.height,
                        Matrix().apply { postRotate(angle.toFloat()) }, true
                    ).also { raw.recycle() }
                } catch (_: Exception) {
                    null
                } finally {
                    image.close()
                }
                main.post {
                    if (upright != null) {
                        onReady(upright, true)
                    } else {
                        val fb = latestFrame
                        if (fb != null) onReady(fb, false) else onUnavailable()
                    }
                }
            }
        })
    }

    private fun processFacePipelineFrame(frame: Bitmap, now: Long) {
        if (regStage == RegStage.CAPTURING) {
            if (faceBusy.getAndSet(true)) return
            faces.checkEnrollableFace(frame) { guidance ->
                try {
                    if (regStage != RegStage.CAPTURING) return@checkEnrollableFace
                    if (guidance != null) {
                        maybeSpeakRegGuidance(guidance, SystemClock.elapsedRealtime())
                    } else {
                        val copy = frame.copy(Bitmap.Config.ARGB_8888, false)
                        val doneMs = SystemClock.elapsedRealtime()
                        pendingRegBitmap?.let { if (!it.isRecycled) it.recycle() }
                        pendingRegBitmap = copy
                        pendingRegCapturedAtMs = doneMs
                        nameFlowLastActivityMs = doneMs
                        modeController.recordInteraction(doneMs)
                        feedback.playTick()
                        main.post { onCaptureFinishedPromptName() }
                    }
                } finally {
                    faceBusy.set(false)
                }
            }
        }
    }

    fun identifyFaces() {
        val alreadyInFaceMode = modeController.currentMode == AppMode.FACE_RECOGNITION
        val transition = enterTaskMode(AppMode.FACE_RECOGNITION)
        if (faceModelMissing()) {
            modeController.returnToWalking(SystemClock.elapsedRealtime())
            refreshNotification()
            return
        }
        resetRegState()
        manageConfirm = ManageConfirm.NONE
        manageTargetName = null
        abandonAudioFocusForFlow()
        main.post { onNameDialogState?.invoke(false, null) }

        faceModeActive = true
        faceModeLastSpoken = ""
        faceModeLastMissSpeakMs = 0L
        faceModeRegDismissedUntilMs = 0L
        faceModeUiSnippet = getString(R.string.face_mode_listening_hint)
        val gen = ++faceModeGeneration
        faceModeRescanRunnable?.let { main.removeCallbacks(it) }
        faceModeRescanRunnable = null
        emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)

        if (latestFrame == null && imageCapture == null) {
            say(getString(R.string.tool_camera_not_ready), remember = false) {
                scheduleNextFaceScan(gen, FACE_RESCAN_NO_MATCH_MS)
            }
            return
        }

        if (!alreadyInFaceMode) {
            val announce = transition.spokenAnnouncement?.let { "$it ${getString(R.string.face_recog_scanning)}" }
                ?: getString(R.string.face_recog_scanning)
            say(announce, remember = false) {
                runFaceModeScan(gen, forceAnnounce = true)
            }
        } else {
            runFaceModeScan(gen, forceAnnounce = true)
        }
    }

    private fun runFaceModeScan(gen: Long, forceAnnounce: Boolean = false) {
        if (!faceModeActive ||
            gen != faceModeGeneration ||
            modeController.currentMode != AppMode.FACE_RECOGNITION ||
            regStage != RegStage.IDLE
        ) {
            return
        }
        if (voice.listening) {
            scheduleNextFaceScan(gen, FACE_RESCAN_NO_MATCH_MS)
            return
        }
        captureUprightFaceFrame(
            onReady = { upright, ownsBitmap ->
                if (!faceModeActive ||
                    gen != faceModeGeneration ||
                    modeController.currentMode != AppMode.FACE_RECOGNITION ||
                    regStage != RegStage.IDLE
                ) {
                    if (ownsBitmap && !upright.isRecycled) upright.recycle()
                    return@captureUprightFaceFrame
                }
                faces.scanFaceDetailed(upright) { outcome ->
                    if (!faceModeActive ||
                        gen != faceModeGeneration ||
                        modeController.currentMode != AppMode.FACE_RECOGNITION ||
                        regStage != RegStage.IDLE
                    ) {
                        if (ownsBitmap && !upright.isRecycled) upright.recycle()
                        return@scanFaceDetailed
                    }
                    val now = SystemClock.elapsedRealtime()
                    if (outcome.unmatchedFaceDetected && now >= faceModeRegDismissedUntilMs) {
                        startRegistrationFromUnmatchedFace(upright, ownsBitmap)
                        return@scanFaceDetailed
                    }
                    if (ownsBitmap && !upright.isRecycled) upright.recycle()

                    val displayMsg = if (outcome.unmatchedFaceDetected) {
                        getString(R.string.face_mode_reg_cancelled_cooldown)
                    } else {
                        outcome.message
                    }
                    faceModeUiSnippet = displayMsg
                    emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)

                    val isMatch = outcome.matchedName != null
                    val changed = displayMsg != faceModeLastSpoken
                    val shouldSpeak = forceAnnounce ||
                        (isMatch && changed) ||
                        (!isMatch && (changed || now - faceModeLastMissSpeakMs >= TEXT_MISS_SPEAK_INTERVAL_MS))

                    if (shouldSpeak) {
                        faceModeLastSpoken = displayMsg
                        if (!isMatch) faceModeLastMissSpeakMs = now
                        if (isMatch) feedback.playSuccess() else feedback.playTick()
                        say(displayMsg, remember = true) {
                            scheduleNextFaceScan(gen, FACE_RESCAN_AFTER_SPEAK_MS)
                        }
                    } else {
                        scheduleNextFaceScan(gen, FACE_RESCAN_SAME_MS)
                    }
                }
            },
            onUnavailable = {
                scheduleNextFaceScan(gen, FACE_RESCAN_NO_MATCH_MS)
            }
        )
    }

    private fun startRegistrationFromUnmatchedFace(upright: Bitmap, ownsBitmap: Boolean) {
        val stored = if (ownsBitmap) upright else upright.copy(Bitmap.Config.ARGB_8888, false)
        faceModeActive = false
        faceModeGeneration++
        faceModeRescanRunnable?.let { main.removeCallbacks(it) }
        faceModeRescanRunnable = null
        resetRegState()
        requestAudioFocusForFlow()
        val now = SystemClock.elapsedRealtime()
        regSourceWasFaceMode = true
        pendingRegBitmap = stored
        pendingRegCapturedAtMs = now
        nameFlowLastActivityMs = now
        preSuppliedName = null
        regStage = RegStage.AWAITING_NAME
        faceModeUiSnippet = getString(R.string.face_mode_registering_unmatched)
        modeController.recordInteraction(now)
        emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        feedback.playTick()
        promptForNameInput(fromUnmatchedFaceMode = true)
    }

    private fun scheduleNextFaceScan(gen: Long, delayMs: Long) {
        if (!faceModeActive || gen != faceModeGeneration || modeController.currentMode != AppMode.FACE_RECOGNITION) return
        faceModeRescanRunnable?.let { main.removeCallbacks(it) }
        val r = Runnable { runFaceModeScan(gen, forceAnnounce = false) }
        faceModeRescanRunnable = r
        main.postDelayed(r, delayMs)
    }

    fun startRemember(preSuppliedNameArg: String? = null) {
        val transition = enterTaskMode(AppMode.FACE_REGISTRATION)
        if (faceModelMissing()) {
            modeController.markTaskFinished(SystemClock.elapsedRealtime())
            return
        }
        if (preSuppliedNameArg != null) {
            when (val res = NameValidator.validate(preSuppliedNameArg)) {
                is NameValidationResult.Valid -> preSuppliedName = res.formattedName
                is NameValidationResult.Invalid -> {
                    preSuppliedName = null
                    speakInvalidNameReason(res.reason)
                }
            }
        } else {
            preSuppliedName = null
        }

        requestAudioFocusForFlow()
        resetRegState()
        val now = SystemClock.elapsedRealtime()
        regStage = RegStage.CAPTURING
        regLastGuidanceMs = now
        regLastGuidanceMsg = ""

        val startMsg = buildString {
            append(transition.spokenAnnouncement ?: getString(R.string.face_reg_start))
            if (!regPrivacyNoticeSpoken) {
                regPrivacyNoticeSpoken = true
                append(" ").append(getString(R.string.face_reg_privacy_notice))
            }
            append(" ").append(getString(R.string.face_reg_ask_pose_intro))
        }
        say(startMsg, remember = false)
    }

    private fun resetRegState() {
        regStage = RegStage.IDLE
        regSourceWasFaceMode = false
        nameTypedStarted = false
        pendingRegBitmap?.let { if (!it.isRecycled) it.recycle() }
        pendingRegBitmap = null
        pendingRegCapturedAtMs = 0L
        candidateName = null
        nameTries = 0
        confirmPromptRetries = 0
        regLastGuidanceMsg = ""
    }

    private fun maybeSpeakRegGuidance(text: String, now: Long) {
        val minGap = if (text == regLastGuidanceMsg) 3200L else 1000L
        if (now - regLastGuidanceMs >= minGap) {
            regLastGuidanceMs = now
            regLastGuidanceMsg = text
            say(text, remember = false)
        }
    }

    private fun onCaptureFinishedPromptName() {
        val bmp = pendingRegBitmap ?: return
        val pre = preSuppliedName
        preSuppliedName = null
        if (pre != null) {
            handleValidatedName(pre, fromTypedDialog = false)
            return
        }
        regStage = RegStage.AWAITING_NAME
        say(getString(R.string.face_reg_done_capturing), remember = false) {
            if (regStage == RegStage.AWAITING_NAME && pendingRegBitmap === bmp) {
                promptForNameInput()
            }
        }
    }

    private fun promptForNameInput(fromUnmatchedFaceMode: Boolean = false) {
        val now = SystemClock.elapsedRealtime()
        nameFlowLastActivityMs = now
        nameTypedStarted = false
        val canShowDialog = uiVisible && powerManager.isInteractive
        if (canShowDialog) {
            onNameDialogState?.invoke(true, null)
            val msgRes = if (fromUnmatchedFaceMode) R.string.face_mode_reg_ask_both else R.string.face_reg_ask_name_both
            say(getString(msgRes), remember = false) {
                if (regStage == RegStage.AWAITING_NAME && !nameTypedStarted) {
                    voice.listen(faces.settings.voiceNameTimeoutMs)
                }
            }
        } else {
            onNameDialogState?.invoke(false, null)
            val msgRes = if (fromUnmatchedFaceMode) R.string.face_mode_reg_ask_voice_only else R.string.face_reg_ask_name_voice_only
            say(getString(msgRes), remember = false) {
                if (regStage == RegStage.AWAITING_NAME) {
                    voice.listen(faces.settings.voiceNameTimeoutMs)
                }
            }
        }
    }

    fun onNameTypingActivity() {
        if (regStage != RegStage.AWAITING_NAME) return
        val now = SystemClock.elapsedRealtime()
        nameTypedStarted = true
        nameFlowLastActivityMs = now
        pendingRegCapturedAtMs = now
        modeController.recordInteraction(now)
        if (voice.listening) voice.stop()
    }

    fun submitTypedName(raw: String) {
        if (regStage != RegStage.AWAITING_NAME || pendingRegBitmap == null) return
        val now = SystemClock.elapsedRealtime()
        nameTypedStarted = true
        nameFlowLastActivityMs = now
        pendingRegCapturedAtMs = now
        modeController.recordInteraction(now)
        voice.stop()

        when (val res = NameValidator.validate(raw)) {
            is NameValidationResult.Valid -> {
                onNameDialogState?.invoke(false, null)
                handleValidatedName(res.formattedName, fromTypedDialog = true)
            }
            is NameValidationResult.Invalid -> {
                nameTries++
                if (nameTries >= faces.settings.maxNameTries) {
                    onNameDialogState?.invoke(false, null)
                    cancelFaceFlow(R.string.face_reg_name_tries_exceeded)
                } else {
                    val reasonText = invalidNameMessage(res.reason)
                    onNameDialogState?.invoke(true, reasonText)
                    say(reasonText, remember = false)
                }
            }
        }
    }

    private fun handleValidatedName(formattedName: String, fromTypedDialog: Boolean) {
        val now = SystemClock.elapsedRealtime()
        nameFlowLastActivityMs = now
        modeController.recordInteraction(now)

        if (faces.exists(formattedName)) {
            val canonical = faces.canonicalName(formattedName) ?: formattedName
            candidateName = canonical
            confirmPromptRetries = 0
            regStage = RegStage.AWAITING_EXISTING_CHOICE
            say(getString(R.string.face_reg_already_exists, canonical), remember = false) {
                if (regStage == RegStage.AWAITING_EXISTING_CHOICE) {
                    voice.listen(faces.settings.confirmTimeoutMs)
                }
            }
            return
        }

        if (fromTypedDialog) {
            finalizeSaveFace(formattedName, addToExisting = false)
        } else {
            candidateName = formattedName
            confirmPromptRetries = 0
            regStage = RegStage.AWAITING_CONFIRM
            say(getString(R.string.face_reg_heard_name, formattedName), remember = false) {
                if (regStage == RegStage.AWAITING_CONFIRM) {
                    voice.listen(faces.settings.confirmTimeoutMs)
                }
            }
        }
    }

    private fun finalizeSaveFace(name: String, addToExisting: Boolean) {
        val bmp = pendingRegBitmap ?: run {
            cancelFaceFlow()
            return
        }
        val returnToFaceMode = regSourceWasFaceMode && modeController.currentMode == AppMode.FACE_RECOGNITION
        onNameDialogState?.invoke(false, null)
        faces.enrollFace(bmp, name) { ok, resultMsg ->
            resetRegState()
            abandonAudioFocusForFlow()
            if (ok) {
                recentNamedFaces = emptyList()
                feedback.playSuccess()
            } else {
                feedback.playError()
            }
            if (returnToFaceMode && modeController.currentMode == AppMode.FACE_RECOGNITION) {
                faceModeUiSnippet = resultMsg
                faceModeLastSpoken = resultMsg
                faceModeRegDismissedUntilMs = 0L
                faceModeActive = true
                val gen = ++faceModeGeneration
                emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
                say(resultMsg) {
                    scheduleNextFaceScan(gen, FACE_RESCAN_AFTER_SPEAK_MS)
                }
            } else {
                modeController.markTaskFinished(SystemClock.elapsedRealtime())
                say(resultMsg) { maybeContinueListening() }
            }
        }
    }

    fun cancelFaceFlow(messageResId: Int = R.string.face_reg_cancelled) {
        val wasActive = isFaceFlowActive()
        val returnToFaceMode = regSourceWasFaceMode && modeController.currentMode == AppMode.FACE_RECOGNITION
        voice.stop()
        manageConfirm = ManageConfirm.NONE
        manageTargetName = null
        resetRegState()
        abandonAudioFocusForFlow()
        main.post { onNameDialogState?.invoke(false, null) }
        if (wasActive) {
            feedback.playError()
            if (returnToFaceMode && modeController.currentMode == AppMode.FACE_RECOGNITION) {
                faceModeRegDismissedUntilMs = SystemClock.elapsedRealtime() + 8_000L
                val msg = getString(messageResId)
                faceModeUiSnippet = msg
                faceModeLastSpoken = msg
                faceModeActive = true
                val gen = ++faceModeGeneration
                emitUi(emptyList(), DangerLevel.NONE, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
                say(msg, remember = false) {
                    scheduleNextFaceScan(gen, FACE_RESCAN_AFTER_SPEAK_MS)
                }
            } else {
                modeController.markTaskFinished(SystemClock.elapsedRealtime())
                say(getString(messageResId), remember = false) { maybeContinueListening() }
            }
        }
    }

    private fun checkFaceFlowTimeouts(now: Long) {
        if (regStage != RegStage.IDLE && regStage != RegStage.CAPTURING) {
            val bmp = pendingRegBitmap
            if (bmp == null || bmp.isRecycled) {
                cancelFaceFlow()
                return
            }
            // When the keyboard dialog is open on screen, wait indefinitely for Enter/Save or Cancel.
            val awaitingKeyboardDialog = regStage == RegStage.AWAITING_NAME &&
                uiVisible &&
                powerManager.isInteractive
            if (!awaitingKeyboardDialog &&
                (now - pendingRegCapturedAtMs >= faces.settings.pendingFaceTtlMs ||
                    now - nameFlowLastActivityMs >= faces.settings.pendingFaceTtlMs)
            ) {
                cancelFaceFlow()
                return
            }
        }
    }

    private fun invalidNameMessage(reason: NameInvalidReason): String = when (reason) {
        NameInvalidReason.EMPTY -> getString(R.string.face_reg_name_empty)
        NameInvalidReason.TOO_LONG -> getString(R.string.face_reg_name_too_long)
        NameInvalidReason.INVALID_CHARS -> getString(R.string.face_reg_name_invalid_chars)
    }

    private fun speakInvalidNameReason(reason: NameInvalidReason) {
        say(invalidNameMessage(reason), remember = false)
    }

    private fun listSavedPeople() {
        val list = faces.names()
        if (list.isEmpty()) {
            feedback.playError()
            say(getString(R.string.face_who_known_none)) { maybeContinueListening() }
            return
        }
        val noun = if (list.size == 1) "person" else "people"
        val joined = when (list.size) {
            1 -> list[0]
            2 -> "${list[0]} and ${list[1]}"
            else -> list.dropLast(1).joinToString(", ") + ", and " + list.last()
        }
        feedback.playSuccess()
        say(getString(R.string.face_who_known_list, list.size, noun, joined)) { maybeContinueListening() }
    }

    private fun startForgetOne(rawName: String) {
        val canonical = faces.canonicalName(rawName)
        if (canonical == null) {
            feedback.playError()
            say(getString(R.string.face_forget_unknown, rawName.trim())) { maybeContinueListening() }
            return
        }
        manageConfirm = ManageConfirm.FORGET_ONE
        manageTargetName = canonical
        say(getString(R.string.face_forget_confirm, canonical), remember = false) {
            if (manageConfirm == ManageConfirm.FORGET_ONE) {
                voice.listen(faces.settings.confirmTimeoutMs)
            }
        }
    }

    private fun startForgetEveryone() {
        if (!faces.hasSavedFaces()) {
            feedback.playError()
            say(getString(R.string.face_who_known_none)) { maybeContinueListening() }
            return
        }
        manageConfirm = ManageConfirm.FORGET_ALL_1
        manageTargetName = null
        say(getString(R.string.face_forget_all_confirm_1), remember = false) {
            if (manageConfirm == ManageConfirm.FORGET_ALL_1) {
                voice.listen(faces.settings.confirmTimeoutMs)
            }
        }
    }

    private fun attachPersonNames(dets: List<Detection>, now: Long): List<Detection> {
        val tracks = recentNamedFaces.filter { it.expiresAtMs >= now }
        if (tracks.isEmpty() || dets.isEmpty()) return dets
        return dets.map { d ->
            if (d.label != "person") return@map d
            val match = tracks.firstOrNull { f ->
                val fcx = (f.x1 + f.x2) * 0.5f
                val fcy = (f.y1 + f.y2) * 0.5f
                val inside = fcx in d.x1..d.x2 && fcy in d.y1..d.y2
                inside || Detector.iou(d, Detection("person", 1f, f.x1, f.y1, f.x2, f.y2)) > 0.05f
            }
            if (match != null) d.copy(displayName = match.name) else d
        }
    }

    private fun maybeIdentifyFaces(frame: Bitmap, dets: List<Detection>, now: Long) {
        if (!faces.available || !faces.hasSavedFaces() || faceBusy.get()) return
        val hasPersonDet = dets.any { it.label == "person" }
        val minIntervalMs = if (hasPersonDet) 1000L else 2800L
        if (now - lastFaceRun < minIntervalMs) return
        lastFaceRun = now
        faceBusy.set(true)
        faces.identifyAllFaces(frame) { results ->
            faceBusy.set(false)
            if (modeController.currentMode != AppMode.WALKING) return@identifyAllFaces
            val t = SystemClock.elapsedRealtime()
            recentNamedFaces = results.mapNotNull { r ->
                val name = r.name ?: return@mapNotNull null
                NamedFaceTrack(name, r.x1, r.y1, r.x2, r.y2, t + 5_000L)
            }
            if (!modeController.effectiveAlertsOn ||
                voice.listening ||
                practiceMode ||
                introPlaying ||
                activeTool != ActiveTool.NONE ||
                isFaceFlowActive()
            ) {
                return@identifyAllFaces
            }
            val fresh = results.filter { it.name != null && t - (faceSpoken[it.name] ?: 0L) > 10_000L }
            if (fresh.isNotEmpty()) {
                fresh.forEach { faceSpoken[it.name!!] = t }
                val firstZone = fresh.first().zone
                feedback.playObstacleCue(firstZone, urgent = false)
                sayQueued(fresh.joinToString(", ") { r ->
                    if (r.zone == "ahead") "${r.name} ahead" else "${r.name} on your ${r.zone}"
                }, remember = true)
            }
        }
    }

    fun setAlerts(on: Boolean) {
        val msg = modeController.setManualAlerts(on, SystemClock.elapsedRealtime())
        refreshNotification()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        say(msg) { maybeContinueListening() }
    }

    fun listen() {
        activeTool = ActiveTool.NONE
        textModeRescanRunnable?.let { main.removeCallbacks(it) }
        textModeRescanRunnable = null
        faceModeRescanRunnable?.let { main.removeCallbacks(it) }
        faceModeRescanRunnable = null
        modeController.recordInteraction(SystemClock.elapsedRealtime())
        main.post {
            speaker.stop()
            lastStatus = "${modeController.statusBadge()} | Listening..."
            emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
            voice.listen()
        }
    }

    private fun maybeContinueListening() {
        if (continuousListening && !isFaceFlowActive()) {
            main.postDelayed({ if (continuousListening && !voice.listening) listen() }, 250L)
        } else if (textModeActive && modeController.currentMode == AppMode.TEXT) {
            scheduleNextTextScan(textModeGeneration, TEXT_RESCAN_NO_TEXT_MS)
        } else if (faceModeActive && modeController.currentMode == AppMode.FACE_RECOGNITION) {
            scheduleNextFaceScan(faceModeGeneration, FACE_RESCAN_NO_MATCH_MS)
        }
    }

    private fun handleVoiceError(msg: String, errorCode: Int) {
        val now = SystemClock.elapsedRealtime()
        if (manageConfirm != ManageConfirm.NONE) {
            manageConfirm = ManageConfirm.NONE
            manageTargetName = null
            feedback.playError()
            say(getString(R.string.face_reg_cancelled), remember = false) { maybeContinueListening() }
            return
        }

        if (regStage == RegStage.AWAITING_CONFIRM || regStage == RegStage.AWAITING_EXISTING_CHOICE) {
            if (confirmPromptRetries < 1) {
                confirmPromptRetries++
                nameFlowLastActivityMs = now
                val prompt = if (regStage == RegStage.AWAITING_CONFIRM) {
                    getString(R.string.face_reg_confirm_save, candidateName ?: "")
                } else {
                    getString(R.string.face_reg_already_exists, candidateName ?: "")
                }
                say(prompt, remember = false) {
                    if (regStage == RegStage.AWAITING_CONFIRM || regStage == RegStage.AWAITING_EXISTING_CHOICE) {
                        voice.listen(faces.settings.confirmTimeoutMs)
                    }
                }
            } else {
                cancelFaceFlow()
            }
            return
        }

        if (regStage == RegStage.AWAITING_NAME) {
            if (errorCode == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
                cancelFaceFlow()
                return
            }
            // If screen is on with dialog open, user can type; otherwise re-ask once and let 60s timer cancel.
            if (!uiVisible || !powerManager.isInteractive) {
                if (confirmPromptRetries < 1) {
                    confirmPromptRetries++
                    say(getString(R.string.face_reg_ask_name_voice_only), remember = false) {
                        if (regStage == RegStage.AWAITING_NAME) {
                            voice.listen(faces.settings.voiceNameTimeoutMs)
                        }
                    }
                } else {
                    cancelFaceFlow()
                }
            }
            return
        }

        feedback.playError()
        val activeTextGen = if (textModeActive && modeController.currentMode == AppMode.TEXT) textModeGeneration else -1L
        val activeFaceGen = if (faceModeActive && modeController.currentMode == AppMode.FACE_RECOGNITION) faceModeGeneration else -1L
        say(msg) {
            when {
                activeTextGen > 0L -> scheduleNextTextScan(activeTextGen, TEXT_RESCAN_NO_TEXT_MS)
                activeFaceGen > 0L -> scheduleNextFaceScan(activeFaceGen, FACE_RESCAN_NO_MATCH_MS)
                else -> maybeContinueListening()
            }
        }
    }

    private fun handleVoiceResult(raw: String) {
        val now = SystemClock.elapsedRealtime()
        modeController.recordInteraction(now)
        val norm = raw.lowercase().trim()

        if (manageConfirm != ManageConfirm.NONE) {
            handleManageConfirmVoice(norm)
            return
        }

        if (regStage != RegStage.IDLE) {
            handleRegFlowVoice(raw, norm, now)
            return
        }

        handleCommand(raw)
    }

    private fun handleManageConfirmVoice(norm: String) {
        when (manageConfirm) {
            ManageConfirm.FORGET_ONE -> {
                val target = manageTargetName
                manageConfirm = ManageConfirm.NONE
                manageTargetName = null
                if (isAffirmative(norm) && target != null) {
                    val deleted = faces.delete(target)
                    if (deleted) recentNamedFaces = emptyList()
                    if (deleted) feedback.playSuccess() else feedback.playError()
                    say(
                        if (deleted) getString(R.string.face_forget_done, target)
                        else getString(R.string.face_forget_unknown, target)
                    ) { maybeContinueListening() }
                } else {
                    feedback.playTick()
                    say(getString(R.string.face_reg_cancelled), remember = false) { maybeContinueListening() }
                }
            }
            ManageConfirm.FORGET_ALL_1 -> {
                if (isAffirmative(norm)) {
                    manageConfirm = ManageConfirm.FORGET_ALL_2
                    say(getString(R.string.face_forget_all_confirm_2), remember = false) {
                        if (manageConfirm == ManageConfirm.FORGET_ALL_2) {
                            voice.listen(faces.settings.confirmTimeoutMs)
                        }
                    }
                } else {
                    manageConfirm = ManageConfirm.NONE
                    feedback.playTick()
                    say(getString(R.string.face_reg_cancelled), remember = false) { maybeContinueListening() }
                }
            }
            ManageConfirm.FORGET_ALL_2 -> {
                manageConfirm = ManageConfirm.NONE
                if (isAffirmative(norm)) {
                    faces.deleteAll()
                    recentNamedFaces = emptyList()
                    feedback.playSuccess()
                    say(getString(R.string.face_forget_all_done)) { maybeContinueListening() }
                } else {
                    feedback.playTick()
                    say(getString(R.string.face_reg_cancelled), remember = false) { maybeContinueListening() }
                }
            }
            ManageConfirm.NONE -> Unit
        }
    }

    private fun handleRegFlowVoice(raw: String, norm: String, now: Long) {
        nameFlowLastActivityMs = now

        if (norm == "cancel" || "cancel" in norm || norm == "stop") {
            cancelFaceFlow()
            return
        }
        if ("walking mode" in norm || "exit mode" in norm || "stop face" in norm || "exit face" in norm) {
            switchToWalkingMode()
            return
        }
        if (norm == "again" || "capture again" in norm) {
            startRemember()
            return
        }

        when (regStage) {
            RegStage.CAPTURING -> Unit
            RegStage.AWAITING_NAME -> {
                when (val res = NameValidator.validate(raw)) {
                    is NameValidationResult.Valid -> {
                        onNameDialogState?.invoke(false, null)
                        handleValidatedName(res.formattedName, fromTypedDialog = false)
                    }
                    is NameValidationResult.Invalid -> {
                        nameTries++
                        if (nameTries >= faces.settings.maxNameTries) {
                            onNameDialogState?.invoke(false, null)
                            cancelFaceFlow(R.string.face_reg_name_tries_exceeded)
                        } else {
                            say(invalidNameMessage(res.reason), remember = false) {
                                if (regStage == RegStage.AWAITING_NAME) {
                                    voice.listen(faces.settings.voiceNameTimeoutMs)
                                }
                            }
                        }
                    }
                }
            }
            RegStage.AWAITING_CONFIRM -> {
                val name = candidateName ?: return cancelFaceFlow()
                when {
                    isAffirmative(norm) || norm == "save" -> finalizeSaveFace(name, addToExisting = false)
                    "spell" in norm -> {
                        val spelled = NameValidator.spellOut(name)
                        say(getString(R.string.face_reg_spelled, spelled), remember = false) {
                            if (regStage == RegStage.AWAITING_CONFIRM) {
                                voice.listen(faces.settings.confirmTimeoutMs)
                            }
                        }
                    }
                    isNegative(norm) || "different" in norm -> {
                        nameTries = 0
                        regStage = RegStage.AWAITING_NAME
                        promptForNameInput()
                    }
                    else -> {
                        when (val res = NameValidator.validate(raw)) {
                            is NameValidationResult.Valid -> handleValidatedName(res.formattedName, fromTypedDialog = false)
                            is NameValidationResult.Invalid -> {
                                say(getString(R.string.face_reg_confirm_save, name), remember = false) {
                                    if (regStage == RegStage.AWAITING_CONFIRM) {
                                        voice.listen(faces.settings.confirmTimeoutMs)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            RegStage.AWAITING_EXISTING_CHOICE -> {
                val name = candidateName ?: return cancelFaceFlow()
                when {
                    norm == "add" || "add" in norm || isAffirmative(norm) -> finalizeSaveFace(name, addToExisting = true)
                    isNegative(norm) || "different" in norm -> {
                        nameTries = 0
                        regStage = RegStage.AWAITING_NAME
                        promptForNameInput()
                    }
                    else -> {
                        when (val res = NameValidator.validate(raw)) {
                            is NameValidationResult.Valid -> handleValidatedName(res.formattedName, fromTypedDialog = false)
                            is NameValidationResult.Invalid -> {
                                say(getString(R.string.face_reg_already_exists, name), remember = false) {
                                    if (regStage == RegStage.AWAITING_EXISTING_CHOICE) {
                                        voice.listen(faces.settings.confirmTimeoutMs)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            RegStage.IDLE -> Unit
        }
    }

    private fun isAffirmative(norm: String): Boolean =
        norm == "yes" || norm == "yeah" || norm == "yep" || norm == "confirm" || norm == "ok" || norm == "okay" ||
            "yes " in norm || " yes" in norm

    private fun isNegative(norm: String): Boolean =
        norm == "no" || norm == "nope" || " no" in norm || "no " in norm

    private fun handleCommand(raw: String) {
        val intent = CommandParser.parse(raw)
        if (modeController.currentMode == AppMode.TEXT &&
            intent !in setOf(
                VoiceIntent.ReadText,
                VoiceIntent.EnterTextMode,
                VoiceIntent.ExitToWalkingMode,
                VoiceIntent.RepeatLast,
                VoiceIntent.SpeakFaster,
                VoiceIntent.SpeakSlower,
                VoiceIntent.NormalSpeed,
                VoiceIntent.TorchOn,
                VoiceIntent.TorchOff,
                VoiceIntent.TorchAuto,
                VoiceIntent.Unknown
            )
        ) {
            leaveTextModeForNextInstruction()
        }
        if (modeController.currentMode == AppMode.FACE_RECOGNITION &&
            intent !in setOf(
                VoiceIntent.WhoIsThis,
                VoiceIntent.EnterFaceMode,
                VoiceIntent.ExitToWalkingMode,
                VoiceIntent.RepeatLast,
                VoiceIntent.SpeakFaster,
                VoiceIntent.SpeakSlower,
                VoiceIntent.NormalSpeed,
                VoiceIntent.TorchOn,
                VoiceIntent.TorchOff,
                VoiceIntent.TorchAuto,
                VoiceIntent.WhoDoYouKnow,
                VoiceIntent.Unknown
            )
        ) {
            leaveFaceModeForNextInstruction()
        }
        when (intent) {
            VoiceIntent.Describe -> describe()
            VoiceIntent.ReadText -> readText()
            VoiceIntent.WhoIsThis -> identifyFaces()
            VoiceIntent.StartRememberFace -> startRemember()
            is VoiceIntent.RememberFaceAs -> startRemember(intent.name)
            is VoiceIntent.ForgetFace -> startForgetOne(intent.name)
            VoiceIntent.ForgetEveryone -> startForgetEveryone()
            VoiceIntent.WhoDoYouKnow -> listSavedPeople()
            VoiceIntent.EnterFaceMode -> identifyFaces()
            VoiceIntent.EnterTextMode -> enterTextModeOnly()
            VoiceIntent.ExitToWalkingMode -> switchToWalkingMode()
            VoiceIntent.PauseAlerts -> setAlerts(false)
            VoiceIntent.ResumeAlerts -> setAlerts(true)
            VoiceIntent.RepeatLast -> repeatLast()
            VoiceIntent.SpeakFaster -> {
                val r = speaker.adjustRate(0.2f)
                feedback.playSuccess()
                say("Speaking faster, ${"%.1f".format(r)} speed.") { maybeContinueListening() }
            }
            VoiceIntent.SpeakSlower -> {
                val r = speaker.adjustRate(-0.2f)
                feedback.playSuccess()
                say("Speaking slower, ${"%.1f".format(r)} speed.") { maybeContinueListening() }
            }
            VoiceIntent.NormalSpeed -> {
                speaker.resetRate()
                feedback.playSuccess()
                say("Normal speech speed restored.") { maybeContinueListening() }
            }
            VoiceIntent.TorchOn -> {
                autoTorch = false
                torchForcedOn = true
                setTorch(true, null)
                feedback.playSuccess()
                say("Flashlight on.") { maybeContinueListening() }
            }
            VoiceIntent.TorchOff -> {
                autoTorch = false
                torchForcedOn = false
                setTorch(false, null)
                feedback.playSuccess()
                say("Flashlight off.") { maybeContinueListening() }
            }
            VoiceIntent.TorchAuto -> {
                autoTorch = true
                torchForcedOn = false
                feedback.playSuccess()
                say("Automatic flashlight enabled.") { maybeContinueListening() }
            }
            VoiceIntent.StartPractice -> {
                if (!practiceMode) togglePractice()
            }
            VoiceIntent.StopPractice -> {
                if (practiceMode) togglePractice()
            }
            VoiceIntent.StartContinuous -> {
                continuousListening = true
                feedback.playSuccess()
                say("Continuous listening on. Say stop listening to turn it off.") { maybeContinueListening() }
            }
            VoiceIntent.StopContinuous -> {
                continuousListening = false
                voice.stop()
                feedback.playSuccess()
                say("Continuous listening off.")
            }
            VoiceIntent.SkipIntro -> {
                val wasPlaying = stopIntroIfPlaying()
                feedback.playSuccess()
                say(if (wasPlaying) "Intro skipped." else "No intro is playing.") { maybeContinueListening() }
            }
            VoiceIntent.ShortIntroOff -> {
                getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
                    .edit().putBoolean(KEY_SHORT_INTRO, false).apply()
                stopIntroIfPlaying()
                feedback.playSuccess()
                say("Short intro turned off.") { maybeContinueListening() }
            }
            VoiceIntent.ShortIntroOn -> {
                getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
                    .edit().putBoolean(KEY_SHORT_INTRO, true).apply()
                feedback.playSuccess()
                say("Short intro turned on.") { maybeContinueListening() }
            }
            VoiceIntent.CheckStairs -> checkCustomHazard(setOf("stairs", "stairs_up", "stairs_down"))
            VoiceIntent.CheckCurb -> checkCustomHazard(setOf("curb"))
            VoiceIntent.CheckHole -> checkCustomHazard(setOf("pothole"))
            VoiceIntent.ScanBarcode -> { feedback.playTick(); startBarcodeScan() }
            VoiceIntent.IdentifyColour -> { feedback.playTick(); startColourNaming() }
            VoiceIntent.ReadLabel -> { feedback.playTick(); startLabelRead() }
            VoiceIntent.IdentifyCurrency -> { feedback.playTick(); startCurrencyCheck() }
            VoiceIntent.Help -> say(HELP_TEXT) { maybeContinueListening() }
            VoiceIntent.Unknown -> {
                feedback.playError()
                say("I didn't catch that. Say help for commands.") { maybeContinueListening() }
            }
        }
    }

    override fun onDestroy() {
        main.removeCallbacks(modeTickRunnable)
        modeController.resetOnErrorOrStop()
        abandonAudioFocusForFlow()
        lifecycleRegistry.currentState = Lifecycle.State.DESTROYED
        onUiUpdate = null
        onNameDialogState = null
        motion?.stop()
        mediaButtons?.release()
        wakeLock?.let { if (it.isHeld) it.release() }
        clipClosing.set(true)
        if (::analysisExecutor.isInitialized) analysisExecutor.shutdown()
        if (::hazardExecutor.isInitialized) hazardExecutor.shutdown()
        if (::clipExecutor.isInitialized) {
            clipExecutor.execute {
                clipClassifier?.close()
                clipClassifier = null
            }
            clipExecutor.shutdown()
        }
        if (::bgExecutor.isInitialized) bgExecutor.shutdown()
        detector?.close()
        hazardDetector?.close()
        stairsDetector?.close()
        if (::faces.isInitialized) faces.close()
        if (::textReader.isInitialized) textReader.close()
        if (::barcodeReader.isInitialized) barcodeReader.close()
        if (::currencyRecognizer.isInitialized) currencyRecognizer.close()
        if (::voice.isInitialized) voice.destroy()
        if (::feedback.isInitialized) feedback.shutdown()
        if (::speaker.isInitialized) speaker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL_ID = "vision_assistant_channel"
        private const val NOTIFICATION_ID = 1001
        private const val KEY_ONBOARDING_DONE = "onboarding_done"
        private const val KEY_SHORT_INTRO = "short_intro_enabled"
        private const val BARCODE_TIMEOUT_MS = 8000L
        private const val COLOUR_SAMPLE_FRAMES = 4
        private const val MODE_TICK_INTERVAL_MS = 500L
        private const val TEXT_RESCAN_AFTER_SPEAK_MS = 1500L
        private const val TEXT_RESCAN_SAME_TEXT_MS = 1400L
        private const val TEXT_RESCAN_NO_TEXT_MS = 1100L
        private const val TEXT_MISS_SPEAK_INTERVAL_MS = 6500L
        private const val FACE_RESCAN_AFTER_SPEAK_MS = 1500L
        private const val FACE_RESCAN_SAME_MS = 1400L
        private const val FACE_RESCAN_NO_MATCH_MS = 1100L
        private val TOOL_NAMES = listOf(
            R.string.tool_name_barcode,
            R.string.tool_name_colour,
            R.string.tool_name_label,
            R.string.tool_name_currency
        )

        private val SHORT_INTRO_STEPS = listOf(
            IntroStep(0, 8, "Vision Assistant ready.", IntroAnim.READY),
            IntroStep(1, 8, "Tap once to describe what is around you.", IntroAnim.TAP),
            IntroStep(2, 8, "Double tap to read text.", IntroAnim.DOUBLE_TAP),
            IntroStep(3, 8, "Press and hold, then speak a command.", IntroAnim.LONG_PRESS),
            IntroStep(4, 8, "Swipe right to open face mode.", IntroAnim.SWIPE_RIGHT),
            IntroStep(5, 8, "Swipe up or down to pause or resume alerts.", IntroAnim.SWIPE_VERTICAL),
            IntroStep(6, 8, "Tap with two fingers to repeat the last message.", IntroAnim.TWO_FINGER_TAP),
            IntroStep(7, 8, "Tap with three fingers to hear these instructions again.", IntroAnim.THREE_FINGER_TAP)
        )

        const val ACTION_TOGGLE_ALERTS = "com.visionassistant.app.ACTION_TOGGLE_ALERTS"
        const val ACTION_STOP_SERVICE = "com.visionassistant.app.ACTION_STOP_SERVICE"

        const val READY_LINE =
            "Vision Assistant ready. Long press anywhere to speak a command, or say help."

        const val GESTURE_GUIDE =
            "Single tap anywhere to describe what's ahead. Double tap to read text. " +
                "Long press to speak a command. Swipe right to open face mode, " +
                "swipe up or down to pause alerts, two-finger tap to repeat, and three-finger tap anytime for help. " +
                "Hazard detection is a help only. Keep using your cane or guide dog."

        const val HELP_TEXT =
            "$GESTURE_GUIDE You can also press volume down to speak, volume up to describe, " +
                "or shake the phone for an emergency check. Voice commands include: describe, read text, " +
                "face mode, text mode, walking mode, who do you know, forget everyone, " +
                "scan barcode, what colour, read label, read currency, " +
                "are there stairs, any steps, is there a kerb, is there a hole, who is this, forget a name, pause or resume alerts, " +
                "speak faster or slower, flashlight on or off, continuous listening, and practice gestures."
    }
}
