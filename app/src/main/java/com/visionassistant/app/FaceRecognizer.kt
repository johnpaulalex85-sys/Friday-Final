package com.visionassistant.app

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import com.visionassistant.app.face.FaceSettings
import com.visionassistant.app.face.FaceStoreLoadStatus
import dev.soloface.faces.FaceEngine
import dev.soloface.faces.FaceScanOutcome
import dev.soloface.faces.IdentifiedFace
import java.util.concurrent.Callable
import java.util.concurrent.Executors

data class FaceResult(
    val name: String?,
    val zone: String,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float
)

/**
 * Wraps SoloFace's [FaceEngine] (`:faces` module) on one dedicated background thread
 * per SoloFace's threading contract, providing face registration, exclusive recognition,
 * and walking-mode person identification.
 */
class FaceRecognizer(context: Context) {

    private val appContext = context.applicationContext
    val settings: FaceSettings = FaceSettings.load(appContext)
    val loadStatus: FaceStoreLoadStatus = FaceStoreLoadStatus()

    private val main = Handler(Looper.getMainLooper())
    private val engineExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "SoloFaceEngineThread")
    }

    // Must only be accessed from engineExecutor.
    private var engine: FaceEngine? = null
    @Volatile private var closed = false
    @Volatile private var cachedNames: List<String> = emptyList()
    @Volatile var available: Boolean = true
        private set

    init {
        engineExecutor.execute {
            try {
                val created = FaceEngine(appContext)
                engine = created
                cachedNames = created.names()
                available = true
            } catch (_: Throwable) {
                available = false
            }
        }
    }

    fun names(): List<String> = cachedNames

    fun hasSavedFaces(): Boolean = cachedNames.isNotEmpty()

    fun exists(name: String): Boolean =
        cachedNames.any { it.equals(name.trim(), ignoreCase = true) }

    fun canonicalName(name: String): String? =
        cachedNames.firstOrNull { it.equals(name.trim(), ignoreCase = true) }

    fun checkEnrollableFace(uprightFrame: Bitmap, cb: (String?) -> Unit) {
        if (closed) return
        val copy = uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
        engineExecutor.execute {
            val guidance = try {
                if (closed) null else engine?.checkEnrollableFace(copy)
            } catch (_: Throwable) {
                "Could not check face. Try again."
            } finally {
                if (!copy.isRecycled) copy.recycle()
            }
            if (!closed) {
                main.post { cb(guidance) }
            }
        }
    }

    fun scanFaceDetailed(uprightFrame: Bitmap, cb: (FaceScanOutcome) -> Unit) {
        if (closed) return
        val copy = uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
        engineExecutor.execute {
            val outcome = try {
                if (closed) {
                    FaceScanOutcome(null, false, "")
                } else {
                    engine?.scanDetailed(copy)
                        ?: FaceScanOutcome(null, false, "Face engine unavailable.")
                }
            } catch (_: Throwable) {
                FaceScanOutcome(null, false, "Could not process the face. Try again.")
            } finally {
                if (!copy.isRecycled) copy.recycle()
            }
            if (!closed && outcome.message.isNotEmpty()) {
                main.post { cb(outcome) }
            }
        }
    }

    fun scanForFaceMessage(uprightFrame: Bitmap, cb: (String) -> Unit) {
        if (closed) return
        val copy = uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
        engineExecutor.execute {
            val msg = try {
                if (closed) "" else (engine?.scan(copy) ?: "Face engine unavailable.")
            } catch (_: Throwable) {
                "Could not process the face. Try again."
            } finally {
                if (!copy.isRecycled) copy.recycle()
            }
            if (!closed && msg.isNotEmpty()) {
                main.post { cb(msg) }
            }
        }
    }

    fun enrollFace(uprightFrame: Bitmap, name: String, cb: (success: Boolean, message: String) -> Unit) {
        if (closed) return
        val copy = uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
        engineExecutor.execute {
            var ok = false
            val msg = try {
                val eng = engine
                if (eng == null) {
                    main.post { cb(false, "Face engine unavailable.") }
                    return@execute
                }
                val result = eng.scan(copy, name)
                cachedNames = eng.names()
                ok = result.startsWith("Saved ", ignoreCase = true)
                result
            } catch (_: Throwable) {
                "Could not save the face. Try again."
            } finally {
                if (!copy.isRecycled) copy.recycle()
            }
            if (!closed) {
                main.post { cb(ok, msg) }
            }
        }
    }

    /**
     * Identifies all visible faces in [uprightFrame] (used in normal walking mode
     * to label detected people on screen and announce recognized people).
     */
    fun identifyAllFaces(uprightFrame: Bitmap, cb: (List<FaceResult>) -> Unit) {
        if (closed || !hasSavedFaces()) {
            cb(emptyList())
            return
        }
        val fw = uprightFrame.width.coerceAtLeast(1).toFloat()
        val fh = uprightFrame.height.coerceAtLeast(1).toFloat()
        val copy = uprightFrame.copy(Bitmap.Config.ARGB_8888, false)
        engineExecutor.execute {
            val mapped = try {
                if (closed) emptyList()
                else {
                    val found: List<IdentifiedFace> = engine?.identifyAll(copy).orEmpty()
                    found.map { item ->
                        val b = item.box
                        val x1 = (b.left / fw).coerceIn(0f, 1f)
                        val y1 = (b.top / fh).coerceIn(0f, 1f)
                        val x2 = (b.right / fw).coerceIn(0f, 1f)
                        val y2 = (b.bottom / fh).coerceIn(0f, 1f)
                        val cx = (x1 + x2) * 0.5f
                        FaceResult(
                            name = item.name,
                            zone = zoneForCenter(cx),
                            x1 = x1,
                            y1 = y1,
                            x2 = x2,
                            y2 = y2
                        )
                    }
                }
            } catch (_: Throwable) {
                emptyList()
            } finally {
                if (!copy.isRecycled) copy.recycle()
            }
            if (!closed) {
                main.post { cb(mapped) }
            }
        }
    }

    fun delete(name: String): Boolean {
        if (closed) return false
        return try {
            engineExecutor.submit(Callable {
                val eng = engine ?: return@Callable false
                val removed = eng.delete(name)
                cachedNames = eng.names()
                removed
            }).get()
        } catch (_: Throwable) {
            false
        }
    }

    fun deleteAll(): Int {
        if (closed) return 0
        return try {
            engineExecutor.submit(Callable {
                val eng = engine ?: return@Callable 0
                val removed = eng.deleteAll()
                cachedNames = eng.names()
                removed
            }).get()
        } catch (_: Throwable) {
            0
        }
    }

    fun close() {
        if (closed) return
        closed = true
        engineExecutor.execute {
            try {
                engine?.close()
            } catch (_: Throwable) {
            }
            engine = null
        }
        engineExecutor.shutdown()
    }

    companion object {
        fun zoneForCenter(cxNorm: Float): String =
            if (cxNorm < 0.32f) "left" else if (cxNorm > 0.68f) "right" else "ahead"
    }
}
