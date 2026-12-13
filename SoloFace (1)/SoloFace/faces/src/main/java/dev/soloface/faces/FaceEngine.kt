package dev.soloface.faces

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import org.tensorflow.lite.Interpreter
import java.nio.*
import kotlin.math.*

data class IdentifiedFace(val name: String?, val box: Rect)

data class FaceScanOutcome(
    val matchedName: String?,
    val unmatchedFaceDetected: Boolean,
    val message: String
)

/** Use one instance on a single background thread. Frames must be upright and unmirrored. */
class FaceEngine(context: Context) : AutoCloseable {
    private val app = context.applicationContext
    private val book = FaceBook(app)
    private val detector = FaceDetection.getClient(FaceDetectorOptions.Builder()
        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE).build())
    private val model = lazy {
        val bytes = app.assets.open("mobilefacenet.tflite").use { it.readBytes() }
        val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        buffer.put(bytes)
        buffer.rewind()
        Interpreter(buffer, Interpreter.Options().apply { setNumThreads(2) })
    }
    private val inSize = 112
    private val outDim = 192

    fun names() = book.load().keys.sorted()
    fun hasSavedFaces() = book.load().isNotEmpty()
    fun delete(name: String): Boolean {
        val people = book.load()
        val key = people.keys.firstOrNull { it.equals(name.trim(), ignoreCase = true) } ?: return false
        people.remove(key)
        book.save(people)
        return true
    }
    fun deleteAll(): Int {
        val people = book.load()
        val count = people.size
        if (count > 0) book.save(emptyMap())
        return count
    }

    private sealed class FaceValidation {
        data class Valid(val face: com.google.mlkit.vision.face.Face, val box: Rect) : FaceValidation()
        data class Guidance(val message: String) : FaceValidation()
    }

    private fun validateSingleFace(frame: Bitmap): FaceValidation {
        val faces = Tasks.await(detector.process(InputImage.fromBitmap(frame, 0)))
        if (faces.isEmpty()) return FaceValidation.Guidance("No face found. Hold the camera at eye level in good light.")
        if (faces.size != 1) return FaceValidation.Guidance("More than one face. Frame one person at a time.")
        val face = faces.single()
        val r = face.boundingBox
        if (r.width() < 112 || r.width() < frame.width * 0.13f) {
            return FaceValidation.Guidance("Face too small. Move closer.")
        }
        if (r.left < 0 || r.top < 0 || r.right > frame.width || r.bottom > frame.height) {
            return FaceValidation.Guidance("Face partly outside the picture. Move back and centre the face.")
        }
        if (abs(face.headEulerAngleY) > 25 || abs(face.headEulerAngleZ) > 20 || abs(face.headEulerAngleX) > 25) {
            return FaceValidation.Guidance("Please face the camera directly.")
        }
        return FaceValidation.Valid(face, r)
    }

    /**
     * Checks whether [frame] contains a single well-framed face suitable for enrollment
     * without modifying stored profiles. Returns null if ready, or guidance text if not.
     */
    fun checkEnrollableFace(frame: Bitmap): String? =
        when (val v = validateSingleFace(frame)) {
            is FaceValidation.Valid -> null
            is FaceValidation.Guidance -> v.message
        }

    /**
     * Runs face identification for Face Recognition Mode, validating framing first so callers
     * can tell whether no face is framed, a saved person matched, or a visible face was not matched.
     */
    fun scanDetailed(frame: Bitmap): FaceScanOutcome {
        val valid = when (val v = validateSingleFace(frame)) {
            is FaceValidation.Valid -> v
            is FaceValidation.Guidance -> return FaceScanOutcome(null, false, v.message)
        }
        val people = book.load()
        if (people.isEmpty()) {
            return FaceScanOutcome(null, true, "Face not matched. Registering this face.")
        }
        val embedding = embed(crop(frame, valid.box))
        val found = match(embedding, people)
        return if (found != null) {
            FaceScanOutcome(found, false, "Possible match. $found.")
        } else {
            FaceScanOutcome(null, true, "Unknown face. Registering this face.")
        }
    }

    /**
     * Identifies all visible faces in [frame] (sorted left-to-right) against saved profiles.
     * Used in normal walking mode to label detected people on screen.
     */
    fun identifyAll(frame: Bitmap): List<IdentifiedFace> {
        val people = book.load()
        if (people.isEmpty()) return emptyList()
        val faces = Tasks.await(detector.process(InputImage.fromBitmap(frame, 0)))
        if (faces.isEmpty()) return emptyList()
        return faces.sortedBy { it.boundingBox.centerX() }.mapNotNull { face ->
            val r = face.boundingBox
            if (r.width() < 48 || r.height() < 48) return@mapNotNull null
            val embedding = embed(crop(frame, r))
            val found = match(embedding, people)
            IdentifiedFace(found, r)
        }
    }

    fun scan(frame: Bitmap, enrollAs: String? = null): String {
        val people = book.load()
        if (enrollAs == null && people.isEmpty()) return "Register a person first."
        val valid = when (val v = validateSingleFace(frame)) {
            is FaceValidation.Valid -> v
            is FaceValidation.Guidance -> return v.message
        }
        val embedding = embed(crop(frame, valid.box))
        val found = match(embedding, people)
        if (enrollAs == null) return found?.let { "Possible match. $it." } ?: "Unknown face."
        val name = enrollAs.trim()
        require(name.length in 1..48)
        val existing = people.keys.firstOrNull { it.equals(name,true) }
        if (existing != null && existing != found) return "That name is already saved. Check the name and try again."
        if (existing == null && found != null) return "Possible duplicate. Check the saved profile for $found."
        val key = existing ?: name
        people[key] = (people[key].orEmpty() + listOf(embedding)).takeLast(5)
        book.save(people)
        return "Saved $key. Sample count ${people.getValue(key).size}."
    }
    private fun crop(src: Bitmap, r: Rect): Bitmap {
        val padX = (r.width() * 0.1f).toInt(); val padY = (r.height() * 0.1f).toInt()
        val l = max(0, r.left - padX); val t = max(0, r.top - padY)
        val rr = min(src.width, r.right + padX); val b = min(src.height, r.bottom + padY)
        return Bitmap.createBitmap(src, l, t, max(1, rr - l), max(1, b - t))
    }

    private fun embed(face: Bitmap): FloatArray {
        val engine = model.value
        val scaled = Bitmap.createScaledBitmap(face, inSize, inSize, true)
        val px = IntArray(inSize * inSize)
        scaled.getPixels(px, 0, inSize, 0, 0, inSize, inSize)
        if (scaled !== face) scaled.recycle()
        val buf = ByteBuffer.allocateDirect(4 * inSize * inSize * 3).order(ByteOrder.nativeOrder())
        for (p in px) {
            buf.putFloat((((p shr 16) and 0xFF) - 127.5f) / 128f)
            buf.putFloat((((p shr 8) and 0xFF) - 127.5f) / 128f)
            buf.putFloat(((p and 0xFF) - 127.5f) / 128f)
        }
        buf.rewind()
        val out = Array(1) { FloatArray(outDim) }
        engine.run(buf, out)
        var norm = 0f
        for (v in out[0]) norm += v * v
        require(norm.isFinite() && norm > 1e-12f)
        norm = sqrt(norm)
        return FloatArray(outDim) { out[0][it] / norm }
    }

    override fun close() {
        detector.close()
        if (model.isInitialized()) model.value.close()
    }
}
