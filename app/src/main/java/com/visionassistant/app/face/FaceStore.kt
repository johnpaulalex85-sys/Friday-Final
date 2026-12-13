package com.visionassistant.app.face

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

interface FaceCipher {
    fun encrypt(plain: ByteArray): ByteArray
    fun decrypt(cipherText: ByteArray): ByteArray
}

/**
 * Android Keystore backed AES-256-GCM cipher with zero extra library dependencies.
 */
class AndroidKeyStoreFaceCipher(
    private val keyAlias: String = DEFAULT_KEY_ALIAS
) : FaceCipher {

    private fun getOrCreateKey(): SecretKey {
        val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
        val existing = ks.getKey(keyAlias, null) as? SecretKey
        if (existing != null) return existing

        val spec = KeyGenParameterSpec.Builder(
            keyAlias,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build()

        val keyGen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
        keyGen.init(spec)
        return keyGen.generateKey()
    }

    override fun encrypt(plain: ByteArray): ByteArray {
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())
        val iv = cipher.iv
        val encrypted = cipher.doFinal(plain)
        return ByteBuffer.allocate(4 + iv.size + encrypted.size)
            .putInt(iv.size)
            .put(iv)
            .put(encrypted)
            .array()
    }

    override fun decrypt(cipherText: ByteArray): ByteArray {
        val buf = ByteBuffer.wrap(cipherText)
        if (buf.remaining() < 4) throw IllegalArgumentException("Corrupt ciphertext header")
        val ivLen = buf.int
        if (ivLen <= 0 || ivLen > 64 || buf.remaining() <= ivLen) {
            throw IllegalArgumentException("Invalid IV length: $ivLen")
        }
        val iv = ByteArray(ivLen)
        buf.get(iv)
        val payload = ByteArray(buf.remaining())
        buf.get(payload)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.DECRYPT_MODE, getOrCreateKey(), GCMParameterSpec(GCM_TAG_BITS, iv))
        return cipher.doFinal(payload)
    }

    companion object {
        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val DEFAULT_KEY_ALIAS = "vision_assistant_face_store_v1"
        private const val TRANSFORMATION = "AES/GCM/NoPadding"
        private const val GCM_TAG_BITS = 128
    }
}

data class FaceStoreLoadStatus(
    val migratedLegacy: Boolean = false,
    val corruptedReset: Boolean = false,
    val modelMismatchDetected: Boolean = false
)

/**
 * Atomic, encrypted on-device storage for face embeddings (never stores photos).
 * Uses a pure-Kotlin JSON codec so both Android runtime and JVM unit tests work identically.
 */
class FaceStore(
    private val encryptedFile: File,
    private val legacyJsonFile: File?,
    private val cipher: FaceCipher,
    private val currentModelName: String,
    private val currentEmbeddingDim: Int,
    private val maxSamplesPerPerson: Int = FaceSettings.REG_MAX_SAMPLES_PER_PERSON
) {
    private val records = LinkedHashMap<String, PersonRecord>()

    @Volatile
    var lastLoadStatus: FaceStoreLoadStatus = FaceStoreLoadStatus()
        private set

    init {
        loadOrMigrate()
    }

    @Synchronized
    fun names(): List<String> = records.keys.toList()

    @Synchronized
    fun people(): List<PersonRecord> = records.values.toList()

    @Synchronized
    fun exists(name: String): Boolean =
        records.keys.any { it.equals(name.trim(), ignoreCase = true) }

    @Synchronized
    fun findKey(name: String): String? =
        records.keys.firstOrNull { it.equals(name.trim(), ignoreCase = true) }

    @Synchronized
    fun saveNewOrReplace(name: String, newSamples: List<FaceSample>): PersonRecord {
        val trimmed = name.trim()
        val existingKey = findKey(trimmed) ?: trimmed
        val capped = newSamples
            .sortedByDescending { it.quality }
            .take(maxSamplesPerPerson)
        val prototype = FaceMatcher.computePrototype(capped)
        val record = PersonRecord(
            name = existingKey,
            modelName = currentModelName,
            embeddingDim = currentEmbeddingDim,
            samples = capped,
            prototype = prototype
        )
        records[existingKey] = record
        persistAtomically()
        return record
    }

    /**
     * Adds samples to an existing person, keeping at most [maxSamplesPerPerson] and
     * replacing the lowest-quality samples rather than the oldest (R9).
     */
    @Synchronized
    fun addSamples(name: String, newSamples: List<FaceSample>): PersonRecord {
        val key = findKey(name) ?: return saveNewOrReplace(name, newSamples)
        val prev = records[key]
        val compatiblePrev = if (prev != null &&
            prev.modelName == currentModelName &&
            prev.embeddingDim == currentEmbeddingDim
        ) {
            prev.samples
        } else {
            emptyList()
        }
        val merged = (compatiblePrev + newSamples)
            .sortedByDescending { it.quality }
            .take(maxSamplesPerPerson)
        val prototype = FaceMatcher.computePrototype(merged)
        val updated = PersonRecord(
            name = key,
            modelName = currentModelName,
            embeddingDim = currentEmbeddingDim,
            samples = merged,
            prototype = prototype
        )
        records[key] = updated
        persistAtomically()
        return updated
    }

    @Synchronized
    fun delete(name: String): Boolean {
        val key = findKey(name) ?: return false
        records.remove(key)
        persistAtomically()
        return true
    }

    @Synchronized
    fun deleteAll(): Int {
        val count = records.size
        records.clear()
        persistAtomically()
        return count
    }

    @Synchronized
    private fun loadOrMigrate() {
        records.clear()
        var migrated = false
        var corrupted = false
        var mismatch = false

        if (encryptedFile.exists()) {
            try {
                val encryptedBytes = encryptedFile.readBytes()
                val plainJson = String(cipher.decrypt(encryptedBytes), Charsets.UTF_8)
                mismatch = parseV2Json(plainJson)
            } catch (_: Exception) {
                records.clear()
                corrupted = true
                encryptedFile.delete()
            }
        } else if (legacyJsonFile != null && legacyJsonFile.exists()) {
            try {
                val legacyText = legacyJsonFile.readText(Charsets.UTF_8)
                mismatch = migrateLegacyJson(legacyText)
                persistAtomically()
                legacyJsonFile.delete()
                migrated = true
            } catch (_: Exception) {
                records.clear()
                corrupted = true
            }
        }

        lastLoadStatus = FaceStoreLoadStatus(
            migratedLegacy = migrated,
            corruptedReset = corrupted,
            modelMismatchDetected = mismatch
        )
    }

    @Suppress("UNCHECKED_CAST")
    private fun parseV2Json(raw: String): Boolean {
        val root = MiniJson.parseObject(raw)
        val peopleObj = root["people"] as? Map<String, Any?> ?: throw IllegalArgumentException("Missing people map")
        var mismatch = false

        for ((key, value) in peopleObj) {
            val obj = value as? Map<String, Any?> ?: throw IllegalArgumentException("Invalid person entry")
            val modelName = obj["modelName"] as? String ?: ""
            val dim = (obj["embeddingDim"] as? Number)?.toInt() ?: -1
            if (modelName != currentModelName || (currentEmbeddingDim > 0 && dim != currentEmbeddingDim)) {
                mismatch = true
                continue
            }
            val samplesRaw = obj["samples"] as? List<Any?> ?: throw IllegalArgumentException("Missing samples")
            val samples = ArrayList<FaceSample>(samplesRaw.size)
            for (entry in samplesRaw) {
                val item = entry as? Map<String, Any?> ?: throw IllegalArgumentException("Invalid sample")
                val embList = item["emb"] as? List<Any?> ?: throw IllegalArgumentException("Missing emb")
                val emb = FloatArray(embList.size) { idx -> (embList[idx] as Number).toFloat() }
                if (currentEmbeddingDim > 0 && emb.size != currentEmbeddingDim) {
                    mismatch = true
                    continue
                }
                val quality = (item["quality"] as? Number)?.toFloat() ?: 0.5f
                samples.add(FaceSample(FaceMatcher.l2Normalize(emb), quality))
            }
            if (samples.isEmpty()) continue
            val protoList = obj["prototype"] as? List<Any?>
            val prototype = if (protoList != null && protoList.size == samples[0].embedding.size) {
                FaceMatcher.l2Normalize(FloatArray(protoList.size) { idx -> (protoList[idx] as Number).toFloat() })
            } else {
                FaceMatcher.computePrototype(samples)
            }
            records[key] = PersonRecord(
                name = key,
                modelName = modelName,
                embeddingDim = dim,
                samples = samples,
                prototype = prototype
            )
        }
        return mismatch
    }

    @Suppress("UNCHECKED_CAST")
    private fun migrateLegacyJson(raw: String): Boolean {
        val root = MiniJson.parseObject(raw)
        var mismatch = false
        for ((key, value) in root) {
            val arr = value as? List<Any?> ?: throw IllegalArgumentException("Invalid legacy entry")
            val samples = ArrayList<FaceSample>(arr.size)
            for (entry in arr) {
                val embList = entry as? List<Any?> ?: throw IllegalArgumentException("Invalid legacy emb")
                val emb = FloatArray(embList.size) { idx -> (embList[idx] as Number).toFloat() }
                if (currentEmbeddingDim > 0 && emb.size != currentEmbeddingDim) {
                    mismatch = true
                    continue
                }
                samples.add(FaceSample(FaceMatcher.l2Normalize(emb), 0.5f))
            }
            if (samples.isEmpty()) continue
            val capped = samples.take(maxSamplesPerPerson)
            records[key] = PersonRecord(
                name = key,
                modelName = currentModelName,
                embeddingDim = capped[0].embedding.size,
                samples = capped,
                prototype = FaceMatcher.computePrototype(capped)
            )
        }
        return mismatch
    }

    private fun serializeV2Json(): String {
        val sb = StringBuilder(4096)
        sb.append('{')
        sb.append("\"version\":").append(STORE_VERSION).append(',')
        sb.append("\"modelName\":").append(MiniJson.quote(currentModelName)).append(',')
        sb.append("\"embeddingDim\":").append(currentEmbeddingDim).append(',')
        sb.append("\"people\":{")
        var firstPerson = true
        for ((name, rec) in records) {
            if (!firstPerson) sb.append(',')
            firstPerson = false
            sb.append(MiniJson.quote(name)).append(":{")
            sb.append("\"modelName\":").append(MiniJson.quote(rec.modelName)).append(',')
            sb.append("\"embeddingDim\":").append(rec.embeddingDim).append(',')
            sb.append("\"prototype\":")
            appendFloatArray(sb, rec.prototype)
            sb.append(",\"samples\":[")
            rec.samples.forEachIndexed { idx, s ->
                if (idx > 0) sb.append(',')
                sb.append("{\"quality\":").append(s.quality).append(",\"emb\":")
                appendFloatArray(sb, s.embedding)
                sb.append('}')
            }
            sb.append("]}")
        }
        sb.append("}}")
        return sb.toString()
    }

    private fun appendFloatArray(sb: StringBuilder, arr: FloatArray) {
        sb.append('[')
        for (i in arr.indices) {
            if (i > 0) sb.append(',')
            sb.append(arr[i])
        }
        sb.append(']')
    }

    private fun persistAtomically() {
        val parent = encryptedFile.parentFile
        if (parent != null && !parent.exists()) parent.mkdirs()

        val payload = cipher.encrypt(serializeV2Json().toByteArray(Charsets.UTF_8))
        val tmp = File(parent, "${encryptedFile.name}.tmp")
        FileOutputStream(tmp).use { fos ->
            fos.write(payload)
            fos.flush()
            try {
                fos.fd.sync()
            } catch (_: Exception) {
            }
        }
        try {
            Files.move(
                tmp.toPath(),
                encryptedFile.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE
            )
        } catch (_: Exception) {
            if (encryptedFile.exists()) encryptedFile.delete()
            if (!tmp.renameTo(encryptedFile)) {
                tmp.copyTo(encryptedFile, overwrite = true)
                tmp.delete()
            }
        }
    }

    companion object {
        const val STORE_VERSION = 2
        const val ENCRYPTED_FILENAME = "faces.enc"
        const val LEGACY_FILENAME = "faces.json"
    }
}

private object MiniJson {
    fun quote(s: String): String {
        val sb = StringBuilder(s.length + 2)
        sb.append('"')
        for (ch in s) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch < ' ') {
                    sb.append("\\u").append(ch.code.toString(16).padStart(4, '0'))
                } else {
                    sb.append(ch)
                }
            }
        }
        sb.append('"')
        return sb.toString()
    }

    @Suppress("UNCHECKED_CAST")
    fun parseObject(src: String): Map<String, Any?> {
        val parser = Parser(src)
        val result = parser.readValue() as? Map<String, Any?>
            ?: throw IllegalArgumentException("Expected JSON object")
        parser.skipWhitespace()
        if (!parser.atEnd()) throw IllegalArgumentException("Trailing JSON content")
        return result
    }

    private class Parser(private val s: String) {
        private var pos = 0

        fun atEnd(): Boolean = pos >= s.length

        fun skipWhitespace() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }

        fun readValue(): Any? {
            skipWhitespace()
            if (pos >= s.length) throw IllegalArgumentException("Unexpected end of JSON")
            return when (val ch = s[pos]) {
                '{' -> readObject()
                '[' -> readArray()
                '"' -> readString()
                't', 'f' -> readBoolean()
                'n' -> readNull()
                '-', in '0'..'9' -> readNumber()
                else -> throw IllegalArgumentException("Unexpected JSON char '$ch' at $pos")
            }
        }

        private fun readObject(): Map<String, Any?> {
            expect('{')
            val map = LinkedHashMap<String, Any?>()
            skipWhitespace()
            if (peek('}')) {
                pos++
                return map
            }
            while (true) {
                skipWhitespace()
                val key = readString()
                skipWhitespace()
                expect(':')
                val value = readValue()
                map[key] = value
                skipWhitespace()
                if (peek('}')) {
                    pos++
                    return map
                }
                expect(',')
            }
        }

        private fun readArray(): List<Any?> {
            expect('[')
            val list = ArrayList<Any?>()
            skipWhitespace()
            if (peek(']')) {
                pos++
                return list
            }
            while (true) {
                list.add(readValue())
                skipWhitespace()
                if (peek(']')) {
                    pos++
                    return list
                }
                expect(',')
            }
        }

        private fun readString(): String {
            expect('"')
            val sb = StringBuilder()
            while (pos < s.length) {
                val ch = s[pos++]
                when (ch) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        if (pos >= s.length) throw IllegalArgumentException("Unterminated escape")
                        when (val esc = s[pos++]) {
                            '"', '\\', '/' -> sb.append(esc)
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (pos + 4 > s.length) throw IllegalArgumentException("Bad unicode escape")
                                val code = s.substring(pos, pos + 4).toInt(16)
                                sb.append(code.toChar())
                                pos += 4
                            }
                            else -> throw IllegalArgumentException("Bad escape \\$esc")
                        }
                    }
                    else -> sb.append(ch)
                }
            }
            throw IllegalArgumentException("Unterminated string")
        }

        private fun readBoolean(): Boolean {
            return if (s.startsWith("true", pos)) {
                pos += 4
                true
            } else if (s.startsWith("false", pos)) {
                pos += 5
                false
            } else {
                throw IllegalArgumentException("Invalid boolean at $pos")
            }
        }

        private fun readNull(): Any? {
            if (!s.startsWith("null", pos)) throw IllegalArgumentException("Invalid null at $pos")
            pos += 4
            return null
        }

        private fun readNumber(): Double {
            val start = pos
            while (pos < s.length && s[pos] in "0123456789+-.eE") pos++
            return s.substring(start, pos).toDouble()
        }

        private fun peek(expected: Char): Boolean = pos < s.length && s[pos] == expected

        private fun expect(expected: Char) {
            if (pos >= s.length || s[pos] != expected) {
                throw IllegalArgumentException("Expected '$expected' at $pos")
            }
            pos++
        }
    }
}
