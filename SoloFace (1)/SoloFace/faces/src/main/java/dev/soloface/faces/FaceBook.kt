package dev.soloface.faces

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.AtomicFile
import java.io.File
import java.security.KeyStore
import javax.crypto.*
import javax.crypto.spec.GCMParameterSpec
import org.json.*

internal class FaceBook(context: Context) {
    private val file = AtomicFile(File(context.noBackupFilesDir,"faces.v1"))
    private val key by lazy {
        val alias = "soloface.v1"
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        ks.getKey(alias,null) as? SecretKey ?: KeyGenerator.getInstance("AES","AndroidKeyStore").run {
            init(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes("GCM").setEncryptionPaddings("NoPadding").build())
            generateKey()
        }
    }

    fun load(): MutableMap<String,List<FloatArray>> {
        val data = linkedMapOf<String,List<FloatArray>>()
        val bytes = try { file.readFully() } catch (_: java.io.FileNotFoundException) { return data }
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE,key,GCMParameterSpec(128,bytes,0,12))
        val json = JSONObject(String(cipher.doFinal(bytes,12,bytes.size-12), Charsets.UTF_8))
        for (name in json.keys()) {
            val samples = json.getJSONArray(name)
            data[name] = List(samples.length()) { index ->
                val row = samples.getJSONArray(index)
                require(row.length()==192)
                FloatArray(192) { row.getDouble(it).toFloat() }
            }
        }
        return data
    }

    fun save(data: Map<String,List<FloatArray>>) {
        val json = JSONObject()
        data.forEach { (name, samples) ->
            val rows = JSONArray()
            samples.forEach { vector ->
                val row = JSONArray()
                vector.forEach { row.put(it.toDouble()) }
                rows.put(row)
            }
            json.put(name,rows)
        }
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE,key)
        require(cipher.iv.size==12)
        val bytes = cipher.iv + cipher.doFinal(json.toString().toByteArray())
        val out = file.startWrite()
        try {
            out.write(bytes)
            file.finishWrite(out)
        } catch (e: Exception) {
            file.failWrite(out)
            throw e
        }
    }
}
