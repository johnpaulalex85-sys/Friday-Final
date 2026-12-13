# Stair detection add-on: integration steps

Untested code. Adjust names to match your project.

## 1. Make the assets (run once on PC or Colab)
    pip install torch transformers onnx onnxruntime
    python tools/export_clip_for_android.py
Copy the 3 output files into `app/src/main/assets/`:
- clip_image_encoder.onnx
- clip_text_embeds.bin
- clip_scene_labels.txt

## 2. build.gradle(.kts)
    android {
        androidResources {
            noCompress += listOf("onnx", "bin", "tflite")
        }
    }
    dependencies {
        implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.1")
        // only if you also use the optional stairs.tflite model:
        implementation("org.tensorflow:tensorflow-lite:2.14.0")
    }

## 3. Copy the Kotlin files
Put everything from `android/` into your source folder, and change the
`package com.visionassistant.stairs` line to your own package:
- ClipSceneClassifier.kt (pretrained CLIP scene check, up/down/no stairs)
- StairFusion.kt (combines YOLO-World + CLIP, 3-of-5 frame confirmation)
- StairsDetector.kt (OPTIONAL: only if you train your own stairs.tflite)

## 4. Change your analyzer
    private val clip = ClipSceneClassifier.create(context)
    private val stairFusion = StairFusion()
    private var frameCount = 0
    private var lastClip: ClipResult? = null

    fun onFrame(bitmap: Bitmap) {
        val detections = yoloWorld.detect(bitmap)          // YOUR existing call
        val stairLabels = setOf("stairs", "staircase", "steps", "flight of stairs")
        val yoloStairScore = detections
            .filter { it.label.lowercase() in stairLabels }
            .maxOfOrNull { it.score } ?: 0f

        if (frameCount++ % 3 == 0) lastClip = clip?.classify(bitmap)

        val verdict = stairFusion.update(yoloStairScore, lastClip)
        if (verdict.stairs) hazardEngine.onStairs(verdict)  // or speak verdict.message
    }

    // onDestroy(): clip?.close()

Names to change to match your code: yoloWorld.detect, it.label, it.score,
hazardEngine.onStairs, context.

## 5. Test before trusting
- Run on your up and down stairs photos and on real camera footage.
- Check false alarms on tiles, striped floors, ramps.
- Direction (up/down) comes from CLIP and is the weakest part.
- Rate-limit repeated spoken warnings.

## Optional
- tools/train_stairs_colab.py trains your own stairs.tflite.
- tools/detect_stairs_pretrained.py is a PC test of the same pipeline.
