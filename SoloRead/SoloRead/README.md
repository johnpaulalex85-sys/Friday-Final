# SoloRead
Independent Kotlin Android project for one-shot printed English OCR. The app uses CameraX and Android speech. The ocr library uses bundled ML Kit Latin text recognition 16.0.1. The Gradle build downloads the pretrained model into the app. No separate model weights or training dataset are included. Malayalam script is outside this model's coverage.

## Run
Open SoloRead in Android Studio. Use JDK 17 and Android SDK 34. Sync with internet for build dependencies. Select app and run on Android 8 or later. Install offline English voice data in Android speech settings, then reopen the app. Grant camera permission. In airplane mode, point at a sign and tap Read text. Repeat replays the last successful result. Stop suppresses pending speech. With TalkBack focus the control and double tap. Text is held in memory. No images are saved by this app.

Windows build command from this directory

    gradlew.bat :app:assembleDebug

APK output after a successful build

    app/build/outputs/apk/debug/app-debug.apk

With an Android device connected, run the included printed sample smoke test

    gradlew.bat :ocr:connectedDebugAndroidTest

On macOS or Linux replace gradlew.bat with ./gradlew. The sample checks the OCR engine only. Check actual camera rotation, edge hints, blank pages, long readings, Stop while scanning and offline speech on a phone. Recognition may miss digits or text. Verify important content separately.

## Reuse only the engine
Copy ocr into your Android project. Register include(":ocr") in settings.gradle.kts and implementation(project(":ocr")) in app dependencies. Ensure the Android library plugin is available using the same AGP version as the app. Use google() and mavenCentral(). The module requires no camera or speech service of its own.

    private val reader = dev.soloread.ocr.OfflineReader()

    fun readFrame(frame: android.graphics.Bitmap) {
        val accepted = reader.read(frame, 0) { result ->
            // Deliver result.text and result.hint to your existing speech controller.
        }
        // If accepted is false the reader was busy or closed.
    }

Call from the main thread. Use rotation 0 for upright bitmaps, otherwise supply CameraX rotationDegrees. Keep each bitmap stable until completion. Call reader.close() on the main thread at teardown. Use your host app's alert priority rules before speaking results.
