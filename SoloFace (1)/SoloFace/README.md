# SoloFace
Standalone Kotlin Android project. Android 8+, JDK 17, SDK 34. No server, account or separate model download in the app. The first build needs internet for Gradle and dependencies.

## Build on Windows
Open the folder containing settings.gradle.kts in Android Studio. Sync, then run in its PowerShell terminal

    .\gradlew.bat :faces:testDebugUnitTest :app:assembleDebug

Install app/build/outputs/apk/debug/app-debug.apk on your test phone. Or select app and press Run in Android Studio. For an optional remote build, put the contents of this folder at the root of a private GitHub repository including .github, then choose Actions → Build SoloFace → Run workflow. Download and extract SoloFace-debug after success. Each fresh CI runner may use a different debug signing key. Uninstalling to change keys erases local profiles.

## First use
1. Install an offline English TTS voice in Android settings. Allow camera access. Switch lens selects front or rear where available.
2. Ask permission. Centre one person in even light. Tap Register, enter a unique name and tap Save face while the face is visible. Repeat with the same name for up to five recent samples. Use People to remove a mistaken profile.
3. Tap Identify face for a single capture. Repeat speaks the last result. TalkBack users can focus controls and double tap. Name entry uses the keyboard.
4. Try airplane mode after installation. Check a known person, someone unregistered, no face, two people, both lenses, app restart and profile deletion. Verify results with the people involved.

## Engine
The faces Android library includes the MobileFaceNet model from your Vision Assistant project. Verify model redistribution rights before publishing. Bundled ML Kit detects faces. The engine crops and normalizes RGB pixels, runs the pretrained 112 × 112 model and compares unit-length 192-value vectors by cosine similarity. The initial 0.70 threshold and 0.08 separation from the runner-up are uncalibrated. Unit tests cover selection logic only. Evaluate with held-out real photos before relying on matches. It can confuse people and accept photos. No liveness detection. Never use for authentication or access control.

To reuse, copy faces, include(":faces") in settings.gradle.kts, enable the Android library plugin and add implementation(project(":faces")) in the app. Keep only one copy of mobilefacenet.tflite in merged assets. Create dev.soloface.faces.FaceEngine(applicationContext) on one background thread. Call scan(uprightBitmap, "Name") to register, scan(uprightBitmap) to identify, names() to list, delete(name) to remove and close() on shutdown. These calls block. Do not call them from the main thread.

Names and templates stay in an AES-GCM encrypted no-backup file with a key from Android Keystore. No photo files are saved. Profiles are separate from Vision Assistant. Clearing app storage erases them. Spoken results can be overheard.
