# Vision Assistant — User Guide

**Vision Assistant** is an offline, hands-free Android app designed for blind and visually impaired users. Everything runs directly on your phone without requiring internet access.

---

## 1. First-Time Setup

1. Open **Vision Assistant** and allow **Camera**, **Microphone**, and **Notifications** permissions when prompted.
2. *(Recommended for offline voice commands)* Install an offline speech recognition pack on your phone:
   - Open **Settings → Languages / Google App → Voice → Offline speech recognition** and download your language.
3. On first launch, Vision Assistant greets you and reads a short walkthrough of the touch gestures:
   > *"Vision Assistant ready. Long press anywhere to speak a command, or say help."*

---

## 2. Touch Gestures (Whole-Screen Control)

You do **not** need to look for buttons on the screen. The entire screen acts as one touch pad:

| Gesture | Action |
|---|---|
| **Single tap** | Describe what is in front of you |
| **Double tap** | Read printed text (OCR) |
| **Long press** | Listen for a voice command |
| **Swipe right** | Identify faces (*"Who is this?"*) |
| **Swipe left** | Save a new face (*"Remember face"*) |
| **Swipe up or down** | Pause or resume obstacle alerts |
| **Two-finger tap** | Repeat the last spoken message |
| **Three-finger tap** | Hear help and the gesture guide (also exits Practice Mode) |

### Practice Mode
If you want to learn the gestures safely without triggering the camera:
- Say **"practice gestures"** (or tap **Practice** in the sighted-helper menu).
- Touch any gesture on the screen to hear what it does.
- **Three-finger tap** or say **"exit practice"** to return to normal use.

### Using TalkBack
When **TalkBack** touch exploration is active, Vision Assistant switches automatically so TalkBack gestures are not blocked:
- **Double-tap** anywhere on the control surface to **Describe** your surroundings.
- Open the **TalkBack Actions menu** (swipe up/down with one finger or use your TalkBack menu) to select any action: *Describe scene, Read text, Speak a command, Who is this, Remember face, Pause or resume alerts, Repeat last message, Help and gesture guide,* or *Toggle gesture practice*.

---

## 3. Hardware Buttons, Earbuds & Shake

Physical controls work reliably even without looking at the screen:

| Control | Action |
|---|---|
| **Volume Down (1 press)** | Start listening for a voice command |
| **Volume Down (2 quick presses)** | Pause or resume hazard alerts |
| **Volume Up (1 press)** | Describe what is in front of you |
| **Volume Up (2 quick presses)** | Read printed text |
| **Headset / Bluetooth Earbud button (1 press)** | Start listening for a voice command |
| **Headset / Bluetooth Earbud button (2 quick presses)** | Describe what is in front of you |
| **Shake the phone** | Emergency check (immediately describes what is ahead) |

---

## 4. Voice Commands

Long press the screen, press **Volume Down**, or press your **earbud button**, wait for the beep, and speak naturally. You do not need exact wording:

### Scene & Text
- **Describe surroundings**: *"describe"*, *"what do you see"*, *"what's around me"*, *"what is ahead"*, *"look"*
- **Read text**: *"read text"*, *"read"*, *"what does this say"*

### Faces
- **Identify someone**: *"who is this"*, *"is anyone here"*, *"recognize"*
- **Save a face (guided)**: *"remember face"* → point the camera at the person and say their name after the beep
- **Save a face (one step)**: *"remember this face as John"*, *"save face named Priya"*
- **Remove a saved face**: *"forget John"*, *"delete Priya"*
*(Note: Face recognition requires `mobilefacenet.tflite` in the app assets. Saved face data stays locally on your phone.)*

### Alerts, Audio & Speech
- **Pause / resume alerts**: *"pause alerts"*, *"mute"*, *"quiet"*, *"stop alerts"* / *"resume alerts"*, *"unmute"*, *"alerts on"*
- **Repeat last message**: *"repeat"*, *"say again"*, *"what did you say"*
- **Speech speed**: *"speak faster"*, *"speak slower"*, *"normal speed"*

### Flashlight, Continuous Mode & Help
- **Flashlight**: *"flashlight on"*, *"flashlight off"*, *"auto light"*
- **Continuous listening**: *"continuous listening"* or *"always listen"* (automatically listens again after each reply; say *"stop listening"* to turn it off)
- **Practice Mode**: *"practice gestures"* / *"exit practice"*
- **Help**: *"help"*, *"commands"*, *"gestures"*

---

## 5. Audio & Haptic Feedback Guide

Vision Assistant pairs speech with distinct sounds and vibrations:

| Event | Sound | Vibration |
|---|---|---|
| **Gesture / command received** | Short crisp tick | Light tap |
| **Action succeeded** | Rising two-note chime | Short pulse |
| **Error / didn't hear command** | Low double buzz | Double pulse |
| **Obstacle on your Left** | Tone panned to **left** ear | 1 short pulse |
| **Obstacle on your Right** | Tone panned to **right** ear | 2 quick pulses |
| **Obstacle Ahead (close)** | Centered tone | 1 firm pulse |
| **Urgent Stop (Wall / very close ahead)** | High double urgent beep | **3 heavy pulses** |

---

## 6. Smart Framing, Lighting & Safety Warnings

- **Automatic Flashlight**: In low light, Vision Assistant turns on the camera flashlight automatically and announces it. It turns off again in bright areas (unless you manually set *"flashlight on/off"*).
- **Text Framing Guidance**: When reading text, if words touch the edge of the camera view, Vision Assistant tells you which direction to move the phone (for example, *"Text may be cut off on the left. Move the phone slightly left."*).
- **Face Framing Guidance**: While saving a face, it warns you if the person is too far away or near the left/right edge, and says *"Face found. Hold still."* before saving.
- **Tilt & Lens Warnings**: If the phone is tilted steeply toward the floor or ceiling, or if the camera lens is covered, you will hear a gentle reminder.
- **Low Battery Alert**: Warns you out loud if battery drops to **15% or lower** while unplugged.
- **Honest Distance Phrasing**: Distance is estimated from object size in the camera frame rather than a depth sensor, so non-urgent alerts say *"I think there is..."* or *"There may be..."*. Always move carefully and continue using your cane or guide dog alongside the app.

---

## 7. Using with the Screen Off (Pocket / Lanyard Mode)

Vision Assistant runs as a foreground service (`Vision Assistant active` notification):
- You can lock the screen and carry the phone on a lanyard or in a pocket (with the rear camera unobstructed).
- Obstacle alerts, earbud media button commands, shake checks, and notifications continue running in the background.
- Pull down the notification shade to **Pause/Resume alerts** or **Stop** the assistant completely.

---

## 8. For Sighted Helpers

- Tap the small **Buttons** pill in the top-right corner to expand or hide the classic visual button bar (*Speak a command, Read text, Describe, Who is this, Remember face, Alerts, Practice, Help*).
- The top bar displays live object/wall counts, FPS, and active modes (`PRACTICE`, `PAUSED`, `TORCH`).
