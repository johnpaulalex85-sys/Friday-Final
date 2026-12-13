package com.visionassistant.app

import java.util.Locale

sealed class VoiceIntent {
    data object Describe : VoiceIntent()
    data object ReadText : VoiceIntent()
    data object WhoIsThis : VoiceIntent()
    data object StartRememberFace : VoiceIntent()
    data class RememberFaceAs(val name: String) : VoiceIntent()
    data class ForgetFace(val name: String) : VoiceIntent()
    data object ForgetEveryone : VoiceIntent()
    data object WhoDoYouKnow : VoiceIntent()
    data object EnterFaceMode : VoiceIntent()
    data object EnterTextMode : VoiceIntent()
    data object ExitToWalkingMode : VoiceIntent()
    data object PauseAlerts : VoiceIntent()
    data object ResumeAlerts : VoiceIntent()
    data object RepeatLast : VoiceIntent()
    data object SpeakFaster : VoiceIntent()
    data object SpeakSlower : VoiceIntent()
    data object NormalSpeed : VoiceIntent()
    data object TorchOn : VoiceIntent()
    data object TorchOff : VoiceIntent()
    data object TorchAuto : VoiceIntent()
    data object StartPractice : VoiceIntent()
    data object StopPractice : VoiceIntent()
    data object StartContinuous : VoiceIntent()
    data object StopContinuous : VoiceIntent()
    data object SkipIntro : VoiceIntent()
    data object ShortIntroOff : VoiceIntent()
    data object ShortIntroOn : VoiceIntent()
    data object CheckStairs : VoiceIntent()
    data object CheckCurb : VoiceIntent()
    data object CheckHole : VoiceIntent()
    data object ScanBarcode : VoiceIntent()
    data object IdentifyColour : VoiceIntent()
    data object ReadLabel : VoiceIntent()
    data object IdentifyCurrency : VoiceIntent()
    data object Help : VoiceIntent()
    data object Unknown : VoiceIntent()
}

/**
 * Forgiving voice-command parser supporting natural synonyms for blind users.
 */
object CommandParser {
    private val rememberAsRegex = Regex("(?:remember|save|register|add)\\b.*?\\b(?:as|named|name is|is)\\s+(.+)")
    private val forgetRegex = Regex("(?:forget|delete|remove)\\s+(.+)")

    fun titleCase(s: String): String =
        s.trim().split(Regex("\\s+")).filter { it.isNotBlank() }.joinToString(" ") { w ->
            w.replaceFirstChar { it.uppercase(Locale.ROOT) }
        }

    fun parse(raw: String): VoiceIntent {
        val t = raw.lowercase(Locale.ROOT).trim()
        if (t.isBlank()) return VoiceIntent.Unknown

        if ("forget everyone" in t || "forget all" in t || "delete all faces" in t || "remove all faces" in t) {
            return VoiceIntent.ForgetEveryone
        }

        rememberAsRegex.find(t)?.let {
            val name = titleCase(it.groupValues[1])
            if (name.isNotBlank()) return VoiceIntent.RememberFaceAs(name)
        }
        forgetRegex.find(t)?.let {
            val name = it.groupValues[1].trim()
            if (name.isNotBlank()) return VoiceIntent.ForgetFace(name)
        }

        return when {
            "stop practice" in t || "exit practice" in t || "end practice" in t -> VoiceIntent.StopPractice
            "practice" in t || "learn gesture" in t -> VoiceIntent.StartPractice

            "stop listening" in t || "stop continuous" in t || "cancel listening" in t -> VoiceIntent.StopContinuous
            "always listen" in t || "continuous" in t || "keep listening" in t -> VoiceIntent.StartContinuous

            "skip intro" in t || "stop intro" in t -> VoiceIntent.SkipIntro
            "short intro off" in t || ("short intro" in t && ("off" in t || "disable" in t)) -> VoiceIntent.ShortIntroOff
            "short intro on" in t || ("short intro" in t && ("on" in t || "enable" in t)) -> VoiceIntent.ShortIntroOn

            "pause" in t || "mute" in t || "quiet" in t || "silence" in t ||
                ("stop" in t && "alert" in t) -> VoiceIntent.PauseAlerts

            "walking mode" in t || "exit mode" in t || "exit text" in t || "exit face" in t ||
                "stop reading" in t || "stop text" in t || "stop face" in t ||
                t == "exit" || t == "done" || t == "stop" -> VoiceIntent.ExitToWalkingMode
            "face mode" in t || "face recognition" in t -> VoiceIntent.EnterFaceMode
            "text mode" in t -> VoiceIntent.EnterTextMode

            "remember" in t && "face" in t -> VoiceIntent.StartRememberFace
            "save face" in t || "register face" in t -> VoiceIntent.StartRememberFace

            "who do you know" in t || "list faces" in t || "saved faces" in t -> VoiceIntent.WhoDoYouKnow

            "currency" in t || "what note" in t || "how much is this note" in t || "rupee" in t -> VoiceIntent.IdentifyCurrency
            "colour" in t || "color" in t -> VoiceIntent.IdentifyColour
            "barcode" in t || "qr" in t || "read code" in t || "scan code" in t -> VoiceIntent.ScanBarcode
            "label" in t || "medicine" in t || "package" in t || "expiry" in t -> VoiceIntent.ReadLabel

            "read" in t || "text" in t || "what does this say" in t || "ocr" in t -> VoiceIntent.ReadText

            "stair" in t || "any steps" in t || "is there a step" in t -> VoiceIntent.CheckStairs
            "kerb" in t || "curb" in t -> VoiceIntent.CheckCurb
            "pothole" in t || "hole" in t -> VoiceIntent.CheckHole

            "describe" in t || "around" in t || "what do you see" in t || "surround" in t ||
                "front of me" in t || "what is ahead" in t || "what's ahead" in t || "look" in t -> VoiceIntent.Describe

            "who" in t || "recogni" in t || "anyone here" in t || "anybody here" in t -> VoiceIntent.WhoIsThis

            "repeat" in t || "say again" in t || "what did you say" in t || t == "again" -> VoiceIntent.RepeatLast

            "faster" in t || "speed up" in t -> VoiceIntent.SpeakFaster
            "slower" in t || "slow down" in t -> VoiceIntent.SpeakSlower
            "normal speed" in t || "reset speed" in t -> VoiceIntent.NormalSpeed

            "auto light" in t || "auto torch" in t || "auto flash" in t -> VoiceIntent.TorchAuto
            ("light" in t || "torch" in t || "flash" in t) && ("off" in t || "disable" in t) -> VoiceIntent.TorchOff
            ("light" in t || "torch" in t || "flash" in t) && ("on" in t || "enable" in t || "turn" in t) -> VoiceIntent.TorchOn

            "resume" in t || "unmute" in t || ("start" in t && "alert" in t) ||
                "alerts on" in t -> VoiceIntent.ResumeAlerts

            "help" in t || "command" in t || "gesture" in t || "how do i" in t -> VoiceIntent.Help
            else -> VoiceIntent.Unknown
        }
    }
}
