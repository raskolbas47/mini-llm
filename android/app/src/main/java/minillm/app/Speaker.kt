package minillm.app

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale

/**
 * Speaks streamed text with the system TextToSpeech engine in Russian, a sentence at a time,
 * like WindowsSpeechStream in generate.py: speech starts while generation is still running.
 */
class Speaker(context: Context, private val onStatus: (String) -> Unit) {
    private var ready = false
    private val buffer = StringBuilder()
    private var utterance = 0
    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status ->
        if (status != TextToSpeech.SUCCESS) {
            onStatus("Синтез речи недоступен")
            return@TextToSpeech
        }
        ready = true
        when (setRussian()) {
            TextToSpeech.LANG_MISSING_DATA, TextToSpeech.LANG_NOT_SUPPORTED ->
                onStatus("Нет русского голоса: установите его в настройках синтеза речи")
        }
    }

    private fun setRussian(): Int {
        val result = tts.setLanguage(Locale.forLanguageTag("ru-RU"))
        // Prefer an offline voice when the engine has one.
        tts.voices?.filter { it.locale.language == "ru" && !it.isNetworkConnectionRequired }
            ?.maxByOrNull { it.quality }
            ?.let { tts.voice = it }
        return result
    }

    /** Adds generated text; every finished sentence is queued for speaking. */
    fun feed(text: String) {
        buffer.append(text)
        while (true) {
            val m = SENTENCE_END.find(buffer) ?: break
            say(buffer.substring(0, m.range.last + 1))
            buffer.delete(0, m.range.last + 1)
        }
        // A very long sentence without a full stop: speak up to the last space.
        if (buffer.length > 400) {
            val cut = buffer.lastIndexOf(" ").takeIf { it > 0 } ?: buffer.length
            say(buffer.substring(0, cut))
            buffer.delete(0, cut)
        }
    }

    /** Speaks whatever is left, even without a full stop. */
    fun finish() {
        say(buffer.toString())
        buffer.clear()
    }

    fun stop() {
        buffer.clear()
        if (ready) tts.stop()
    }

    fun shutdown() = tts.shutdown()

    private fun say(text: String) {
        val clean = text.trim()
        if (!ready || clean.isEmpty()) return
        tts.speak(clean, TextToSpeech.QUEUE_ADD, null, "u${utterance++}")
    }

    private companion object {
        val SENTENCE_END = Regex("""[.!?…]+["”»)]*\s+""")
    }
}
