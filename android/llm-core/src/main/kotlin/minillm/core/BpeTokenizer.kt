package minillm.core

import java.io.BufferedReader
import java.io.InputStream
import java.util.regex.Pattern

/**
 * Byte-level BPE, the same algorithm as the Hugging Face `ByteLevel` pre-tokenizer + `BPE` model
 * used by book-tokenizer.json. Files come from export_onnx.py:
 *   vocab.txt  - one token per line, line index = token id
 *   merges.txt - "left right" per line, ordered by merge priority
 */
class BpeTokenizer(private val vocab: List<String>, merges: List<String>) {
    private val tokenToId = HashMap<String, Int>(vocab.size * 2).apply {
        vocab.forEachIndexed { i, t -> put(t, i) }
    }
    private val mergeRank = HashMap<String, Int>(merges.size * 2).apply {
        merges.forEachIndexed { i, m -> put(m, i) }
    }
    private val cache = HashMap<String, List<String>>()

    val unkId = id("[UNK]")
    val bosId = id("[BOS]")
    val eosId = id("[EOS]")
    val padId = id("[PAD]")
    val vocabSize get() = vocab.size
    private val specialIds = setOf(unkId, bosId, eosId, padId)

    fun id(token: String): Int = tokenToId[token] ?: error("token $token is missing from the vocabulary")

    fun encode(text: String): IntArray {
        val out = ArrayList<Int>()
        val m = PRE_TOKENIZE.matcher(text)
        while (m.find()) {
            val bytes = m.group().toByteArray(Charsets.UTF_8)
            val word = String(CharArray(bytes.size) { BYTE_TO_CHAR[bytes[it].toInt() and 0xff] })
            for (piece in bpe(word)) out.add(tokenToId[piece] ?: unkId)
        }
        return out.toIntArray()
    }

    private fun bpe(word: String): List<String> {
        cache[word]?.let { return it }
        var parts: List<String> = word.map { it.toString() }
        while (parts.size > 1) {
            var best = -1
            var bestRank = Int.MAX_VALUE
            for (i in 0 until parts.size - 1) {
                val r = mergeRank[parts[i] + " " + parts[i + 1]] ?: continue
                if (r < bestRank) { bestRank = r; best = i }
            }
            if (best < 0) break
            val a = parts[best]
            val b = parts[best + 1]
            val merged = ArrayList<String>(parts.size)
            var i = 0
            while (i < parts.size) {
                if (i < parts.size - 1 && parts[i] == a && parts[i + 1] == b) {
                    merged.add(a + b); i += 2
                } else {
                    merged.add(parts[i]); i++
                }
            }
            parts = merged
        }
        if (cache.size < 50_000) cache[word] = parts
        return parts
    }

    fun decode(ids: IntArray): String {
        val d = StreamDecoder()
        return buildString { ids.forEach { append(d.step(it)) } ; append(d.flush()) }
    }

    /** Turns tokens into text one at a time, holding back bytes of a UTF-8 character split across tokens. */
    inner class StreamDecoder {
        private var buf = ByteArray(64)
        private var len = 0

        fun step(id: Int): String {
            if (id in specialIds || id !in vocab.indices) return ""
            for (c in vocab[id]) {
                if (len == buf.size) buf = buf.copyOf(buf.size * 2)
                buf[len++] = (CHAR_TO_BYTE[c.code] ?: return "").toByte()
            }
            val n = completePrefix()
            if (n == 0) return ""
            val s = String(buf, 0, n, Charsets.UTF_8)
            System.arraycopy(buf, n, buf, 0, len - n)
            len -= n
            return s
        }

        fun flush(): String = String(buf, 0, len, Charsets.UTF_8).also { len = 0 }

        /** Length of the buffer without a trailing, still incomplete UTF-8 sequence. */
        private fun completePrefix(): Int {
            var i = len - 1
            var cont = 0
            while (i >= 0 && cont < 3 && (buf[i].toInt() and 0xC0) == 0x80) { i--; cont++ }
            if (i < 0) return len
            val lead = buf[i].toInt() and 0xff
            val need = when {
                lead >= 0xF0 -> 4
                lead >= 0xE0 -> 3
                lead >= 0xC0 -> 2
                else -> 1
            }
            return if (cont + 1 < need) i else len
        }
    }

    companion object {
        // GPT-2 / HF ByteLevel split. \s is spelled out as Unicode White_Space so it behaves the same
        // on the desktop JVM and on Android's ICU regex engine.
        private const val WS = "\\t\\n\\x0B\\f\\r\\u0085\\p{Z}"
        private val PRE_TOKENIZE: Pattern = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^$WS\\p{L}\\p{N}]+|[$WS]+(?![^$WS])|[$WS]+"
        )

        /** GPT-2 bytes_to_unicode: every byte gets a printable character. */
        private val BYTE_TO_CHAR = CharArray(256)
        private val CHAR_TO_BYTE = HashMap<Int, Int>()

        init {
            val printable = (('!'.code..'~'.code) + ('¡'.code..'¬'.code) + ('®'.code..'ÿ'.code)).toSet()
            var extra = 0
            for (b in 0 until 256) {
                val c = if (b in printable) b else 256 + extra++
                BYTE_TO_CHAR[b] = c.toChar()
                CHAR_TO_BYTE[c] = b
            }
        }

        fun load(vocab: InputStream, merges: InputStream): BpeTokenizer =
            BpeTokenizer(readLines(vocab), readLines(merges))

        private fun readLines(s: InputStream): List<String> =
            s.bufferedReader(Charsets.UTF_8).use(BufferedReader::readLines).filter { it.isNotEmpty() }
    }
}
