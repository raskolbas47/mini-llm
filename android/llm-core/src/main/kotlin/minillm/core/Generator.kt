package minillm.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.random.Random

/** Same knobs and defaults as generate.py. */
data class GenerationSettings(
    val maxNewTokens: Int = 300,
    val temperature: Float = 0.3f,
    val topK: Int = 20,
    val topP: Float = 0.9f,
    val repetitionPenalty: Float = 1.2f,
    val seed: Long? = null,
)

/**
 * Runs model.onnx from export_onnx.py: feeds the prompt once, then one token per step with the
 * key/value cache the model returns. When the cache reaches the model's 512-token context it is
 * rebuilt from the most recent [RESTART_KEEP] tokens.
 */
class Generator(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val tokenizer: BpeTokenizer,
) {
    /**
     * Streams the prompt and the continuation through [onText] and returns the whole text.
     * [cancelled] is polled before every token.
     */
    fun generate(
        prompt: String,
        settings: GenerationSettings = GenerationSettings(),
        cancelled: () -> Boolean = { false },
        onText: (String) -> Unit = {},
    ): String {
        val rng = settings.seed?.let { Random(it) } ?: Random.Default
        val ids = ArrayList<Int>()
        ids.add(tokenizer.bosId)
        tokenizer.encode(prompt).forEach { ids.add(it) }
        val text = StringBuilder()
        val decoder = tokenizer.StreamDecoder()
        fun emit(id: Int) {
            val s = decoder.step(id)
            if (s.isNotEmpty()) { text.append(s); onText(s) }
        }
        ids.forEach(::emit)

        val emptyShape = longArrayOf(LAYERS.toLong(), HEADS.toLong(), 0, HEAD_DIM.toLong())
        val empty = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape)
        var cache: OrtSession.Result? = null
        var cached = 0
        var feed: List<Int> = ids.takeLast(MAX_SEQ)
        try {
            for (step in 0 until settings.maxNewTokens) {
                if (cancelled()) break
                if (cached + feed.size > MAX_SEQ) {
                    cache?.close(); cache = null; cached = 0
                    feed = ids.takeLast(RESTART_KEEP)
                }
                val input = OnnxTensor.createTensor(
                    env, LongBuffer.wrap(LongArray(feed.size) { feed[it].toLong() }), longArrayOf(1, feed.size.toLong())
                )
                val pastK = cache?.get(1) as OnnxTensor? ?: empty
                val pastV = cache?.get(2) as OnnxTensor? ?: empty
                val result = input.use {
                    session.run(mapOf("input_ids" to input, "past_k" to pastK, "past_v" to pastV))
                }
                cache?.close()
                cache = result
                cached += feed.size

                val fb = (result.get(0) as OnnxTensor).floatBuffer
                val logits = FloatArray(fb.remaining()).also { fb.get(it) }
                val token = sample(logits, ids, settings, rng)
                if (token == tokenizer.eosId) break
                ids.add(token)
                emit(token)
                feed = listOf(token)
            }
        } finally {
            cache?.close()
            empty.close()
        }
        decoder.flush().takeIf { it.isNotEmpty() }?.let { text.append(it); onText(it) }
        return text.toString()
    }

    /** Port of the sampling in generate.py: repetition penalty, blocked specials, temperature, top-k, top-p. */
    private fun sample(logits: FloatArray, ids: List<Int>, s: GenerationSettings, rng: Random): Int {
        val seen = HashSet<Int>()
        for (i in maxOf(0, ids.size - MAX_SEQ) until ids.size) seen.add(ids[i])
        for (t in seen) {
            val v = logits[t]
            logits[t] = if (v < 0) v * s.repetitionPenalty else v / s.repetitionPenalty
        }
        for (t in intArrayOf(tokenizer.padId, tokenizer.unkId, tokenizer.bosId)) logits[t] = Float.NEGATIVE_INFINITY

        if (s.temperature <= 0f) return logits.indices.maxBy { logits[it] }

        val order = logits.indices.sortedByDescending { logits[it] }
        val k = if (s.topK > 0) minOf(s.topK, order.size) else order.size
        val top = order.subList(0, k)
        val maxLogit = logits[top[0]]
        val probs = DoubleArray(k) { exp(((logits[top[it]] - maxLogit) / s.temperature).toDouble()) }
        val total = probs.sum()
        for (i in probs.indices) probs[i] /= total

        // Keep tokens until the cumulative probability passes top_p (the crossing token is kept).
        var keep = k
        if (s.topP < 1f) {
            var cumulative = 0.0
            for (i in 0 until k) {
                if (cumulative > s.topP) { keep = i; break }
                cumulative += probs[i]
            }
        }
        val kept = probs.copyOf(keep)
        var r = rng.nextDouble() * kept.sum()
        for (i in 0 until keep) {
            r -= kept[i]
            if (r <= 0) return top[i]
        }
        return top[keep - 1]
    }

    companion object {
        const val LAYERS = 12
        const val HEADS = 16
        const val HEAD_DIM = 32
        const val MAX_SEQ = 512
        const val RESTART_KEEP = 256
    }
}
