package minillm.core

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Expected values come from Python (HF tokenizers and onnxruntime) on the same exported files. */
class CoreTest {
    private val assets = File(System.getProperty("assets"))
    private val tokenizer = BpeTokenizer.load(File(assets, "vocab.txt").inputStream(), File(assets, "merges.txt").inputStream())

    @Test
    fun encodeMatchesHuggingFace() {
        val cases = mapOf(
            "Гарри увидел Гермиону" to listOf(1194, 2578, 4529),
            "Привет, мир!  Как дела?\n\n— Хорошо, — сказал Рон. 123 apples's it'll  end " to listOf(
                2470, 356, 310, 15, 2085, 4, 224, 1143, 3014, 34, 202, 202, 424, 6234, 15, 364, 650, 827, 17,
                544, 3454, 542, 3910, 792, 86, 2007, 1771, 10, 1049, 224, 224, 3822, 224
            ),
            "ёжик в тумане… «цитата» 3.14 😀 中文" to listOf(
                4230, 344, 366, 281, 5244, 3881, 500, 428, 346, 318, 1982, 408, 1124, 17, 2684, 224, 176, 257,
                250, 226, 224, 164, 120, 259, 166, 248, 233
            ),
        )
        for ((text, ids) in cases) {
            assertEquals(ids, tokenizer.encode(text).toList(), text)
            assertEquals(text, tokenizer.decode(ids.toIntArray()), "round trip")
        }
    }

    @Test
    fun greedyGenerationMatchesPython() {
        val env = OrtEnvironment.getEnvironment()
        env.createSession(File(assets, "model.onnx").path, OrtSession.SessionOptions()).use { session ->
            val gen = Generator(env, session, tokenizer)
            val prompt = "Гарри увидел Гермиону и"
            val pieces = ArrayList<String>()
            val start = System.nanoTime()
            val text = gen.generate(prompt, GenerationSettings(maxNewTokens = 40, temperature = 0f)) { pieces.add(it) }
            println("greedy: ${(System.nanoTime() - start) / 1e6 / 40} ms/token")
            // generate.py: generate_text(model, tok, prompt, 40, 0.0) on the PyTorch weights.
            val expected = " Рона, который был в восторге от ярости.\r\n\r\n" +
                "— Я не знаю, — сказал он Рону. — Но я думаю, что это было бы слишком важно для того, чтобы ты"
            assertEquals(prompt + expected, text)
            assertEquals(text, pieces.joinToString(""))

            // Sampling with the app defaults, long enough to roll the 512-token cache over.
            val long = gen.generate("Гарри увидел Гермиону", GenerationSettings(maxNewTokens = 700, seed = 1))
            println(long.take(600))
            assertTrue(long.length > 1500, "long sampled text: ${long.length} chars")
        }
    }
}
