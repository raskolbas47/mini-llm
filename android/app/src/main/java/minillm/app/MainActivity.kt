package minillm.app

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.os.Bundle
import android.os.SystemClock
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import minillm.core.BpeTokenizer
import minillm.core.GenerationSettings
import minillm.core.Generator
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val cancelled = AtomicBoolean(false)
    private var session: OrtSession? = null
    private var generator: Generator? = null
    private lateinit var speaker: Speaker

    private lateinit var prompt: EditText
    private lateinit var generate: Button
    private lateinit var stop: Button
    private lateinit var speak: CheckBox
    private lateinit var temperature: SeekBar
    private lateinit var temperatureLabel: TextView
    private lateinit var status: TextView
    private lateinit var output: TextView
    private lateinit var scroll: ScrollView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        prompt = findViewById(R.id.prompt)
        generate = findViewById(R.id.generate)
        stop = findViewById(R.id.stop)
        speak = findViewById(R.id.speak)
        temperature = findViewById(R.id.temperature)
        temperatureLabel = findViewById(R.id.temperature_label)
        status = findViewById(R.id.status)
        output = findViewById(R.id.output)
        scroll = findViewById(R.id.scroll)

        speaker = Speaker(this) { msg -> runOnUiThread { status.text = msg } }
        showTemperature()
        temperature.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar, p: Int, fromUser: Boolean) = showTemperature()
            override fun onStartTrackingTouch(s: SeekBar) {}
            override fun onStopTrackingTouch(s: SeekBar) {}
        })
        generate.setOnClickListener { startGeneration() }
        stop.setOnClickListener {
            cancelled.set(true)
            speaker.stop()
        }
        speak.setOnCheckedChangeListener { _, on -> if (!on) speaker.stop() }

        worker.execute { loadModel() }
    }

    private fun showTemperature() {
        temperatureLabel.text = "Температура: %.2f".format(temperature.progress / 100f)
    }

    private fun loadModel() {
        try {
            val start = SystemClock.elapsedRealtime()
            val tokenizer = BpeTokenizer.load(assets.open("vocab.txt"), assets.open("merges.txt"))
            val env = OrtEnvironment.getEnvironment()
            val options = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
            }
            val s = env.createSession(modelFile().path, options)
            session = s
            generator = Generator(env, s, tokenizer)
            val ms = SystemClock.elapsedRealtime() - start
            runOnUiThread {
                status.text = "${getString(R.string.ready)} (${ms} мс)"
                generate.isEnabled = true
            }
        } catch (e: Throwable) {
            runOnUiThread { status.text = "Ошибка загрузки модели: ${e.message}" }
        }
    }

    /** ONNX Runtime wants a file path; copy the model out of the APK once per install/update. */
    private fun modelFile(): File {
        val file = File(filesDir, "model.onnx")
        val size = assets.openFd("model.onnx").use { it.length }
        val installed = packageManager.getPackageInfo(packageName, 0).lastUpdateTime
        if (file.length() != size || file.lastModified() < installed) {
            runOnUiThread { status.text = "Распаковка модели…" }
            val tmp = File(filesDir, "model.onnx.tmp")
            assets.open("model.onnx").use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
            tmp.renameTo(file)
        }
        return file
    }

    private fun startGeneration() {
        val gen = generator ?: return
        val text = prompt.text.toString().trim()
        if (text.isEmpty()) return
        val settings = GenerationSettings(temperature = temperature.progress / 100f)
        val speaking = speak.isChecked
        cancelled.set(false)
        speaker.stop()
        output.text = ""
        generate.isEnabled = false
        stop.isEnabled = true
        status.text = "Генерация…"
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        worker.execute {
            val start = SystemClock.elapsedRealtime()
            val result = runCatching {
                gen.generate(text, settings, cancelled::get) { piece ->
                    runOnUiThread {
                        output.append(piece)
                        scroll.post { scroll.fullScroll(ScrollView.FOCUS_DOWN) }
                        if (speaking && speak.isChecked) speaker.feed(piece)
                    }
                }
            }
            val seconds = (SystemClock.elapsedRealtime() - start) / 1000f
            runOnUiThread {
                if (speaking && speak.isChecked && !cancelled.get()) speaker.finish()
                status.text = result.fold(
                    { "Готово: %d символов за %.1f с".format(it.length - text.length, seconds) },
                    { "Ошибка: ${it.message}" },
                )
                generate.isEnabled = true
                stop.isEnabled = false
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    override fun onDestroy() {
        cancelled.set(true)
        speaker.shutdown()
        worker.execute { session?.close() }
        worker.shutdown()
        super.onDestroy()
    }
}
