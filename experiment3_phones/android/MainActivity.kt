package edu.wvu.spambench

// SpamBench: on-device benchmark for the CPE 520 spam models (Experiment 3).
//
// For each model it runs the full pre-tokenized test set and records:
//   F1 / accuracy / precision / recall, checked against the laptop's F1
//   latency per message (median, p95, mean)
//   peak memory (PSS) and memory added by the model
//   energy per 1,000 messages (energy mode only, phone must be unplugged)
//   battery temperature and thermal status before and after
//
// "Run all" repeats every model TRIALS times. Each trial runs the models in a new
// random order, so no model always gets the warmest or coolest phone. Between models
// the app waits until the phone has cooled back down (see Cooldown).
//
// Screen brightness is locked to SCREEN_BRIGHTNESS while the app is open so
// every phone's screen draws comparable power during energy runs.
//
// Results are copied to the phone's Downloads/SpamBench/ folder after every run:
//   summary_<phone>.csv                        one row per finished run on this phone
//   latencies/latencies_<phone>_<model>_<time>.csv   every single message timing for that run

// Imports ---------------------------------------------------

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Color
import android.graphics.Typeface
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.provider.MediaStore
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import org.json.JSONObject
import java.io.File
import java.nio.LongBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.max

// Settings ---------------------------------------------------
// File names must match what copy_to_app.ps1 puts in app/src/main/assets/

data class ModelSpec(val name: String, val modelAsset: String, val tokensAsset: String)

// Smallest to largest. DistilBERT and BERT-base only go on as int8 because their
// fp32 files are big (about 270 MB and 440 MB). Any model whose file is missing
// from assets is skipped with a note in the log.
val MODELS = listOf(
    ModelSpec("tinybert_fp32",   "tinybert_fp32.onnx",   "test_tokens_tinybert.json"),
    ModelSpec("tinybert_int8",   "tinybert_int8.onnx",   "test_tokens_tinybert.json"),
    ModelSpec("mobilebert_fp32", "mobilebert_fp32.onnx", "test_tokens_mobilebert.json"),
    ModelSpec("mobilebert_int8", "mobilebert_int8.onnx", "test_tokens_mobilebert.json"),
    ModelSpec("distilbert_int8", "distilbert_int8.onnx", "test_tokens_distilbert.json"),
    ModelSpec("bert_int8",       "bert_int8.onnx",       "test_tokens_bert.json"),
)

// Laptop F1 for each model comes from expected_f1.json, which run_model_comparison.py
// writes and copy_to_app.ps1 puts in assets. Nothing to update here after retraining.
const val EXPECTED_F1_ASSET = "expected_f1.json"
const val F1_TOLERANCE = 0.002   // Phone (ARM) and laptop (x86) math can flip a handful of messages

const val TRIALS              = 3      // How many times "Run all" repeats every model
const val NUM_THREADS         = 4      // Same on every phone (and the laptop) so the comparison is fair
const val WARMUP_MESSAGES     = 20     // Not timed
const val ENERGY_SECONDS      = 300    // Energy mode keeps looping the test set this long
const val MIN_BATTERY_PCT     = 20     // "Run all" stops below this, low battery changes how phones behave
const val MEMORY_SAMPLE_EVERY = 250    // Check memory every N messages (not inside the timing)
const val PROGRESS_EVERY      = 200    // Update the progress bar every N messages
const val STATUS_EVERY_MS     = 3000L  // Status bar refresh rate
const val SCREEN_BRIGHTNESS   = 0.5f   // 0.0 to 1.0, locked while the app is open

// Cooldown between models in "Run all": wait until the thermal status is back to none
// AND the battery is within COOLDOWN_MARGIN_C of where it started the session.
const val COOLDOWN_MIN_SECONDS = 60    // Always wait at least this long (battery temp lags the chip)
const val COOLDOWN_MAX_SECONDS = 600   // Give up after this so a warm room can't stall the run forever
const val COOLDOWN_MARGIN_C    = 2.0

// Data Containers ---------------------------------------------------

class TestSet(val ids: Array<LongArray>, val mask: Array<LongArray>, val labels: IntArray, val maxLen: Int)

class BatterySnap(val chargeUah: Long, val voltageV: Double, val tempC: Double,
                  val percent: Int, val plugged: Boolean)

class MainActivity : AppCompatActivity() {

    private lateinit var statusView: TextView
    private lateinit var energyBox: CheckBox
    private lateinit var stopButton: Button
    private lateinit var progressBar: ProgressBar
    private lateinit var progressLabel: TextView
    private lateinit var resultsView: TextView
    private lateinit var logView: TextView
    private val runButtons = mutableListOf<Button>()
    private var defaultTextColor = Color.BLACK

    @Volatile private var busy = false
    @Volatile private var stopRequested = false

    private var expectedF1 = mapOf<String, Double>()   // Loaded from EXPECTED_F1_ASSET
    private var cooldownTargetC = Double.NaN           // Set when "Run all" starts

    private val statusHandler = Handler(Looper.getMainLooper())
    private val statusTick = object : Runnable {
        override fun run() {
            updateStatus()
            statusHandler.postDelayed(this, STATUS_EVERY_MS)
        }
    }

    // Screen ---------------------------------------------------

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.attributes = window.attributes.apply { screenBrightness = SCREEN_BRIGHTNESS }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 40, 40, 40)
        }

        root.addView(TextView(this).apply {
            text = "SpamBench  |  ${Build.MANUFACTURER} ${Build.MODEL}  |  Android ${Build.VERSION.RELEASE}"
            textSize = 18f
        })

        // Live battery / temperature / charging / thermal line
        statusView = TextView(this).apply {
            textSize = 13f
            setPadding(0, 8, 0, 16)
        }
        defaultTextColor = statusView.currentTextColor
        root.addView(statusView)

        energyBox = CheckBox(this).apply {
            text = "Energy mode: loop for ${ENERGY_SECONDS / 60} min (unplug the phone first)"
            setOnCheckedChangeListener { _, _ -> updateStatus() }
        }
        root.addView(energyBox)

        // The big button goes first since it's the one used for the real results
        addRunButton(root, "Run all x$TRIALS (idle baseline first in energy mode, shuffled order, cools down between models)") {
            runAllTrials(energyBox.isChecked)
        }
        addRunButton(root, "Idle baseline (${ENERGY_SECONDS / 60} min, screen on, no model)") { runIdleBaseline() }
        for (spec in MODELS) {
            addRunButton(root, "Run ${spec.name} once") { runBenchmark(spec, energyBox.isChecked, timestamp(), 0, 0) }
        }

        stopButton = Button(this).apply {
            text = "Stop"
            isEnabled = false
            setOnClickListener {
                stopRequested = true
                log("Stopping after the current message...")
            }
        }
        root.addView(stopButton)

        // Progress
        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000
            setPadding(0, 24, 0, 0)
        }
        root.addView(progressBar)
        progressLabel = TextView(this).apply { textSize = 13f; text = "Idle" }
        root.addView(progressLabel)

        // Finished runs table
        root.addView(sectionHeader("Finished runs"))
        resultsView = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            text = tableRow("model", "F1", "check", "med ms", "J/1k") + "\n"
        }
        root.addView(resultsView)

        // Log
        root.addView(sectionHeader("Log"))
        logView = TextView(this).apply {
            textSize = 12f
            setTextIsSelectable(true)
        }
        root.addView(logView)

        val scroll = ScrollView(this).apply { addView(root) }
        ViewCompat.setOnApplyWindowInsetsListener(scroll) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        setContentView(scroll)
        log("Results are copied to Downloads/SpamBench/ after every run")

        expectedF1 = loadExpectedF1()
        val missing = MODELS.filter { !assetExists(it.modelAsset) || !assetExists(it.tokensAsset) }
        if (missing.isNotEmpty()) log("Not in assets, will be skipped: ${missing.joinToString { it.name }}")
    }

    override fun onResume() {
        super.onResume()
        statusHandler.post(statusTick)
    }

    override fun onPause() {
        super.onPause()
        statusHandler.removeCallbacks(statusTick)
    }

    private fun addRunButton(root: LinearLayout, label: String, job: () -> Unit) {
        val button = Button(this).apply {
            text = label
            setOnClickListener { startJob(job) }
        }
        runButtons.add(button)
        root.addView(button)
    }

    private fun sectionHeader(title: String) = TextView(this).apply {
        text = title
        textSize = 15f
        setTypeface(typeface, Typeface.BOLD)
        setPadding(0, 32, 0, 8)
    }

    private fun tableRow(model: String, f1: String, check: String, median: String, energy: String) =
        "%-16s %6s %5s %7s %6s".format(Locale.US, model, f1, check, median, energy)

    // Status Bar ---------------------------------------------------

    private fun updateStatus() {
        val b = batterySnap()
        val thermal = thermalName(thermalStatus())
        val charging = if (b.plugged) "PLUGGED IN" else "Unplugged"
        statusView.text = "Battery ${b.percent}%  |  ${"%.1f".format(b.tempC)} C  |  $charging  |  Thermal: $thermal"

        // Red when the next energy run would be useless (plugged in) or the phone is throttling
        val problem = (b.plugged && energyBox.isChecked) || thermalStatus() >= 2
        statusView.setTextColor(if (problem) Color.RED else defaultTextColor)
    }

    private fun thermalName(status: Int) = when (status) {
        -1 -> "n/a"
        0 -> "none"
        1 -> "light"
        2 -> "moderate (throttling)"
        3 -> "severe (throttling)"
        else -> "critical"
    }

    // Job Control ---------------------------------------------------

    private fun log(message: String) {
        runOnUiThread { logView.append(message + "\n") }
    }

    private fun setRunning(running: Boolean) = runOnUiThread {
        runButtons.forEach { it.isEnabled = !running }
        energyBox.isEnabled = !running
        stopButton.isEnabled = running
        if (!running) showProgress(0.0, "Idle")
    }

    private fun showProgress(fraction: Double, text: String) = runOnUiThread {
        progressBar.progress = (fraction.coerceIn(0.0, 1.0) * 1000).toInt()
        progressLabel.text = text
    }

    private fun startJob(job: () -> Unit) {
        if (busy) return
        busy = true
        stopRequested = false
        setRunning(true)
        thread {
            try { job() }
            catch (e: Exception) { log("ERROR: ${e.javaClass.simpleName}: ${e.message}") }
            finally {
                busy = false
                setRunning(false)
            }
        }
    }

    private fun waitSeconds(seconds: Int, label: String) {
        // Sleeps in 1 s steps so Stop works and the progress bar moves
        for (s in 0 until seconds) {
            if (stopRequested) return
            showProgress(s.toDouble() / seconds, "$label  ${mmss(s.toDouble())} / ${mmss(seconds.toDouble())}")
            Thread.sleep(1000)
        }
    }

    // Run All ---------------------------------------------------
    // Every trial runs every model once, in a new random order each time.
    // All runs from one press share a session id, so the analysis can group them.

    private fun runAllTrials(energyMode: Boolean) {
        val available = MODELS.filter { assetExists(it.modelAsset) && assetExists(it.tokensAsset) }
        val session = timestamp()
        cooldownTargetC = batterySnap().tempC + COOLDOWN_MARGIN_C
        log("\n##### Session $session: $TRIALS trials x ${available.size} models #####")
        log("Cooldown target ${"%.1f".format(cooldownTargetC)} C (start temp + $COOLDOWN_MARGIN_C)")

        var firstRun = true

        // In energy mode the idle baseline (screen on, no model) is recorded first,
        // so every session has its own baseline and it can't be forgotten
        if (energyMode) {
            log("\nRecording the idle baseline first (${ENERGY_SECONDS / 60} min)...")
            runIdleBaseline()
            if (stopRequested) return
            firstRun = false   // So the first model still waits for a cooldown
        }
        for (trial in 1..TRIALS) {
            val order = available.shuffled()
            log("\nTrial $trial order: ${order.joinToString { it.name }}")
            for ((position, spec) in order.withIndex()) {
                if (stopRequested) return
                if (batterySnap().percent < MIN_BATTERY_PCT) {
                    log("Battery below $MIN_BATTERY_PCT%, stopping. Charge the phone and run again.")
                    return
                }
                if (!firstRun) cooldown()
                if (stopRequested) return
                runBenchmark(spec, energyMode, session, trial, position + 1)
                firstRun = false
            }
        }
        log("\n##### Session $session finished #####")
    }

    // Cooldown ---------------------------------------------------
    // Battery temperature lags the chip, so the thermal status is checked too.

    private fun cooldown() {
        log("Cooling down (target ${"%.1f".format(cooldownTargetC)} C, thermal none)...")
        val start = System.nanoTime()
        while (!stopRequested) {
            val elapsed = (System.nanoTime() - start) / 1e9
            val tempC = batterySnap().tempC
            val thermal = thermalStatus()
            val cool = thermal <= 0 && tempC <= cooldownTargetC   // -1 means the phone has no thermal API

            if (elapsed >= COOLDOWN_MIN_SECONDS && cool) {
                log("Cooled to ${"%.1f".format(tempC)} C after ${mmss(elapsed)}")
                return
            }
            if (elapsed >= COOLDOWN_MAX_SECONDS) {
                log("WARNING: still ${"%.1f".format(tempC)} C, thermal ${thermalName(thermal)} after " +
                    "${mmss(elapsed)}. Continuing anyway, check thermal_start for the next model.")
                return
            }
            showProgress(elapsed / COOLDOWN_MAX_SECONDS,
                "Cooling: ${"%.1f".format(tempC)} C -> target ${"%.1f".format(cooldownTargetC)} C  |  " +
                "thermal: ${thermalName(thermal)}  |  ${mmss(elapsed)}")
            Thread.sleep(1000)
        }
    }

    // Loading ---------------------------------------------------

    private fun loadTestSet(asset: String): TestSet {
        val json = JSONObject(assets.open(asset).bufferedReader().use { it.readText() })
        fun rows(key: String): Array<LongArray> {
            val arr = json.getJSONArray(key)
            return Array(arr.length()) { i ->
                val row = arr.getJSONArray(i)
                LongArray(row.length()) { j -> row.getLong(j) }
            }
        }
        val labelArr = json.getJSONArray("labels")
        return TestSet(rows("input_ids"), rows("attention_mask"),
                       IntArray(labelArr.length()) { labelArr.getInt(it) }, json.getInt("max_len"))
    }

    private fun assetExists(asset: String): Boolean =
        try { assets.open(asset).close(); true } catch (e: Exception) { false }

    private fun loadExpectedF1(): Map<String, Double> {
        if (!assetExists(EXPECTED_F1_ASSET)) {
            log("WARNING: $EXPECTED_F1_ASSET is not in assets, the F1 check will be skipped")
            return emptyMap()
        }
        val json = JSONObject(assets.open(EXPECTED_F1_ASSET).bufferedReader().use { it.readText() })
        return json.keys().asSequence().associateWith { json.getDouble(it) }
    }

    private fun assetToFile(asset: String): File {
        // ONNX Runtime loads from a file path, so the model is copied out of the APK.
        // Copied again after every reinstall, so updated models always replace old copies.
        val file = File(filesDir, asset)
        val installedAt = packageManager.getPackageInfo(packageName, 0).lastUpdateTime
        if (!file.exists() || file.lastModified() < installedAt) {
            assets.open(asset).use { input -> file.outputStream().use { input.copyTo(it) } }
        }
        return file
    }

    // Phone Readings ---------------------------------------------------

    private fun pssKb(): Int {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return info.totalPss
    }

    private fun batterySnap(): BatterySnap {
        val bm = getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val status = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val charge = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER).toLong()   // microamp-hours
        return BatterySnap(
            chargeUah = charge,
            voltageV  = (status?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0) ?: 0) / 1000.0,
            tempC     = (status?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0,
            percent   = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY),
            plugged   = (status?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0,
        )
    }

    private fun thermalStatus(): Int {
        // 0 = none, 1 = light, 2 = moderate, 3 = severe (phone is throttling)
        if (Build.VERSION.SDK_INT < 29) return -1
        return (getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus
    }

    // Energy ---------------------------------------------------
    // E = charge used (Ah) x average voltage (V) x 3600 = joules

    private fun energyJoules(before: BatterySnap, after: BatterySnap): Double {
        if (before.plugged || after.plugged) return Double.NaN
        if (before.chargeUah <= 0 || after.chargeUah <= 0) return Double.NaN   // Counter not supported
        val usedAh = (before.chargeUah - after.chargeUah) / 1e6
        val avgV = (before.voltageV + after.voltageV) / 2
        return usedAh * avgV * 3600
    }

    // Benchmark ---------------------------------------------------

    // trial and position are 0 for single runs from the per-model buttons
    private fun runBenchmark(spec: ModelSpec, energyMode: Boolean, session: String, trial: Int, position: Int) {
        if (!assetExists(spec.modelAsset) || !assetExists(spec.tokensAsset)) {
            log("Skipping ${spec.name}: ${spec.modelAsset} or ${spec.tokensAsset} is not in assets")
            return
        }
        val trialText = if (trial > 0) "trial $trial/$TRIALS, #$position" else "single run"
        log("\n=== ${spec.name} on ${Build.MODEL} ($trialText) ${if (energyMode) "(energy mode)" else ""} ===")
        showProgress(0.0, "Loading ${spec.name}...")
        val test = loadTestSet(spec.tokensAsset)
        val n = test.labels.size
        log("Loaded $n test messages")

        val pssBeforeModel = pssKb()
        val env = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(NUM_THREADS) }
        val loadStart = System.nanoTime()
        // Named ortSession so it doesn't hide the benchmark session id passed into this function
        val ortSession = env.createSession(assetToFile(spec.modelAsset).absolutePath, options)
        val loadMs = (System.nanoTime() - loadStart) / 1e6
        val shape = longArrayOf(1, test.maxLen.toLong())

        // One forward pass: returns [ham logit, spam logit]
        @Suppress("UNCHECKED_CAST")
        fun infer(i: Int): FloatArray =
            OnnxTensor.createTensor(env, LongBuffer.wrap(test.ids[i]), shape).use { ids ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(test.mask[i]), shape).use { mask ->
                    ortSession.run(mapOf("input_ids" to ids, "attention_mask" to mask)).use { out ->
                        (out[0].value as Array<FloatArray>)[0]
                    }
                }
            }

        for (i in 0 until minOf(WARMUP_MESSAGES, n)) infer(i)
        if (energyMode && batterySnap().plugged) log("WARNING: phone is plugged in, energy will be blank")

        val latencies = ArrayList<Double>()
        val preds = IntArray(n)
        var peakPss = pssKb()
        var total = 0
        var passes = 0
        val before = batterySnap()
        val thermalStart = thermalStatus()
        val start = System.nanoTime()

        run loop@{
            while (true) {
                for (i in 0 until n) {
                    if (stopRequested) return@loop
                    val t0 = System.nanoTime()
                    val logits = infer(i)
                    latencies.add((System.nanoTime() - t0) / 1e6)
                    if (passes == 0) preds[i] = if (logits[1] > logits[0]) 1 else 0   // Metrics use the first pass
                    total++

                    // Everything below happens outside the timed section
                    if (total % MEMORY_SAMPLE_EVERY == 0) peakPss = max(peakPss, pssKb())
                    if (total % PROGRESS_EVERY == 0) {
                        val elapsed = (System.nanoTime() - start) / 1e9
                        if (energyMode) {
                            showProgress(elapsed / ENERGY_SECONDS,
                                "${spec.name}  pass ${passes + 1}  |  ${mmss(elapsed)} / ${mmss(ENERGY_SECONDS.toDouble())}")
                        } else {
                            val left = elapsed / total * (n - total)
                            showProgress(total.toDouble() / n,
                                "${spec.name}  message %,d / %,d  |  ~${mmss(left)} left".format(total, n))
                        }
                    }
                }
                passes++
                val elapsed = (System.nanoTime() - start) / 1e9
                if (!energyMode || elapsed >= ENERGY_SECONDS) return@loop
            }
        }

        val durationS = (System.nanoTime() - start) / 1e9
        val after = batterySnap()
        val thermalEnd = thermalStatus()
        ortSession.close()
        options.close()

        if (stopRequested) {
            log("Stopped. Nothing saved for ${spec.name}.")
            return
        }

        // Classification metrics
        var tp = 0; var fp = 0; var fn = 0; var tn = 0
        for (i in 0 until n) {
            when {
                preds[i] == 1 && test.labels[i] == 1 -> tp++
                preds[i] == 1 && test.labels[i] == 0 -> fp++
                preds[i] == 0 && test.labels[i] == 1 -> fn++
                else -> tn++
            }
        }
        val precision = if (tp + fp > 0) tp.toDouble() / (tp + fp) else 0.0
        val recall    = if (tp + fn > 0) tp.toDouble() / (tp + fn) else 0.0
        val f1        = if (precision + recall > 0) 2 * precision * recall / (precision + recall) else 0.0
        val accuracy  = (tp + tn).toDouble() / n

        // F1 check against the laptop
        val expected = expectedF1[spec.name]
        val matches = expected != null && abs(f1 - expected) <= F1_TOLERANCE
        val checkText = when {
            expected == null -> "no laptop F1 to compare"
            matches -> "matches laptop (${"%.4f".format(expected)})"
            else -> "MISMATCH, laptop was ${"%.4f".format(expected)}, check the export"
        }

        val energy = if (energyMode) energyJoules(before, after) else Double.NaN
        val energyPer1000 = energy / total * 1000
        val medianMs = median(latencies)

        val latencyFile = saveLatencies(spec.name, latencies)
        appendSummary(linkedMapOf(
            "timestamp" to timestamp(), "session" to session, "trial" to trial, "position" to position,
            "device" to Build.MODEL, "model" to spec.name, "threads" to NUM_THREADS, "energy_mode" to energyMode, "messages" to total, "passes" to passes,
            "accuracy" to accuracy, "precision" to precision, "recall" to recall, "f1" to f1,
            "f1_expected" to (expected ?: Double.NaN), "f1_matches_laptop" to matches,
            "latency_median_ms" to medianMs, "latency_p95_ms" to percentile(latencies, 95.0),
            "latency_mean_ms" to latencies.average(), "model_load_ms" to loadMs,
            "peak_pss_mb" to peakPss / 1024.0, "model_added_mb" to (peakPss - pssBeforeModel) / 1024.0,
            "duration_s" to durationS, "charge_used_uah" to (before.chargeUah - after.chargeUah),
            "energy_j" to energy, "energy_per_1000_msgs_j" to energyPer1000,
            "battery_start_pct" to before.percent, "battery_end_pct" to after.percent,
            "temp_start_c" to before.tempC, "temp_end_c" to after.tempC,
            "thermal_start" to thermalStart, "thermal_end" to thermalEnd, "plugged" to (before.plugged || after.plugged),
            "latency_file" to latencyFile,
        ))

        // On-screen table row
        val energyText = if (energyPer1000.isNaN()) "-" else "%.2f".format(Locale.US, energyPer1000)
        val row = tableRow(spec.name, "%.4f".format(Locale.US, f1), if (matches) "ok" else "FAIL",
                           "%.2f".format(Locale.US, medianMs), energyText)
        runOnUiThread { resultsView.append(row + "\n") }

        log("F1 ${"%.4f".format(f1)}: $checkText")
        log("Median ${"%.2f".format(medianMs)} ms | p95 ${"%.2f".format(percentile(latencies, 95.0))} ms")
        log("Peak memory ${"%.0f".format(peakPss / 1024.0)} MB (model added ${"%.0f".format((peakPss - pssBeforeModel) / 1024.0)} MB)")
        if (energyMode) log("Energy ${"%.1f".format(energy)} J total, $energyText J per 1000 messages")
        log("Battery temp ${before.tempC} -> ${after.tempC} C, thermal ${thermalName(thermalStart)} -> ${thermalName(thermalEnd)}")
    }

    // Idle Baseline ---------------------------------------------------
    // Same duration with the screen on and no model, so the screen's share of the
    // energy can be subtracted from each energy-mode run.

    private fun runIdleBaseline() {
        log("\n=== Idle baseline, ${ENERGY_SECONDS}s ===")
        val before = batterySnap()
        if (before.plugged) log("WARNING: phone is plugged in, energy will be blank")
        waitSeconds(ENERGY_SECONDS, "Idle baseline")
        if (stopRequested) {
            log("Stopped. Nothing saved for the idle baseline.")
            return
        }
        val after = batterySnap()
        val energy = energyJoules(before, after)
        appendSummary(linkedMapOf(
            "timestamp" to timestamp(), "session" to timestamp(), "device" to Build.MODEL, "model" to "idle_baseline",
            "duration_s" to ENERGY_SECONDS, "charge_used_uah" to (before.chargeUah - after.chargeUah),
            "energy_j" to energy, "battery_start_pct" to before.percent, "battery_end_pct" to after.percent,
            "temp_start_c" to before.tempC, "temp_end_c" to after.tempC, "plugged" to (before.plugged || after.plugged),
        ))
        val energyText = if (energy.isNaN()) "-" else "%.1f J".format(Locale.US, energy)
        runOnUiThread { resultsView.append(tableRow("idle_baseline", "-", "-", "-", energyText) + "\n") }
        log("Idle energy $energyText over $ENERGY_SECONDS s")
    }

    // Saving ---------------------------------------------------
    // Files are written in the app's own folder, then copied to Downloads/SpamBench/.

    // Keep this order, analyze_phones.py reads these columns by name
    private val summaryColumns = listOf(
        "timestamp", "device", "android_version", "sdk", "model", "threads", "energy_mode", "messages", "passes",
        "accuracy", "precision", "recall", "f1", "f1_expected", "f1_matches_laptop",
        "latency_median_ms", "latency_p95_ms", "latency_mean_ms",
        "model_load_ms", "peak_pss_mb", "model_added_mb", "duration_s", "charge_used_uah", "energy_j",
        "energy_per_1000_msgs_j", "battery_start_pct", "battery_end_pct", "temp_start_c", "temp_end_c",
        "thermal_start", "thermal_end", "plugged",
        "session", "trial", "position", "latency_file",
    )

    private val phoneName = Build.MODEL.replace(Regex("[^A-Za-z0-9_-]"), "_")

    private fun appendSummary(runRow: Map<String, Any>) {
        // Every row also records which Android version the phone is running
        val row = runRow + mapOf("android_version" to Build.VERSION.RELEASE, "sdk" to Build.VERSION.SDK_INT)
        val file = File(getExternalFilesDir(null), "summary.csv")
        val header = summaryColumns.joinToString(",")
        // If summary.csv has different columns (an earlier build of the app), move it aside instead of mixing them
        if (file.exists() && file.bufferedReader().use { it.readLine() } != header) {
            val old = File(getExternalFilesDir(null), "summary_old_${timestamp()}.csv")
            file.renameTo(old)
            log("Old summary.csv had different columns, moved it to ${old.name}")
        }
        if (!file.exists()) file.writeText(header + "\n")
        file.appendText(summaryColumns.joinToString(",") { col ->
            when (val v = row[col]) {
                null -> ""
                is Double -> if (v.isNaN()) "" else "%.6f".format(Locale.US, v)
                else -> v.toString()
            }
        } + "\n")
        exportToDownloads(file, "summary_$phoneName.csv", "")
    }

    private fun saveLatencies(name: String, latencies: List<Double>): String {
        // Returns the file name so the summary row can point at it
        val file = File(getExternalFilesDir(null), "latencies_${phoneName}_${name}_${timestamp()}.csv")
        file.writeText("latency_ms\n" + latencies.joinToString("\n") { "%.4f".format(Locale.US, it) } + "\n")
        exportToDownloads(file, file.name, "latencies/")
        return file.name
    }

    private fun exportToDownloads(source: File, displayName: String, subfolder: String) {
        if (Build.VERSION.SDK_INT < 29) {
            log("Downloads copy needs Android 10+, file is at ${source.absolutePath}")
            return
        }
        try {
            val collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI
            val relativePath = "${Environment.DIRECTORY_DOWNLOADS}/SpamBench/$subfolder"

            // Reuse the file if this app already made it (so summary is replaced, not duplicated)
            val existing = contentResolver.query(
                collection, arrayOf(MediaStore.MediaColumns._ID),
                "${MediaStore.MediaColumns.DISPLAY_NAME}=? AND ${MediaStore.MediaColumns.RELATIVE_PATH}=?",
                arrayOf(displayName, relativePath), null,
            )?.use { c -> if (c.moveToFirst()) ContentUris.withAppendedId(collection, c.getLong(0)) else null }

            val uri = existing ?: contentResolver.insert(collection, ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
                put(MediaStore.MediaColumns.MIME_TYPE, "text/csv")
                put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
            }) ?: throw IllegalStateException("could not create the file")

            contentResolver.openOutputStream(uri, "wt")?.use { out ->
                source.inputStream().use { it.copyTo(out) }
            }
            if (subfolder.isEmpty()) log("Saved to Downloads/SpamBench/$displayName")
        } catch (e: Exception) {
            log("Could not copy $displayName to Downloads: ${e.message}")
        }
    }

    // Helpers ---------------------------------------------------

    private fun timestamp() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    private fun mmss(seconds: Double): String {
        val s = seconds.toInt().coerceAtLeast(0)
        return "%d:%02d".format(s / 60, s % 60)
    }

    private fun median(values: List<Double>) = percentile(values, 50.0)

    private fun percentile(values: List<Double>, p: Double): Double {
        if (values.isEmpty()) return Double.NaN
        val sorted = values.sorted()
        val index = ((p / 100.0) * (sorted.size - 1)).toInt()
        return sorted[index]
    }
}
