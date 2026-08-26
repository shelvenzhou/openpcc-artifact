package com.example.avfdemo

import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.system.Os
import android.system.OsConstants
import android.system.StructTimeval
import android.system.virtualmachine.VirtualMachine
import android.system.virtualmachine.VirtualMachineCallback
import android.system.virtualmachine.VirtualMachineConfig
import android.system.virtualmachine.VirtualMachineManager
import android.util.Log
import android.util.Base64
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.concurrent.Executors
import java.util.Locale
import java.util.UUID

class MainActivity : AppCompatActivity() {

    private lateinit var tvLog: TextView
    private lateinit var btnStart: Button
    private val executor = Executors.newCachedThreadPool()
    private val vmName = "local_model_vm"
    private val inferencePort = 5000L
    private val encryptedStorageBytes = 2L * 1024L * 1024L * 1024L
    private val modelTransferTimeoutMs = 60_000L
    private val modelId = "gguf"
    private val prompt = "Summarize why AVF is useful for private on-device model execution."
    private val cloudDestination = "dstack:openpcc-cloud-cpu-v1"
    private val gatewayBaseUrl = "http://127.0.0.1:18080"
    private val benchmarkRepetitions = 100
    @Volatile private var vmStartNanos = 0L
    @Volatile private var retriedAfterPayloadUpdate = false

    private data class TimedHttp(
        val response: String,
        val durationNanos: Long,
        val requestBytes: Int,
        val responseBytes: Int
    )

    private data class BenchmarkSample(
        val evidenceNanos: Long,
        val pvmNanos: Long,
        val cloudNanos: Long,
        val requestBytes: Int,
        val responseBytes: Int
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvLog = findViewById(R.id.tvLog)
        btnStart = findViewById(R.id.btnGenerateAttestation)
        btnStart.text = "Run OpenPCC E2E"

        btnStart.setOnClickListener {
            prepareAndStartVm()
        }
    }

    private fun log(message: String) {
        runOnUiThread {
            tvLog.append("\n$message")
            Log.d("AVF_DEMO", message)
        }
    }

    private fun prepareAndStartVm() {
        runOnUiThread {
            tvLog.text = "Ready..."
        }
        executor.execute {
            try {
                retriedAfterPayloadUpdate = false
                startVm()
            } catch (e: Exception) {
                log("Failed: ${e.message}")
                Log.e("AVF_DEMO", "Unexpected failure", e)
            }
        }
    }

    private fun stopReasonName(reason: Int): String =
        when (reason) {
            -1 -> "VIRTUALIZATION_SERVICE_DIED"
            0 -> "INFRASTRUCTURE_ERROR"
            1 -> "KILLED"
            2 -> "UNKNOWN"
            3 -> "SHUTDOWN"
            4 -> "START_FAILED"
            5 -> "REBOOT"
            6 -> "CRASH"
            7 -> "PVM_FIRMWARE_PUBLIC_KEY_MISMATCH"
            8 -> "PVM_FIRMWARE_INSTANCE_IMAGE_CHANGED"
            9 -> "BOOTLOADER_PUBLIC_KEY_MISMATCH"
            10 -> "BOOTLOADER_INSTANCE_IMAGE_CHANGED"
            11 -> "MICRODROID_FAILED_TO_CONNECT_TO_VIRTUALIZATION_SERVICE"
            12 -> "MICRODROID_PAYLOAD_HAS_CHANGED"
            13 -> "MICRODROID_PAYLOAD_VERIFICATION_FAILED"
            14 -> "MICRODROID_INVALID_PAYLOAD_CONFIG"
            15 -> "MICRODROID_UNKNOWN_RUNTIME_ERROR"
            16 -> "HANGUP"
            else -> "UNRECOGNIZED"
        }

    private fun startVm() {
        var vmm = getSystemService(VirtualMachineManager::class.java)
        if (vmm == null) {
            log("VirtualMachineManager (class) not found, trying string...")
            vmm = getSystemService("virtualization") as? VirtualMachineManager
        }

        if (vmm == null) {
            log("VirtualMachineManager still null!")
            return
        }
        val manager = vmm

        val capabilities = manager.getCapabilities()
        val protectedSupported =
            (capabilities and VirtualMachineManager.CAPABILITY_PROTECTED_VM) != 0
        val nonProtectedSupported =
            (capabilities and VirtualMachineManager.CAPABILITY_NON_PROTECTED_VM) != 0

        val useProtectedVm = when {
            nonProtectedSupported -> false
            protectedSupported -> true
            else -> {
                log("No AVF VM capability is available; skipping local model run")
                return
            }
        }

        log("Capabilities: protected=$protectedSupported, non_protected=$nonProtectedSupported")
        if (useProtectedVm) {
            log("Non-protected VM is unavailable; using protected VM")
        } else {
            log("Using non-protected VM")
        }

        if (useProtectedVm && !protectedSupported) {
            log("Protected VM capability is missing; skipping local model run")
            return
        }

        val config = VirtualMachineConfig.Builder(this)
            .setPayloadBinaryName("libpayload.so")
            .setProtectedVm(useProtectedVm)
            .setDebugLevel(VirtualMachineConfig.DEBUG_LEVEL_FULL)
            .setMemoryBytes(1536L * 1024L * 1024L)
            .setCpuTopology(VirtualMachineConfig.CPU_TOPOLOGY_MATCH_HOST)
            .setEncryptedStorageBytes(encryptedStorageBytes)
            .setVmOutputCaptured(true)
            .build()

        try {
            log("Creating or loading VM...")
            val vm = createOrUpdateVm(manager, config)
            vm.setCallback(executor, object : VirtualMachineCallback {
                override fun onPayloadStarted(vm: VirtualMachine) {
                    log("Callback: payload started")
                }

                override fun onPayloadReady(vm: VirtualMachine) {
                    log("Callback: payload ready")
                    if (vmStartNanos != 0L) {
                        val bootMs = (System.nanoTime() - vmStartNanos) / 1_000_000.0
                        log("OPENPCC_BENCH_BOOT boot_ms=%.3f".format(Locale.US, bootMs))
                    }
                    executor.execute { runInference(vm) }
                }

                override fun onPayloadFinished(vm: VirtualMachine, exitCode: Int) {
                    log("Callback: payload finished, exitCode=$exitCode")
                }

                override fun onStopped(vm: VirtualMachine, reason: Int) {
                    log("Callback: VM stopped, reason=$reason (${stopReasonName(reason)})")
                    if (reason == 12) {
                        recreateAfterPayloadUpdate(manager)
                    }
                }

                override fun onError(vm: VirtualMachine, errorCode: Int, message: String) {
                    log("Callback: VM error, code=$errorCode, message=$message")
                }
            })

            executor.execute { readVmStream("log", vm.getLogOutput()) }
            executor.execute { readVmStream("console", vm.getConsoleOutput()) }
            log("Starting VM...")
            vmStartNanos = System.nanoTime()
            vm.run()
            log("VM launched")
        } catch (e: Exception) {
            log("Failed to start VM: ${e.message}")
            Log.e("AVF_DEMO", "Failed to start VM", e)
        }
    }

    private fun recreateAfterPayloadUpdate(vmm: VirtualMachineManager) {
        if (retriedAfterPayloadUpdate) {
            log("Payload changed retry already attempted")
            return
        }
        retriedAfterPayloadUpdate = true
        executor.execute {
            try {
                log("Payload changed; deleting VM and recreating")
                vmm.delete(vmName)
                startVm()
            } catch (e: Exception) {
                log("Failed to recreate VM after payload update: ${e.message}")
                Log.e("AVF_DEMO", "Failed to recreate VM after payload update", e)
            }
        }
    }

    private fun createOrUpdateVm(
        vmm: VirtualMachineManager,
        config: VirtualMachineConfig
    ): VirtualMachine {
        val vm = try {
            vmm.getOrCreate(vmName, config)
        } catch (e: Exception) {
            log("Existing VM is unusable, recreating: ${e.message}")
            vmm.delete(vmName)
            return vmm.create(vmName, config)
        }

        return try {
            val oldConfig = vm.config
            if (oldConfig.encryptedStorageBytes == 0L) {
                log("Existing VM has no encrypted storage, recreating")
                vmm.delete(vmName)
                vmm.create(vmName, config)
            } else if (oldConfig.encryptedStorageBytes < encryptedStorageBytes) {
                log("Expanding encrypted storage to ${formatBytes(encryptedStorageBytes)}")
                vm.setConfig(config)
                vm
            } else if (oldConfig.memoryBytes != config.memoryBytes ||
                oldConfig.cpuTopology != config.cpuTopology) {
                log("Updating VM CPU/memory config")
                vm.setConfig(config)
                vm
            } else {
                vm
            }
        } catch (e: Exception) {
            log("VM config is incompatible, recreating: ${e.message}")
            vmm.delete(vmName)
            vmm.create(vmName, config)
        }
    }

    private fun runInference(vm: VirtualMachine) {
        try {
            log("Device model: mock (large GGUF transfer intentionally skipped)")
            log("Running $benchmarkRepetitions warm OpenPCC requests")
            for (repetition in 0 until benchmarkRepetitions) {
                val started = System.nanoTime()
                val sample = vm.connectVsock(inferencePort).use { pfd ->
                    sendPromptAndReadTokens(pfd)
                }
                val totalMs = (System.nanoTime() - started) / 1_000_000.0
                log(
                    "OPENPCC_BENCH sample=$repetition " +
                        "evidence_ms=%.3f pvm_ms=%.3f cloud_ms=%.3f total_ms=%.3f ".format(
                            Locale.US,
                            sample.evidenceNanos / 1_000_000.0,
                            sample.pvmNanos / 1_000_000.0,
                            sample.cloudNanos / 1_000_000.0,
                            totalMs
                        ) +
                        "request_bytes=${sample.requestBytes} response_bytes=${sample.responseBytes}"
                )
            }
            log("OPENPCC_BENCH_COMPLETE samples=$benchmarkRepetitions")
        } catch (e: Exception) {
            log("Inference failed: ${e.message}")
            Log.e("AVF_DEMO", "Inference failed", e)
        }
    }

    private fun sendPromptAndReadTokens(pfd: ParcelFileDescriptor): BenchmarkSample {
        val input = FileInputStream(pfd.fileDescriptor)
        val output = FileOutputStream(pfd.fileDescriptor)
        val sessionId = UUID.randomUUID().toString()

        val evidence = fetchCloudAttestation(sessionId)
        val pvmStarted = System.nanoTime()

        output.write("OPENPCC $cloudDestination $sessionId ".toByteArray(Charsets.UTF_8))
        output.write(prompt.replace('\n', ' ').toByteArray(Charsets.UTF_8))
        output.write('\n'.code)
        output.flush()

        var artifactJson: String? = null
        var receiptJson: String? = null
        var receiptMac: String? = null
        BufferedReader(InputStreamReader(input)).use { reader ->
            log("Prompt: $prompt")
            while (true) {
                val line = reader.readLine() ?: break
                when {
                    line.startsWith("token:") -> log("token> ${line.removePrefix("token:")}")
                    line.startsWith("openpcc-artifact:") -> {
                        artifactJson = decodeBase64(line.removePrefix("openpcc-artifact:"))
                        log("pVM produced labeled artifact")
                    }
                    line.startsWith("openpcc-receipt:") -> {
                        receiptJson = decodeBase64(line.removePrefix("openpcc-receipt:"))
                        log("pVM release gate emitted receipt")
                    }
                    line.startsWith("openpcc-receipt-mac:") -> {
                        receiptMac = line.removePrefix("openpcc-receipt-mac:")
                    }
                    line.startsWith("release-denied:") -> {
                        throw IllegalStateException(line)
                    }
                    line.startsWith("model-path:") -> log("payload model path: ${line.removePrefix("model-path:")}")
                    line == "done" -> {
                        val artifact = artifactJson
                            ?: throw IllegalStateException("pVM omitted artifact")
                        val receipt = receiptJson
                            ?: throw IllegalStateException("pVM omitted receipt")
                        val signature = receiptMac
                            ?: throw IllegalStateException("pVM omitted receipt MAC")
                        val pvmNanos = System.nanoTime() - pvmStarted
                        val cloud = callCloudGateway(artifact, receipt, signature)
                        return BenchmarkSample(
                            evidenceNanos = evidence.durationNanos,
                            pvmNanos = pvmNanos,
                            cloudNanos = cloud.durationNanos,
                            requestBytes = cloud.requestBytes,
                            responseBytes = evidence.responseBytes + cloud.responseBytes
                        )
                    }
                    else -> log("payload> $line")
                }
            }
        }
        throw IllegalStateException("payload closed without completion")
    }

    private fun decodeBase64(value: String): String =
        String(Base64.decode(value, Base64.DEFAULT), Charsets.UTF_8)

    private fun fetchCloudAttestation(sessionId: String): TimedHttp {
        val nonce = URLEncoder.encode(sessionId, Charsets.UTF_8.name())
        val started = System.nanoTime()
        val connection = URL("$gatewayBaseUrl/attestation?nonce=$nonce")
            .openConnection() as HttpURLConnection
        connection.requestMethod = "GET"
        connection.connectTimeout = 10_000
        connection.readTimeout = 15_000
        try {
            val response = readHttpResponse(connection)
            if (connection.responseCode !in 200..299) {
                throw IllegalStateException("cloud attestation failed: $response")
            }
            return TimedHttp(
                response = response,
                durationNanos = System.nanoTime() - started,
                requestBytes = 0,
                responseBytes = response.toByteArray(Charsets.UTF_8).size
            )
        } finally {
            connection.disconnect()
        }
    }

    private fun callCloudGateway(
        artifactJson: String,
        receiptJson: String,
        receiptMac: String
    ): TimedHttp {
        val body = "{\"artifact\":$artifactJson,\"receipt\":$receiptJson," +
            "\"receipt_mac\":\"$receiptMac\"}"
        val requestBytes = body.toByteArray(Charsets.UTF_8).size
        val started = System.nanoTime()
        val connection = URL("$gatewayBaseUrl/infer").openConnection() as HttpURLConnection
        connection.requestMethod = "POST"
        connection.doOutput = true
        connection.connectTimeout = 10_000
        connection.readTimeout = 30_000
        connection.setRequestProperty("Content-Type", "application/json")
        connection.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        return try {
            val response = readHttpResponse(connection)
            if (connection.responseCode !in 200..299) {
                throw IllegalStateException("cloud rejected release: $response")
            }
            TimedHttp(
                response = response,
                durationNanos = System.nanoTime() - started,
                requestBytes = requestBytes,
                responseBytes = response.toByteArray(Charsets.UTF_8).size
            )
        } finally {
            connection.disconnect()
        }
    }

    private fun readHttpResponse(connection: HttpURLConnection): String {
        val stream = if (connection.responseCode in 200..299) {
            connection.inputStream
        } else {
            connection.errorStream
        } ?: return ""
        return stream.bufferedReader().use { it.readText() }
    }

    private fun transferModelIfAvailable(vm: VirtualMachine) {
        val modelDir = modelSourceDir()
        if (!modelDir.isDirectory) {
            log("Model source directory is missing; skipping model transfer")
            log("Put files under: ${modelDir.absolutePath}")
            return
        }

        val files = modelDir.walkTopDown()
            .filter { it.isFile }
            .filter { shouldTransferModelFile(it.relativeTo(modelDir).invariantSeparatorsPath) }
            .sortedBy { it.relativeTo(modelDir).invariantSeparatorsPath }
            .toList()

        if (files.isEmpty()) {
            log("Model source directory is empty: ${modelDir.absolutePath}")
            return
        }

        val totalBytes = files.sumOf { it.length() }
        log("Model source: ${modelDir.absolutePath}")
        log("Checking ${files.size} model files (${formatBytes(totalBytes)})")

        var transferredBytes = 0L
        var skipped = 0
        for (file in files) {
            val relativePath = file.relativeTo(modelDir).invariantSeparatorsPath
            val localSize = file.length()
            val remoteSize = queryRemoteModelFileSize(vm, relativePath)
            if (remoteSize == localSize) {
                log("Skipping $relativePath (${formatBytes(localSize)})")
                skipped++
                continue
            }
            log("Transferring $relativePath (${formatBytes(localSize)})")
            putModelFileWithRetry(vm, relativePath, file)
            transferredBytes += localSize
        }
        log("Model transfer complete: sent=${formatBytes(transferredBytes)}, skipped=$skipped")
    }

    private fun modelSourceDir(): File {
        val base = getExternalFilesDir(null) ?: filesDir
        return File(base, "models/$modelId")
    }

    private fun shouldTransferModelFile(relativePath: String): Boolean {
        val name = relativePath.substringAfterLast('/')
        if (relativePath.contains('/') || name.startsWith(".")) {
            return false
        }
        return name.endsWith(".gguf")
    }

    private fun queryRemoteModelFileSize(vm: VirtualMachine, relativePath: String): Long {
        val response = requestPayloadLine(vm, "STAT $relativePath")
        return if (response.startsWith("stat:")) {
            response.removePrefix("stat:").toLongOrNull() ?: -1L
        } else {
            -1L
        }
    }

    private fun requestPayloadLine(vm: VirtualMachine, command: String): String {
        vm.connectVsock(inferencePort).use { pfd ->
            configureVsockTimeouts(pfd)
            val input = FileInputStream(pfd.fileDescriptor)
            val output = FileOutputStream(pfd.fileDescriptor)
            output.write(command.toByteArray(Charsets.UTF_8))
            output.write('\n'.code)
            output.flush()
            return BufferedReader(InputStreamReader(input)).readLine() ?: ""
        }
    }

    private fun putModelFileWithRetry(vm: VirtualMachine, relativePath: String, file: File) {
        var lastError: Exception? = null
        for (attempt in 1..2) {
            try {
                if (attempt > 1) {
                    log("Retrying $relativePath transfer")
                }
                putModelFile(vm, relativePath, file)
                return
            } catch (e: Exception) {
                lastError = e
                log("Transfer attempt $attempt failed for $relativePath: ${e.message}")
                Thread.sleep(1000)
            }
        }
        throw IllegalStateException("transfer failed after retry: $relativePath", lastError)
    }

    private fun putModelFile(vm: VirtualMachine, relativePath: String, file: File) {
        vm.connectVsock(inferencePort).use { pfd ->
            configureVsockTimeouts(pfd)
            val input = FileInputStream(pfd.fileDescriptor)
            val output = FileOutputStream(pfd.fileDescriptor)
            val size = file.length()
            output.write("PUT $relativePath $size\n".toByteArray(Charsets.UTF_8))
            val buffer = ByteArray(16 * 1024)
            var sent = 0L
            var nextLogAt = 32L * 1024L * 1024L
            FileInputStream(file).use { source ->
                while (true) {
                    val read = source.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                    output.flush()
                    sent += read
                    if (sent >= nextLogAt) {
                        log("  $relativePath: ${formatBytes(sent)} / ${formatBytes(size)}")
                        nextLogAt += 32L * 1024L * 1024L
                    }
                }
            }
            output.flush()
            val response = BufferedReader(InputStreamReader(input)).readLine() ?: ""
            if (!response.startsWith("ok:")) {
                throw IllegalStateException("payload rejected $relativePath: $response")
            }
            log("Transferred $relativePath")
        }
    }

    private fun configureVsockTimeouts(pfd: ParcelFileDescriptor) {
        try {
            val timeout = StructTimeval.fromMillis(modelTransferTimeoutMs)
            Os.setsockoptTimeval(
                pfd.fileDescriptor,
                OsConstants.SOL_SOCKET,
                OsConstants.SO_SNDTIMEO,
                timeout
            )
            Os.setsockoptTimeval(
                pfd.fileDescriptor,
                OsConstants.SOL_SOCKET,
                OsConstants.SO_RCVTIMEO,
                timeout
            )
        } catch (e: Exception) {
            Log.w("AVF_DEMO", "Failed to configure vsock timeout", e)
        }
    }

    private fun formatBytes(bytes: Long): String {
        val mib = bytes.toDouble() / (1024.0 * 1024.0)
        return if (mib >= 1024.0) {
            String.format("%.2f GiB", mib / 1024.0)
        } else {
            String.format("%.1f MiB", mib)
        }
    }

    private fun readVmStream(name: String, stream: java.io.InputStream) {
        try {
            BufferedReader(InputStreamReader(stream)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    log("$name> $line")
                }
            }
            log("$name stream closed")
        } catch (e: Exception) {
            log("Failed to read VM $name stream: ${e.message}")
            Log.e("AVF_DEMO", "Failed to read VM $name stream", e)
        }
    }
}
