#include <android/log.h>
#include "llama.h"
extern "C" {
#include "sha256.h"
}

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <linux/vm_sockets.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define LOG_TAG "AVFPayload"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr unsigned int kInferencePort = 5000;
constexpr size_t kMaxPromptBytes = 4096;
constexpr size_t kTransferBufferBytes = 64 * 1024;
constexpr const char* kModelId = "gguf";
constexpr const char* kPreferredGguf = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
constexpr int kLlamaThreads = 6;
constexpr const char* kOpenPccDestination = "dstack:openpcc-cloud-cpu-v1";
constexpr const char* kOpenPccPlanHash =
        "6ea0e4f64bd76ae3e6d066dd7f6315fa65c1e536bed86e348bef4a2f5997a038";
constexpr const char* kOpenPccTestKey = "openpcc-avf-testing-key-v1";
constexpr uint64_t kOpenPccMaxReleases = 10000;

using NotifyReadyFn = void (*)();
using GetEncryptedStoragePathFn = const char* (*)();
using TVMFunctionHandle = void*;
using TVMModuleHandle = void*;
using TVMRetValueHandle = void*;
using TVMPackedCFuncFinalizer = void (*)(void*);

union TVMValue {
    int64_t v_int64;
    double v_float64;
    void* v_handle;
    const char* v_str;
};

using TVMPackedCFunc = int (*)(TVMValue* args, int* type_codes, int num_args,
                               TVMRetValueHandle ret, void* resource_handle);
using TVMFuncGetGlobalFn = int (*)(const char* name, TVMFunctionHandle* out);
using TVMFuncListGlobalNamesFn = int (*)(int* out_size, const char*** out_array);
using TVMGetLastErrorFn = const char* (*)();
using TVMFuncCallFn = int (*)(TVMFunctionHandle func, TVMValue* arg_values, int* type_codes,
                              int num_args, TVMValue* ret_val, int* ret_type_code);
using TVMFuncCreateFromCFuncFn = int (*)(TVMPackedCFunc func, void* resource_handle,
                                         TVMPackedCFuncFinalizer fin, TVMFunctionHandle* out);
using TVMModGetFunctionFn = int (*)(TVMModuleHandle mod, const char* func_name, int query_imports,
                                    TVMFunctionHandle* out);
using TVMModFreeFn = int (*)(TVMModuleHandle mod);
using TVMFuncFreeFn = int (*)(TVMFunctionHandle func);
using TVMCFuncSetReturnFn = int (*)(TVMRetValueHandle ret, TVMValue* value, int* type_code,
                                    int num_ret);

constexpr int kTVMArgInt = 0;
constexpr int kTVMModuleHandle = 9;
constexpr int kTVMPackedFuncHandle = 10;
constexpr int kTVMStr = 11;
constexpr int kDLOpenCL = 4;

void write_line(int fd, const std::string& line) {
    std::string out = line;
    out.push_back('\n');
    const char* data = out.data();
    size_t left = out.size();
    while (left > 0) {
        ssize_t written = send(fd, data, left, MSG_NOSIGNAL);
        if (written <= 0) {
            return;
        }
        data += written;
        left -= static_cast<size_t>(written);
    }
}

std::string read_prompt(int fd) {
    std::string prompt;
    char buf[256];
    while (prompt.size() < kMaxPromptBytes) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        prompt.append(buf, static_cast<size_t>(n));
        if (prompt.find('\n') != std::string::npos) {
            break;
        }
    }
    size_t end = prompt.find('\n');
    if (end != std::string::npos) {
        prompt.resize(end);
    }
    return prompt;
}

bool read_exact(int fd, void* data, size_t size) {
    char* cursor = static_cast<char*>(data);
    size_t remaining = size;
    while (remaining > 0) {
        ssize_t n = recv(fd, cursor, remaining, 0);
        if (n <= 0) {
            return false;
        }
        cursor += n;
        remaining -= static_cast<size_t>(n);
    }
    return true;
}

bool write_all_file(int fd, const void* data, size_t size) {
    const char* cursor = static_cast<const char*>(data);
    size_t remaining = size;
    while (remaining > 0) {
        ssize_t n = write(fd, cursor, remaining);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        cursor += n;
        remaining -= static_cast<size_t>(n);
    }
    return true;
}

bool path_exists_dir(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool ensure_dir(const std::string& path) {
    if (path.empty() || path_exists_dir(path)) {
        return true;
    }
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        if (!ensure_dir(path.substr(0, slash))) {
            return false;
        }
    }
    if (mkdir(path.c_str(), 0700) == 0 || errno == EEXIST) {
        return path_exists_dir(path);
    }
    return false;
}

bool is_safe_relative_path(const std::string& path) {
    if (path.empty() || path[0] == '/' || path.find('\\') != std::string::npos) {
        return false;
    }
    size_t start = 0;
    while (start <= path.size()) {
        size_t end = path.find('/', start);
        std::string segment = path.substr(start, end == std::string::npos ? end : end - start);
        if (segment.empty() || segment == "." || segment == "..") {
            return false;
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return true;
}

std::string dirname_of(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) {
        return "";
    }
    return path.substr(0, slash);
}

std::string trim_for_echo(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
    if (s.size() > 96) {
        s.resize(96);
        s += "...";
    }
    return s;
}

std::string hex_encode(const unsigned char* data, size_t size) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(size * 2, '0');
    for (size_t i = 0; i < size; ++i) {
        out[i * 2] = kHex[data[i] >> 4];
        out[i * 2 + 1] = kHex[data[i] & 0x0f];
    }
    return out;
}

std::string sha256_hex(const std::string& value) {
    unsigned char hash[SHA256_DIGEST_SIZE];
    sha256_hash(hash, reinterpret_cast<const unsigned char*>(value.data()), value.size());
    return hex_encode(hash, sizeof(hash));
}

std::string hmac_sha256_hex(const std::string& key, const std::string& value) {
    unsigned char key_block[64] = {};
    if (key.size() > sizeof(key_block)) {
        sha256_hash(key_block, reinterpret_cast<const unsigned char*>(key.data()), key.size());
    } else {
        memcpy(key_block, key.data(), key.size());
    }
    unsigned char inner_pad[64];
    unsigned char outer_pad[64];
    for (size_t i = 0; i < sizeof(key_block); ++i) {
        inner_pad[i] = key_block[i] ^ 0x36;
        outer_pad[i] = key_block[i] ^ 0x5c;
    }
    unsigned char inner_hash[SHA256_DIGEST_SIZE];
    sha256_t inner;
    sha256_init(&inner);
    sha256_update(&inner, inner_pad, sizeof(inner_pad));
    sha256_update(&inner, reinterpret_cast<const unsigned char*>(value.data()), value.size());
    sha256_final(&inner, inner_hash);

    unsigned char result[SHA256_DIGEST_SIZE];
    sha256_t outer;
    sha256_init(&outer);
    sha256_update(&outer, outer_pad, sizeof(outer_pad));
    sha256_update(&outer, inner_hash, sizeof(inner_hash));
    sha256_final(&outer, result);
    return hex_encode(result, sizeof(result));
}

std::string base64_encode(const std::string& value) {
    static constexpr char kAlphabet[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((value.size() + 2) / 3) * 4);
    for (size_t i = 0; i < value.size(); i += 3) {
        const uint32_t a = static_cast<unsigned char>(value[i]);
        const uint32_t b = i + 1 < value.size()
                ? static_cast<unsigned char>(value[i + 1]) : 0;
        const uint32_t c = i + 2 < value.size()
                ? static_cast<unsigned char>(value[i + 2]) : 0;
        const uint32_t block = (a << 16) | (b << 8) | c;
        out.push_back(kAlphabet[(block >> 18) & 0x3f]);
        out.push_back(kAlphabet[(block >> 12) & 0x3f]);
        out.push_back(i + 1 < value.size() ? kAlphabet[(block >> 6) & 0x3f] : '=');
        out.push_back(i + 2 < value.size() ? kAlphabet[block & 0x3f] : '=');
    }
    return out;
}

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    for (unsigned char raw : text) {
        char c = static_cast<char>(std::tolower(raw));
        if (std::isalnum(raw) || c == '-' || c == '/') {
            current.push_back(c);
            continue;
        }
        if (!current.empty()) {
            tokens.push_back(current);
            current.clear();
        }
        if (c == '.' || c == ',' || c == ':' || c == ';') {
            tokens.emplace_back(1, c);
        }
    }
    if (!current.empty()) {
        tokens.push_back(current);
    }
    return tokens;
}

uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string join_key(const std::string& a, const std::string& b) {
    std::string key = a;
    key.push_back('\x1f');
    key += b;
    return key;
}

class EmbeddedNgramLm {
  public:
    EmbeddedNgramLm() {
        for (const char* sentence : kCorpus) {
            add_sentence(sentence);
        }
    }

    std::vector<std::string> generate(const std::string& prompt, size_t max_tokens) const {
        std::vector<std::string> output;
        std::vector<std::string> context = seed_context(prompt);
        std::string prev2 = context[0];
        std::string prev1 = context[1];
        const std::string prompt_prefix = to_lower_ascii(trim_for_echo(prompt));

        output.push_back("embedded-ngram-lm:");
        output.push_back("prompt");
        output.push_back(prompt_prefix.empty() ? "<empty>" : prompt_prefix);
        output.push_back("=>");

        for (size_t step = 0; step < max_tokens; ++step) {
            std::string next = sample_next(prev2, prev1, prompt, step);
            if (next == "<eos>") {
                if (step > 24) {
                    break;
                }
                next = sample_next("avf", "keeps", prompt, step + 31);
            }
            output.push_back(next);
            prev2 = prev1;
            prev1 = next;
        }
        return output;
    }

  private:
    struct Candidate {
        std::string token;
        int count;
    };

    static constexpr const char* kCorpus[] = {
            "avf keeps a private model inside a protected microdroid virtual machine .",
            "the host sends a prompt over vsock and receives generated tokens over the same channel .",
            "microdroid runs a small native payload with a narrow interface and no android app framework .",
            "a protected vm gives the payload an isolated address space and a measured boot chain .",
            "local inference reduces the amount of user data that leaves the device .",
            "the model weights and runtime should be loaded by the payload before the ready signal .",
            "the first version uses a tiny statistical language model compiled into the payload .",
            "the next version can replace this backend with tvm mlc or another cpu runtime .",
            "cpu inference is slower than mobile gpu inference but it is easier to bring up in microdroid .",
            "vsock is a simple transport for prompts tokens status messages and model diagnostics .",
            "a small quantized model is a practical first target for avf because memory is limited .",
            "protected execution helps separate prompts model state and generated text from the host os .",
            "the payload should stream tokens early so the host app can show progress while decoding .",
            "model loading errors should be reported over the same protocol as inference results .",
            "once tvm is linked the generate function can call into the compiled model runtime .",
            "avf local model execution is useful for private on-device ai experiments .",
            "microdroid is minimal so the model runtime must avoid assumptions about java graphics or opencl .",
            "the host app owns ui download and storage while the vm owns private computation .",
    };

    void add_transition(std::unordered_map<std::string, std::vector<Candidate>>& table,
                        const std::string& key, const std::string& token) {
        std::vector<Candidate>& candidates = table[key];
        for (Candidate& candidate : candidates) {
            if (candidate.token == token) {
                candidate.count++;
                return;
            }
        }
        candidates.push_back({token, 1});
    }

    void add_sentence(const std::string& sentence) {
        std::vector<std::string> tokens = {"<bos>", "<bos>"};
        std::vector<std::string> body = tokenize(sentence);
        tokens.insert(tokens.end(), body.begin(), body.end());
        tokens.push_back("<eos>");

        for (size_t i = 2; i < tokens.size(); ++i) {
            add_transition(trigrams_, join_key(tokens[i - 2], tokens[i - 1]), tokens[i]);
            add_transition(bigrams_, tokens[i - 1], tokens[i]);
            unigram_.push_back(tokens[i]);
        }
    }

    std::vector<std::string> seed_context(const std::string& prompt) const {
        std::vector<std::string> tokens = tokenize(prompt);
        if (tokens.size() >= 2 && has_bigram(tokens[tokens.size() - 1])) {
            return {tokens[tokens.size() - 2], tokens[tokens.size() - 1]};
        }
        std::string lower = to_lower_ascii(prompt);
        if (lower.find("private") != std::string::npos ||
            lower.find("privacy") != std::string::npos ||
            lower.find("protected") != std::string::npos) {
            return {"avf", "keeps"};
        }
        if (lower.find("model") != std::string::npos ||
            lower.find("inference") != std::string::npos) {
            return {"local", "inference"};
        }
        if (lower.find("microdroid") != std::string::npos ||
            lower.find("vm") != std::string::npos) {
            return {"microdroid", "runs"};
        }
        return {"avf", "local"};
    }

    bool has_bigram(const std::string& token) const {
        return bigrams_.find(token) != bigrams_.end();
    }

    std::string pick_weighted(const std::vector<Candidate>& candidates, uint64_t sample) const {
        int total = 0;
        for (const Candidate& candidate : candidates) {
            total += candidate.count;
        }
        int bucket = static_cast<int>(sample % static_cast<uint64_t>(std::max(total, 1)));
        for (const Candidate& candidate : candidates) {
            if (bucket < candidate.count) {
                return candidate.token;
            }
            bucket -= candidate.count;
        }
        return candidates.empty() ? "<eos>" : candidates.front().token;
    }

    std::string sample_next(const std::string& prev2, const std::string& prev1,
                            const std::string& prompt, size_t step) const {
        std::ostringstream salt;
        salt << prompt << "|" << prev2 << "|" << prev1 << "|" << step;
        uint64_t sample = fnv1a(salt.str());

        auto tri = trigrams_.find(join_key(prev2, prev1));
        if (tri != trigrams_.end()) {
            return pick_weighted(tri->second, sample);
        }
        auto bi = bigrams_.find(prev1);
        if (bi != bigrams_.end()) {
            return pick_weighted(bi->second, sample);
        }
        if (!unigram_.empty()) {
            return unigram_[sample % unigram_.size()];
        }
        return "<eos>";
    }

    std::unordered_map<std::string, std::vector<Candidate>> trigrams_;
    std::unordered_map<std::string, std::vector<Candidate>> bigrams_;
    std::vector<std::string> unigram_;
};

std::vector<std::string> run_embedded_model(const std::string& prompt) {
    static const EmbeddedNgramLm model;
    return model.generate(prompt, 64);
}

NotifyReadyFn load_notify_ready() {
    const char* libs[] = {
            "libvm_payload.so",
            "/system/lib64/libvm_payload.so",
            "/apex/com.android.virt/lib64/libvm_payload.so",
            nullptr,
    };

    for (int i = 0; libs[i] != nullptr; ++i) {
        void* handle = dlopen(libs[i], RTLD_NOW);
        if (handle == nullptr) {
            continue;
        }
        auto notify = reinterpret_cast<NotifyReadyFn>(dlsym(handle, "AVmPayload_notifyPayloadReady"));
        if (notify != nullptr) {
            LOGI("Loaded AVmPayload_notifyPayloadReady from %s", libs[i]);
            return notify;
        }
    }
    LOGE("AVmPayload_notifyPayloadReady unavailable; host may need to retry vsock connect");
    return nullptr;
}

GetEncryptedStoragePathFn load_encrypted_storage_path_fn() {
    const char* libs[] = {
            "libvm_payload.so",
            "/system/lib64/libvm_payload.so",
            "/apex/com.android.virt/lib64/libvm_payload.so",
            nullptr,
    };

    for (int i = 0; libs[i] != nullptr; ++i) {
        void* handle = dlopen(libs[i], RTLD_NOW);
        if (handle == nullptr) {
            continue;
        }
        auto get_path =
                reinterpret_cast<GetEncryptedStoragePathFn>(
                        dlsym(handle, "AVmPayload_getEncryptedStoragePath"));
        if (get_path != nullptr) {
            return get_path;
        }
    }
    return nullptr;
}

std::string encrypted_storage_root() {
    GetEncryptedStoragePathFn get_path = load_encrypted_storage_path_fn();
    if (get_path == nullptr) {
        return "";
    }
    const char* path = get_path();
    return path == nullptr ? "" : path;
}

std::string model_storage_root() {
    std::string root = encrypted_storage_root();
    if (root.empty()) {
        return "";
    }
    return root + "/models/" + kModelId;
}

void llama_android_log(enum ggml_log_level level, const char* text, void*) {
    if (text == nullptr) {
        return;
    }
    if (level >= GGML_LOG_LEVEL_ERROR) {
        LOGE("llama.cpp: %s", text);
    } else if (level >= GGML_LOG_LEVEL_WARN) {
        LOGI("llama.cpp: %s", text);
    }
}

bool has_suffix(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string find_first_gguf(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (d == nullptr) {
        return "";
    }
    std::vector<std::string> files;
    while (dirent* ent = readdir(d)) {
        std::string name = ent->d_name;
        if (name.empty() || name[0] == '.' || !has_suffix(name, ".gguf")) {
            continue;
        }
        files.push_back(name);
    }
    closedir(d);
    if (std::find(files.begin(), files.end(), kPreferredGguf) != files.end()) {
        return dir + "/" + kPreferredGguf;
    }
    std::sort(files.begin(), files.end());
    return files.empty() ? "" : dir + "/" + files.front();
}

bool run_llama_cpp_model(const std::string& prompt, const std::string& model_file,
                         int client_sock, std::string* error) {
    llama_log_set(llama_android_log, nullptr);
    llama_backend_init();

    write_line(client_sock, "llama:model " + model_file);
    write_line(client_sock, "llama:loading model");

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_mmap = true;
    model_params.use_mlock = false;

    llama_model* model = llama_model_load_from_file(model_file.c_str(), model_params);
    if (model == nullptr) {
        *error = "llama_model_load_from_file failed";
        return false;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::string full_prompt = "Question: " + prompt + "\nAnswer:";

    int n_prompt = -llama_tokenize(vocab, full_prompt.c_str(), full_prompt.size(), nullptr, 0,
                                   true, true);
    if (n_prompt <= 0) {
        llama_model_free(model);
        *error = "llama_tokenize sizing failed";
        return false;
    }
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
    int tokenized = llama_tokenize(vocab, full_prompt.c_str(), full_prompt.size(),
                                   prompt_tokens.data(), prompt_tokens.size(), true, true);
    if (tokenized < 0) {
        llama_model_free(model);
        *error = "llama_tokenize failed";
        return false;
    }

    constexpr int n_predict = 32;
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(std::max(256, n_prompt + n_predict + 16));
    ctx_params.n_batch = static_cast<uint32_t>(std::min(std::max(n_prompt, 16), 64));
    ctx_params.n_ubatch = ctx_params.n_batch;
    ctx_params.n_threads = kLlamaThreads;
    ctx_params.n_threads_batch = kLlamaThreads;
    ctx_params.no_perf = true;

    write_line(client_sock, "llama:load ok");
    write_line(client_sock, "llama:ctx n_ctx=" + std::to_string(ctx_params.n_ctx) +
                            " n_batch=" + std::to_string(ctx_params.n_batch) +
                            " n_prompt=" + std::to_string(n_prompt) +
                            " n_threads=" + std::to_string(kLlamaThreads));

    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        llama_model_free(model);
        *error = "llama_init_from_model failed";
        return false;
    }

    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    int n_generated = 0;
    for (int n_pos = 0; n_generated < n_predict;) {
        int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            *error = "llama_decode failed rc=" + std::to_string(rc);
            return false;
        }
        n_pos += batch.n_tokens;
        write_line(client_sock, "llama:decoded pos=" + std::to_string(n_pos) +
                                " generated=" + std::to_string(n_generated));

        llama_token token = llama_sampler_sample(sampler, ctx, -1);
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }

        char piece[256];
        int n_piece = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
        if (n_piece < 0) {
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            *error = "llama_token_to_piece failed";
            return false;
        }
        write_line(client_sock, "token:" + std::string(piece, static_cast<size_t>(n_piece)));

        batch = llama_batch_get_one(&token, 1);
        n_generated++;
    }

    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);

    if (n_generated == 0) {
        *error = "llama.cpp generated no tokens";
        return false;
    }
    return true;
}

std::string probe_mlc_tvm_runtime() {
    const char* libs[] = {
            "libtvm4j_runtime_packed.so",
            "/mnt/apk/lib/arm64-v8a/libtvm4j_runtime_packed.so",
            "/mnt/apk/lib/x86_64/libtvm4j_runtime_packed.so",
            nullptr,
    };

    void* handle = nullptr;
    const char* loaded_from = nullptr;
    std::string last_error;
    for (int i = 0; libs[i] != nullptr; ++i) {
        handle = dlopen(libs[i], RTLD_NOW | RTLD_GLOBAL);
        if (handle != nullptr) {
            loaded_from = libs[i];
            break;
        }
        const char* err = dlerror();
        if (err != nullptr) {
            last_error = err;
        }
    }

    if (handle == nullptr) {
        return "mlc/tvm runtime unavailable: " + last_error;
    }

    auto list_global_names =
            reinterpret_cast<TVMFuncListGlobalNamesFn>(dlsym(handle, "TVMFuncListGlobalNames"));
    auto get_last_error =
            reinterpret_cast<TVMGetLastErrorFn>(dlsym(handle, "TVMGetLastError"));

    if (list_global_names == nullptr) {
        return std::string("mlc/tvm runtime loaded from ") + loaded_from +
               " but TVMFuncListGlobalNames is missing";
    }

    int count = 0;
    const char** names = nullptr;
    int rc = list_global_names(&count, &names);
    if (rc != 0) {
        const char* err = get_last_error ? get_last_error() : "<no TVMGetLastError>";
        return std::string("mlc/tvm runtime loaded from ") + loaded_from +
               " but global function listing failed: " + err;
    }

    std::ostringstream out;
    out << "mlc/tvm runtime loaded from " << loaded_from << "; global_functions=" << count;
    int printed = 0;
    for (int i = 0; i < count && printed < 8; ++i) {
        if (names[i] == nullptr) {
            continue;
        }
        out << (printed == 0 ? "; sample=" : ",") << names[i];
        printed++;
    }
    return out.str();
}

struct TvmApi {
    void* handle = nullptr;
    TVMGetLastErrorFn get_last_error = nullptr;
    TVMFuncGetGlobalFn func_get_global = nullptr;
    TVMFuncListGlobalNamesFn func_list_global_names = nullptr;
    TVMFuncCallFn func_call = nullptr;
    TVMFuncCreateFromCFuncFn func_create_from_cfunc = nullptr;
    TVMModGetFunctionFn mod_get_function = nullptr;
    TVMModFreeFn mod_free = nullptr;
    TVMFuncFreeFn func_free = nullptr;
    TVMCFuncSetReturnFn cfunc_set_return = nullptr;

    std::string last_error() const {
        const char* err = get_last_error ? get_last_error() : nullptr;
        return err != nullptr ? err : "<no TVM error>";
    }
};

template <typename Fn>
bool load_symbol(void* handle, const char* name, Fn* out, std::string* error) {
    *out = reinterpret_cast<Fn>(dlsym(handle, name));
    if (*out == nullptr) {
        const char* err = dlerror();
        *error = std::string("missing symbol ") + name + ": " + (err ? err : "<unknown>");
        return false;
    }
    return true;
}

bool load_tvm_api(TvmApi* api, std::string* error) {
    api->handle = dlopen("libtvm4j_runtime_packed.so", RTLD_NOW | RTLD_GLOBAL);
    if (api->handle == nullptr) {
        const char* err = dlerror();
        *error = std::string("dlopen libtvm4j_runtime_packed.so failed: ") +
                 (err ? err : "<unknown>");
        return false;
    }

    return load_symbol(api->handle, "TVMGetLastError", &api->get_last_error, error) &&
           load_symbol(api->handle, "TVMFuncGetGlobal", &api->func_get_global, error) &&
           load_symbol(api->handle, "TVMFuncListGlobalNames", &api->func_list_global_names, error) &&
           load_symbol(api->handle, "TVMFuncCall", &api->func_call, error) &&
           load_symbol(api->handle, "TVMFuncCreateFromCFunc", &api->func_create_from_cfunc, error) &&
           load_symbol(api->handle, "TVMModGetFunction", &api->mod_get_function, error) &&
           load_symbol(api->handle, "TVMModFree", &api->mod_free, error) &&
           load_symbol(api->handle, "TVMFuncFree", &api->func_free, error) &&
           load_symbol(api->handle, "TVMCFuncSetReturn", &api->cfunc_set_return, error);
}

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 16);
    for (unsigned char c : text) {
        switch (c) {
            case '\\':
                out += "\\\\";
                break;
            case '"':
                out += "\\\"";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string unescape_json_string(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '\\' || i + 1 >= text.size()) {
            out.push_back(text[i]);
            continue;
        }
        char next = text[++i];
        switch (next) {
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case '"':
            case '\\':
            case '/':
                out.push_back(next);
                break;
            default:
                out.push_back(next);
        }
    }
    return out;
}

std::vector<std::string> extract_stream_delta_content(const std::string& json) {
    std::vector<std::string> chunks;
    size_t pos = 0;
    while ((pos = json.find("\"content\"", pos)) != std::string::npos) {
        size_t colon = json.find(':', pos);
        if (colon == std::string::npos) {
            break;
        }
        size_t quote = json.find('"', colon + 1);
        if (quote == std::string::npos) {
            pos = colon + 1;
            continue;
        }
        size_t end = quote + 1;
        bool escaped = false;
        std::string value;
        for (; end < json.size(); ++end) {
            char c = json[end];
            if (escaped) {
                value.push_back('\\');
                value.push_back(c);
                escaped = false;
                continue;
            }
            if (c == '\\') {
                escaped = true;
                continue;
            }
            if (c == '"') {
                break;
            }
            value.push_back(c);
        }
        if (!value.empty()) {
            chunks.push_back(unescape_json_string(value));
        }
        pos = end + 1;
    }
    return chunks;
}

struct StreamCallbackState {
    int fd;
    TvmApi* api;
    std::mutex mutex;
    std::atomic<int> chunks{0};
    std::atomic<bool> finished{false};
};

int mlc_stream_callback(TVMValue* args, int* type_codes, int num_args, TVMRetValueHandle ret,
                        void* resource_handle) {
    auto* state = reinterpret_cast<StreamCallbackState*>(resource_handle);
    if (state == nullptr || num_args < 1 || type_codes[0] != kTVMStr || args[0].v_str == nullptr) {
        return 0;
    }

    std::string json = args[0].v_str;
    std::vector<std::string> chunks = extract_stream_delta_content(json);

    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (chunks.empty()) {
            write_line(state->fd, "mlc-json:" + trim_for_echo(json));
        } else {
            for (const std::string& chunk : chunks) {
                write_line(state->fd, "token:" + chunk);
                state->chunks++;
            }
        }
        if (json.find("\"usage\"") != std::string::npos ||
            json.find("\"finish_reason\"") != std::string::npos) {
            state->finished = true;
        }
    }

    if (state->api != nullptr && state->api->cfunc_set_return != nullptr) {
        TVMValue value;
        int type_code = kTVMArgInt;
        value.v_int64 = 1;
        state->api->cfunc_set_return(ret, &value, &type_code, 1);
    }
    return 0;
}

bool call_tvm(const TvmApi& api, TVMFunctionHandle func, TVMValue* args, int* type_codes,
              int num_args, TVMValue* ret, int* ret_type, std::string* error) {
    int rc = api.func_call(func, args, type_codes, num_args, ret, ret_type);
    if (rc != 0) {
        *error = api.last_error();
        return false;
    }
    return true;
}

bool get_module_function(const TvmApi& api, TVMModuleHandle module, const char* name,
                         TVMFunctionHandle* out, std::string* error) {
    int rc = api.mod_get_function(module, name, 1, out);
    if (rc != 0 || *out == nullptr) {
        *error = std::string("TVMModGetFunction(") + name + ") failed: " + api.last_error();
        return false;
    }
    return true;
}

bool run_qwen2_mlc_model(const std::string& prompt, const std::string& model_path,
                         int client_sock, std::string* error) {
    TvmApi api;
    if (!load_tvm_api(&api, error)) {
        return false;
    }

    TVMFunctionHandle create_engine = nullptr;
    if (api.func_get_global("mlc.json_ffi.CreateJSONFFIEngine", &create_engine) != 0 ||
        create_engine == nullptr) {
        *error = "mlc.json_ffi.CreateJSONFFIEngine not found: " + api.last_error();
        return false;
    }

    TVMValue ret;
    int ret_type = 0;
    if (!call_tvm(api, create_engine, nullptr, nullptr, 0, &ret, &ret_type, error)) {
        *error = "CreateJSONFFIEngine failed: " + *error;
        return false;
    }
    if (ret_type != kTVMModuleHandle || ret.v_handle == nullptr) {
        *error = "CreateJSONFFIEngine returned unexpected type";
        return false;
    }
    TVMModuleHandle engine = ret.v_handle;

    TVMFunctionHandle init_background_engine = nullptr;
    TVMFunctionHandle reload = nullptr;
    TVMFunctionHandle chat_completion = nullptr;
    TVMFunctionHandle run_background_loop = nullptr;
    TVMFunctionHandle run_background_stream_back_loop = nullptr;
    TVMFunctionHandle exit_background_loop = nullptr;
    if (!get_module_function(api, engine, "init_background_engine", &init_background_engine, error) ||
        !get_module_function(api, engine, "reload", &reload, error) ||
        !get_module_function(api, engine, "chat_completion", &chat_completion, error) ||
        !get_module_function(api, engine, "run_background_loop", &run_background_loop, error) ||
        !get_module_function(api, engine, "run_background_stream_back_loop",
                             &run_background_stream_back_loop, error) ||
        !get_module_function(api, engine, "exit_background_loop", &exit_background_loop, error)) {
        return false;
    }

    StreamCallbackState callback_state{client_sock, &api};
    TVMFunctionHandle callback_func = nullptr;
    if (api.func_create_from_cfunc(mlc_stream_callback, &callback_state, nullptr, &callback_func) !=
        0) {
        *error = "TVMFuncCreateFromCFunc failed: " + api.last_error();
        return false;
    }

    TVMValue init_args[3];
    int init_types[3] = {kTVMArgInt, kTVMArgInt, kTVMPackedFuncHandle};
    init_args[0].v_int64 = kDLOpenCL;
    init_args[1].v_int64 = 0;
    init_args[2].v_handle = callback_func;
    if (!call_tvm(api, init_background_engine, init_args, init_types, 3, &ret, &ret_type, error)) {
        *error = "init_background_engine(opencl) failed: " + *error;
        return false;
    }

    std::atomic<bool> loops_running{true};
    std::thread background_loop([&]() {
        TVMValue loop_ret;
        int loop_ret_type = 0;
        api.func_call(run_background_loop, nullptr, nullptr, 0, &loop_ret, &loop_ret_type);
        loops_running = false;
    });
    std::thread stream_loop([&]() {
        TVMValue loop_ret;
        int loop_ret_type = 0;
        api.func_call(run_background_stream_back_loop, nullptr, nullptr, 0, &loop_ret,
                      &loop_ret_type);
    });

    const char* model_lib = "qwen2_q4f16_1_2e221f430380225c03990ad24c3d030e";
    std::string engine_config = std::string("{\"model\":\"") + json_escape(model_path) +
                                "\",\"model_lib\":\"system://" + model_lib +
                                "\",\"mode\":\"interactive\"}";
    TVMValue reload_args[1];
    int reload_types[1] = {kTVMStr};
    reload_args[0].v_str = engine_config.c_str();
    write_line(client_sock, "mlc:reload " + engine_config);
    if (!call_tvm(api, reload, reload_args, reload_types, 1, &ret, &ret_type, error)) {
        TVMValue exit_ret;
        int exit_ret_type = 0;
        api.func_call(exit_background_loop, nullptr, nullptr, 0, &exit_ret, &exit_ret_type);
        if (background_loop.joinable()) background_loop.join();
        if (stream_loop.joinable()) stream_loop.join();
        *error = "reload Qwen2.5 failed: " + *error;
        return false;
    }

    std::string request =
            std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"") +
            json_escape(prompt) +
            "\"}],\"model\":\"Qwen2.5-1.5B-Instruct-q4f16_1-MLC\",\"stream\":true,"
            "\"max_tokens\":64,\"temperature\":0.7,\"top_p\":0.95,"
            "\"stream_options\":{\"include_usage\":true}}";
    std::string request_id = "avf-qwen2-request";
    TVMValue chat_args[2];
    int chat_types[2] = {kTVMStr, kTVMStr};
    chat_args[0].v_str = request.c_str();
    chat_args[1].v_str = request_id.c_str();
    write_line(client_sock, "mlc:chat_completion");
    if (!call_tvm(api, chat_completion, chat_args, chat_types, 2, &ret, &ret_type, error)) {
        TVMValue exit_ret;
        int exit_ret_type = 0;
        api.func_call(exit_background_loop, nullptr, nullptr, 0, &exit_ret, &exit_ret_type);
        if (background_loop.joinable()) background_loop.join();
        if (stream_loop.joinable()) stream_loop.join();
        *error = "chat_completion failed: " + *error;
        return false;
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!callback_state.finished && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!loops_running) {
            break;
        }
    }

    TVMValue exit_ret;
    int exit_ret_type = 0;
    api.func_call(exit_background_loop, nullptr, nullptr, 0, &exit_ret, &exit_ret_type);
    if (background_loop.joinable()) background_loop.join();
    if (stream_loop.joinable()) stream_loop.join();
    api.func_free(callback_func);
    api.mod_free(engine);

    if (callback_state.chunks.load() == 0) {
        *error = "Qwen2.5 finished without streaming text";
        return false;
    }
    return true;
}

uint64_t file_size_or_missing(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return UINT64_MAX;
    }
    return static_cast<uint64_t>(st.st_size);
}

bool regular_file_exists(const std::string& path) {
    return file_size_or_missing(path) != UINT64_MAX;
}

void handle_stat(int client_sock, const std::string& relative_path) {
    std::string root = model_storage_root();
    if (root.empty()) {
        write_line(client_sock, "error:encrypted storage unavailable");
        return;
    }
    if (!is_safe_relative_path(relative_path)) {
        write_line(client_sock, "error:unsafe path");
        return;
    }
    uint64_t size = file_size_or_missing(root + "/" + relative_path);
    if (size == UINT64_MAX) {
        write_line(client_sock, "missing");
    } else {
        write_line(client_sock, "stat:" + std::to_string(size));
    }
}

void handle_put(int client_sock, const std::string& relative_path, uint64_t size) {
    LOGI("PUT %s bytes=%llu", relative_path.c_str(),
         static_cast<unsigned long long>(size));
    std::string root = model_storage_root();
    if (root.empty()) {
        write_line(client_sock, "error:encrypted storage unavailable");
        return;
    }
    if (!is_safe_relative_path(relative_path)) {
        write_line(client_sock, "error:unsafe path");
        return;
    }
    if (!ensure_dir(root)) {
        write_line(client_sock, "error:failed to create model root");
        return;
    }

    std::string final_path = root + "/" + relative_path;
    std::string parent = dirname_of(final_path);
    if (!parent.empty() && !ensure_dir(parent)) {
        write_line(client_sock, "error:failed to create parent dir");
        return;
    }

    std::string tmp_path = final_path + ".tmp";
    int out = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
    if (out < 0) {
        write_line(client_sock, std::string("error:open failed errno=") + std::to_string(errno));
        return;
    }

    std::vector<char> buffer(kTransferBufferBytes);
    uint64_t remaining = size;
    bool ok = true;
    while (remaining > 0) {
        size_t chunk = static_cast<size_t>(
                std::min<uint64_t>(remaining, static_cast<uint64_t>(buffer.size())));
        if (!read_exact(client_sock, buffer.data(), chunk) ||
            !write_all_file(out, buffer.data(), chunk)) {
            ok = false;
            break;
        }
        remaining -= chunk;
    }

    if (ok && fsync(out) != 0) {
        ok = false;
    }
    close(out);

    if (!ok) {
        unlink(tmp_path.c_str());
        write_line(client_sock, "error:transfer failed");
        return;
    }
    if (rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        unlink(tmp_path.c_str());
        write_line(client_sock, std::string("error:rename failed errno=") + std::to_string(errno));
        return;
    }
    LOGI("PUT complete %s bytes=%llu", relative_path.c_str(),
         static_cast<unsigned long long>(size));
    write_line(client_sock, "ok:" + relative_path);
}

void handle_run(int client_sock, const std::string& prompt) {
    LOGI("Received prompt bytes=%zu", prompt.size());

    write_line(client_sock, "status:ready");
    write_line(client_sock, "backend:llama.cpp-cpu-gguf");

    std::string model_path = model_storage_root();
    if (model_path.empty()) {
        write_line(client_sock, "llama-error:encrypted storage unavailable");
    } else {
        write_line(client_sock, "model-path:" + model_path);
        std::string gguf = find_first_gguf(model_path);
        if (gguf.empty()) {
            write_line(client_sock, "llama-error:no .gguf file found");
        } else {
            std::string llama_error;
            if (!run_llama_cpp_model(prompt, gguf, client_sock, &llama_error)) {
                write_line(client_sock, "llama-error:" + llama_error);
            } else {
                write_line(client_sock, "done");
                return;
            }
        }
    }

    write_line(client_sock, "backend:fallback-embedded-ngram-lm");
    for (const std::string& token : run_embedded_model(prompt)) {
        write_line(client_sock, "token:" + token);
        usleep(35000);
    }
    write_line(client_sock, "done");
}

bool advance_openpcc_counter(uint64_t* counter, std::string* error) {
    std::string root = encrypted_storage_root();
    if (root.empty()) {
        *error = "encrypted storage unavailable";
        return false;
    }
    std::string state_dir = root + "/openpcc";
    if (!ensure_dir(state_dir)) {
        *error = "failed to create release state directory";
        return false;
    }
    std::string path = state_dir + "/release.counter";
    uint64_t current = 0;
    int in = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (in >= 0) {
        char value[32] = {};
        ssize_t size = read(in, value, sizeof(value) - 1);
        close(in);
        if (size < 0) {
            *error = "failed to read release counter";
            return false;
        }
        current = strtoull(value, nullptr, 10);
    } else if (errno != ENOENT) {
        *error = "failed to open release counter";
        return false;
    }
    if (current >= kOpenPccMaxReleases) {
        *error = "quota exhausted";
        return false;
    }
    const uint64_t next = current + 1;
    std::string tmp = path + ".tmp";
    int out = open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
    if (out < 0) {
        *error = "failed to open counter update";
        return false;
    }
    std::string encoded = std::to_string(next);
    bool ok = write_all_file(out, encoded.data(), encoded.size()) && fsync(out) == 0;
    close(out);
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        *error = "failed to commit release counter";
        return false;
    }
    *counter = next;
    return true;
}

void handle_openpcc(int client_sock, const std::string& request) {
    std::istringstream input(request);
    std::string destination;
    std::string session_id;
    input >> destination >> session_id;
    std::string prompt;
    std::getline(input, prompt);
    if (!prompt.empty() && prompt.front() == ' ') {
        prompt.erase(0, 1);
    }
    write_line(client_sock, "status:ready");
    write_line(client_sock, "backend:mock-device-model");
    write_line(client_sock, std::string("openpcc-plan-hash:") + kOpenPccPlanHash);
    if (destination != kOpenPccDestination) {
        write_line(client_sock, "release-denied:destination substitution");
        write_line(client_sock, "done");
        return;
    }
    if (session_id.empty() || prompt.empty()) {
        write_line(client_sock, "release-denied:invalid request");
        write_line(client_sock, "done");
        return;
    }

    const std::string summary = "mock:" + trim_for_echo(prompt);
    const std::string artifact =
            "{\"placement\":\"avf-pvm\",\"schema\":\"openpcc.summary.v1\","
            "\"summary\":\"" + json_escape(summary) + "\"}";
    const std::string artifact_digest = sha256_hex(artifact);
    const std::string trace =
            "{\"artifact_digest\":\"" + artifact_digest +
            "\",\"declassifier\":\"mock-device-model-v1\","
            "\"label_in\":\"synthetic.private\","
            "\"label_out\":\"synthetic.summary\",\"plan_hash\":\"" +
            kOpenPccPlanHash + "\",\"prompt_digest\":\"" + sha256_hex(prompt) +
            "\",\"stage\":\"device.mock_model\"}";
    const std::string trace_hash = sha256_hex(trace);
    const std::string account =
            "{\"plan_hash\":\"" + std::string(kOpenPccPlanHash) +
            "\",\"purpose\":\"private-assistant-demo\","
            "\"source_id\":\"synthetic:phone-demo-1\"}";
    const std::string account_key = sha256_hex(account);

    uint64_t counter = 0;
    std::string counter_error;
    if (!advance_openpcc_counter(&counter, &counter_error)) {
        write_line(client_sock, "release-denied:" + counter_error);
        write_line(client_sock, "done");
        return;
    }

    // This order is Python's canonical JSON key order. The HMAC key is a
    // testing fixture until attestation-bound provisioning is connected.
    const std::string receipt =
            "{\"account_key\":\"" + account_key +
            "\",\"artifact_digest\":\"" + artifact_digest +
            "\",\"attestation_mode\":\"avf-testing\",\"counter\":" +
            std::to_string(counter) + ",\"destination\":\"" +
            json_escape(destination) + "\",\"plan_hash\":\"" +
            kOpenPccPlanHash + "\",\"session_id\":\"" + json_escape(session_id) +
            "\",\"trace_hash\":\"" + trace_hash + "\",\"version\":1}";
    const std::string signature = hmac_sha256_hex(kOpenPccTestKey, receipt);
    write_line(client_sock, "openpcc-artifact:" + base64_encode(artifact));
    write_line(client_sock, "openpcc-receipt:" + base64_encode(receipt));
    write_line(client_sock, "openpcc-receipt-mac:" + signature);
    write_line(client_sock, "openpcc-counter:" + std::to_string(counter));
    write_line(client_sock, "done");
}

bool handle_client(int client_sock) {
    std::string line = read_prompt(client_sock);
    if (line.rfind("STAT ", 0) == 0) {
        handle_stat(client_sock, line.substr(5));
        return false;
    }
    if (line.rfind("PUT ", 0) == 0) {
        std::istringstream in(line.substr(4));
        std::string relative_path;
        uint64_t size = 0;
        if (!(in >> relative_path >> size)) {
            write_line(client_sock, "error:bad put header");
            return false;
        }
        handle_put(client_sock, relative_path, size);
        return false;
    }
    if (line.rfind("RUN ", 0) == 0) {
        handle_run(client_sock, line.substr(4));
        return true;
    }
    if (line.rfind("OPENPCC ", 0) == 0) {
        handle_openpcc(client_sock, line.substr(8));
        return false;
    }

    handle_run(client_sock, line);
    return true;
}

int run_payload() {
    LOGI("Local model payload starting");

    int sock = socket(AF_VSOCK, SOCK_STREAM, 0);
    if (sock < 0) {
        LOGE("Failed to create vsock: errno=%d", errno);
        return 2;
    }

    struct sockaddr_vm addr;
    memset(&addr, 0, sizeof(addr));
    addr.svm_family = AF_VSOCK;
    addr.svm_port = kInferencePort;
    addr.svm_cid = VMADDR_CID_ANY;

    if (bind(sock, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        LOGE("Failed to bind vsock port %u: errno=%d", kInferencePort, errno);
        close(sock);
        return 3;
    }

    if (listen(sock, 4) != 0) {
        LOGE("Failed to listen on vsock: errno=%d", errno);
        close(sock);
        return 4;
    }

    LOGI("Listening on vsock port %u", kInferencePort);
    if (NotifyReadyFn notify_ready = load_notify_ready()) {
        notify_ready();
    }

    bool should_exit = false;
    while (!should_exit) {
        struct sockaddr_vm client_addr;
        socklen_t client_addr_len = sizeof(client_addr);
        int client_sock = accept(sock, (struct sockaddr*)&client_addr, &client_addr_len);

        if (client_sock < 0) {
            LOGE("Failed to accept host connection: errno=%d", errno);
            close(sock);
            return 5;
        }

        LOGI("Host connected");
        should_exit = handle_client(client_sock);
        close(client_sock);
    }

    close(sock);
    LOGI("Local model payload finished");
    return 0;
}

}

extern "C" __attribute__((visibility("default"))) int AVmPayload_main() {
    return run_payload();
}
