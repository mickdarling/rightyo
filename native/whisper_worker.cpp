// RightyO opt-in pipe worker for whisper.cpp 1.9.4. Build separately, see docs/prototype.md.
// Only weights persist. Each request gets new decoder state, including token history.
#include "whisper.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr size_t max_pcm = 15 * 32000;
constexpr size_t max_reply = 2 * 1024 * 1024;

bool read_exact(void *buffer, size_t n) {
    auto p = static_cast<unsigned char *>(buffer);
    while (n) {
        const auto count = read(STDIN_FILENO, p, n);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        p += count;
        n -= count;
    }
    return true;
}

uint32_t little(const unsigned char *p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24);
}

template<class T> void wipe(std::vector<T> &v) {
    volatile T *p = v.data();
    for (size_t i = 0; i < v.size(); ++i) p[i] = 0;
}

// Emit just the fields consumed from --output-json-full. Preserve negative
// segment offsets for the shared validator and omit unavailable token times.
void piece(std::string &out, const std::string &text, int64_t start, int64_t end,
           bool token = false) {
    out += "{\"text\":\"";
    for (unsigned char c : text) {
        if (c < 32) {
            const char *hex = "0123456789abcdef";
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '\\' || c == '"') out += '\\';
            out += c;
        }
    }
    out += '"';
    if (!token || (start >= 0 && end >= 0)) {
        out += ",\"offsets\":{\"from\":" + std::to_string(start * 10) +
               ",\"to\":" + std::to_string(end * 10) + "}";
    }
    if (out.size() > max_reply) throw std::length_error("reply");
}

std::string decode(whisper_context *model, whisper_full_params params,
                   std::vector<unsigned char> &pcm, uint32_t id) {
    std::vector<float> audio(pcm.size() / 2);
    for (size_t i = 0; i < audio.size(); ++i) {
        const int sample = pcm[2*i] | (pcm[2*i+1] << 8);
        audio[i] = (sample >= 32768 ? sample - 65536 : sample) / 32768.0f;
    }
    wipe(pcm);
    std::unique_ptr<whisper_state, decltype(&whisper_free_state)>
        state(whisper_init_state(model), whisper_free_state);
    auto s = state.get();
    if (!s || whisper_full_with_state(model, s, params, audio.data(), audio.size())) {
        throw std::runtime_error("decode");
    }
    wipe(audio);
    std::string out = "{\"id\":" + std::to_string(id) + ",\"transcription\":[";
    const int segments = whisper_full_n_segments_from_state(s);
    if (segments < 0 || segments > 1000) throw std::length_error("segments");
    for (int i = 0; i < segments; ++i) {
        if (i) out += ',';
        const char *segment = whisper_full_get_segment_text_from_state(s, i);
        piece(out, segment ? segment : "",
              whisper_full_get_segment_t0_from_state(s, i),
              whisper_full_get_segment_t1_from_state(s, i));
        out += ",\"tokens\":[";
        const int tokens = whisper_full_n_tokens_from_state(s, i);
        if (tokens < 0 || tokens > 4000) throw std::length_error("tokens");
        for (int j = 0; j < tokens; ++j) {
            if (j) out += ',';
            auto t = whisper_full_get_token_data_from_state(s, i, j);
            const char *token = whisper_token_to_str(model, t.id);
            std::string text = token ? token : "";
            // Byte-level tokens may split one UTF-8 character. Match CLI timing.
            while (j + 1 < tokens) {
                auto next = whisper_full_get_token_data_from_state(s, i, j + 1);
                auto suffix = whisper_token_to_str(model, next.id);
                if (!suffix || (suffix[0] & 0xc0) != 0x80) break;
                text += suffix;
                if (next.t1 >= 0) t.t1 = next.t1;
                ++j;
            }
            piece(out, text, t.t0, t.t1, true);
            out += ",\"p\":" + std::to_string(t.p) + "}";
        }
        out += "]}";
    }
    out += "]}\n";
    if (out.size() > max_reply) throw std::length_error("reply");
    return out;
}
} // namespace

int main(int argc, char **argv) try {
    const rlimit no_core{0, 0};
    if (argc != 4 || setrlimit(RLIMIT_CORE, &no_core) != 0) return 1;
    const std::string version = whisper_version();
    if (version != "1.9.4" && version != "1.9.4-dev") return 1;
    auto params = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    params.greedy.best_of = whisper_full_default_params(WHISPER_SAMPLING_GREEDY).greedy.best_of;
    params.print_progress = false;
    params.token_timestamps = true;
    params.suppress_nst = true;
    params.no_context = true;
    const std::string context = argv[2];
    size_t pos = 0;
    params.n_max_text_ctx = std::stoi(context, &pos);
    if (pos != context.size()) return 1;
    params.initial_prompt = argv[3];
    if (params.n_max_text_ctx < (argv[3][0] ? 2 : 0) || params.n_max_text_ctx > 256) return 1;
    auto options = whisper_context_default_params();
    options.flash_attn = true;
    std::unique_ptr<whisper_context, decltype(&whisper_free)> model(
        whisper_init_from_file_with_params_no_state(argv[1], options), whisper_free);
    if (!model) return 1;
    // Pre-warm relies on synchronous weight loading above, before any input.
    unsigned char header[8];
    while (read_exact(header, sizeof header)) {
        const auto size = little(header + 4);
        if (!size || (size & 1) || size > max_pcm) return 1;
        std::vector<unsigned char> pcm(size);
        if (!read_exact(pcm.data(), size)) return 1;
        const auto reply = decode(model.get(), params, pcm, little(header));
        size_t sent = 0;
        while (sent < reply.size()) {
            const auto n = write(STDOUT_FILENO, reply.data() + sent, reply.size() - sent);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return 1;
            sent += n;
        }
    }
    return 0;
} catch (...) {
    return 1;
}
