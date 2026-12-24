#include "chime_voice_host.hpp"

#include "json.hpp"

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>

#ifndef CHIME_VOICE_WORKER_PATH
#define CHIME_VOICE_WORKER_PATH ""
#endif
#ifndef CHIME_REWRITE_WORKER_PATH
#define CHIME_REWRITE_WORKER_PATH ""
#endif

namespace chime {
namespace {

using Clock = std::chrono::steady_clock;

std::string envString(const char *name) {
    const char *value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

bool isExecutableFile(const std::string &path) {
    return !path.empty() && access(path.c_str(), X_OK) == 0;
}

std::string findInPath(const std::string &name) {
    if (name.empty()) {
        return {};
    }
    if (name.find('/') != std::string::npos) {
        return isExecutableFile(name) ? name : std::string();
    }
    const std::string pathEnv = envString("PATH");
    std::size_t start = 0;
    while (start <= pathEnv.size()) {
        const std::size_t sep = pathEnv.find(':', start);
        const std::string dir = sep == std::string::npos ? pathEnv.substr(start)
                                                         : pathEnv.substr(start, sep - start);
        if (!dir.empty()) {
            const std::string candidate = dir + "/" + name;
            if (isExecutableFile(candidate)) {
                return candidate;
            }
        }
        if (sep == std::string::npos) {
            break;
        }
        start = sep + 1;
    }
    return {};
}

std::string userDataDir() {
    const std::string xdg = envString("XDG_DATA_HOME");
    if (!xdg.empty()) {
        return xdg + "/chime";
    }
    const std::string home = envString("HOME");
    if (!home.empty()) {
        return home + "/.local/share/chime";
    }
    return {};
}

std::string trimWhitespace(std::string value) {
    const auto notSpace = [](unsigned char ch) { return ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r'; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), notSpace));
    value.erase(std::find_if(value.rbegin(), value.rend(), notSpace).base(), value.end());
    return value;
}

std::string jsonQuote(const std::string &text) {
    std::string out;
    out.reserve(text.size() + 8);
    out.push_back('"');
    for (const unsigned char ch : text) {
        switch (ch) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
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
            if (ch < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                out += buf;
            } else {
                out.push_back(static_cast<char>(ch));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

bool writeAll(int fd, const std::string &payload) {
    if (fd < 0) {
        return false;
    }
    sigset_t blockSet;
    sigset_t oldSet;
    sigemptyset(&blockSet);
    sigaddset(&blockSet, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &blockSet, &oldSet);
    bool ok = true;
    std::size_t offset = 0;
    while (offset < payload.size()) {
        const ssize_t n = ::write(fd, payload.data() + offset, payload.size() - offset);
        if (n > 0) {
            offset += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        ok = false;
        if (n < 0 && errno == EPIPE) {
            timespec ts{0, 0};
            sigtimedwait(&blockSet, nullptr, &ts);
        }
        break;
    }
    pthread_sigmask(SIG_SETMASK, &oldSet, nullptr);
    return ok;
}

void killAndReap(pid_t pid) {
    if (pid <= 0) {
        return;
    }
    int status = 0;
    if (waitpid(pid, &status, WNOHANG) == pid) {
        return;
    }
    ::kill(pid, SIGTERM);
    for (int i = 0; i < 15; ++i) {
        if (waitpid(pid, &status, WNOHANG) == pid) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ::kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
}

// ---------------------------------------------------------------------------
// Voice hotkey matching.
// ---------------------------------------------------------------------------

enum class HotkeyKind {
    None,
    CtrlLeft,
    CtrlRight,
    CtrlAny,
    AltLeft,
    AltRight,
    AltAny,
    ShiftLeft,
    ShiftRight,
    ShiftAny,
};

HotkeyKind parseHotkey(std::string rule) {
    std::transform(rule.begin(), rule.end(), rule.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (rule == "left_control" || rule == "control_left" || rule == "left_ctrl") {
        return HotkeyKind::CtrlLeft;
    }
    if (rule == "right_control" || rule == "control_right" || rule == "right_ctrl") {
        return HotkeyKind::CtrlRight;
    }
    if (rule == "both_control" || rule == "any_control" || rule == "control") {
        return HotkeyKind::CtrlAny;
    }
    if (rule == "left_alt" || rule == "alt_left" || rule == "left_option" ||
        rule == "option_left") {
        return HotkeyKind::AltLeft;
    }
    if (rule == "right_alt" || rule == "alt_right" || rule == "right_option" ||
        rule == "option_right") {
        return HotkeyKind::AltRight;
    }
    if (rule == "both_alt" || rule == "any_alt" || rule == "any_option" || rule == "alt") {
        return HotkeyKind::AltAny;
    }
    if (rule == "left_shift" || rule == "shift_left") {
        return HotkeyKind::ShiftLeft;
    }
    if (rule == "right_shift" || rule == "shift_right") {
        return HotkeyKind::ShiftRight;
    }
    if (rule == "both_shift" || rule == "any_shift" || rule == "shift") {
        return HotkeyKind::ShiftAny;
    }
    return HotkeyKind::None;
}

bool hotkeyMatches(HotkeyKind kind, VoicePhysicalKey key) {
    switch (kind) {
    case HotkeyKind::CtrlLeft:
        return key == VoicePhysicalKey::ControlLeft;
    case HotkeyKind::CtrlRight:
        return key == VoicePhysicalKey::ControlRight;
    case HotkeyKind::CtrlAny:
        return key == VoicePhysicalKey::ControlLeft || key == VoicePhysicalKey::ControlRight;
    case HotkeyKind::AltLeft:
        return key == VoicePhysicalKey::AltLeft;
    case HotkeyKind::AltRight:
        return key == VoicePhysicalKey::AltRight;
    case HotkeyKind::AltAny:
        return key == VoicePhysicalKey::AltLeft || key == VoicePhysicalKey::AltRight;
    case HotkeyKind::ShiftLeft:
        return key == VoicePhysicalKey::ShiftLeft;
    case HotkeyKind::ShiftRight:
        return key == VoicePhysicalKey::ShiftRight;
    case HotkeyKind::ShiftAny:
        return key == VoicePhysicalKey::ShiftLeft || key == VoicePhysicalKey::ShiftRight;
    case HotkeyKind::None:
        return false;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Microphone capture child -> temporary raw S16LE 16 kHz mono file.
// ---------------------------------------------------------------------------

struct CaptureSpec {
    bool useShell = false;
    std::vector<std::string> args;
};

bool resolveCaptureSpec(CaptureSpec *out) {
    const std::string overrideCmd = envString("CHIME_AUDIO_CAPTURE_CMD");
    if (!overrideCmd.empty()) {
        out->useShell = true;
        out->args = {"/bin/sh", "-c", overrideCmd};
        return true;
    }
    if (!findInPath("parec").empty()) {
        out->useShell = false;
        out->args = {"parec", "--format=s16le", "--rate=16000", "--channels=1",
                     "--latency-msec=20"};
        return true;
    }
    if (!findInPath("arecord").empty()) {
        out->useShell = false;
        out->args = {"arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"};
        return true;
    }
    if (!findInPath("pw-record").empty()) {
        out->useShell = false;
        out->args = {"pw-record", "--format", "s16", "--rate", "16000", "--channels", "1", "-"};
        return true;
    }
    return false;
}

pid_t spawnCapture(const CaptureSpec &spec, const std::string &path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        return -1;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(fd);
        return -1;
    }
    if (pid == 0) {
        ::dup2(fd, STDOUT_FILENO);
        ::close(fd);
        const int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        std::vector<char *> argv;
        argv.reserve(spec.args.size() + 1);
        for (const std::string &arg : spec.args) {
            argv.push_back(const_cast<char *>(arg.c_str()));
        }
        argv.push_back(nullptr);
        if (spec.useShell) {
            ::execv("/bin/sh", argv.data());
        } else {
            ::execvp(argv[0], argv.data());
        }
        ::_exit(127);
    }
    ::close(fd);
    return pid;
}

/// Reads newly appended 16 kHz S16LE mono PCM bytes from `path` starting at `startOffset`,
/// appending normalized f32 samples to `samples` until `maxSamples` is reached. Returns the new
/// byte offset so callers can stream a growing capture file incrementally.
std::uint64_t readPcmFromFile(const std::string &path, std::uint64_t startOffset,
                              std::vector<float> &samples, std::size_t maxSamples) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return startOffset;
    }
    in.seekg(static_cast<std::streamoff>(startOffset), std::ios::beg);
    if (!in) {
        return startOffset;
    }
    constexpr std::size_t kChunkBytes = 8192;
    std::vector<unsigned char> buf(kChunkBytes);
    std::uint64_t offset = startOffset;
    while (in && samples.size() < maxSamples) {
        in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got <= 0) {
            break;
        }
        // Only consume complete 16-bit samples; leave any trailing odd byte for the next read.
        const std::size_t whole = static_cast<std::size_t>(got) & ~std::size_t{1};
        offset += whole;
        in.seekg(-(got - static_cast<std::streamsize>(whole)), std::ios::cur);
        const std::size_t pairs = whole / 2;
        for (std::size_t i = 0; i < pairs && samples.size() < maxSamples; ++i) {
            const auto lo = static_cast<std::uint16_t>(buf[i * 2]);
            const auto hi = static_cast<std::uint16_t>(buf[i * 2 + 1]) << 8U;
            const auto raw = static_cast<std::int16_t>(lo | hi);
            samples.push_back(static_cast<float>(raw) / 32768.0F);
        }
        if (whole < static_cast<std::size_t>(got)) {
            break;
        }
    }
    return offset;
}

// ---------------------------------------------------------------------------
// Short-lived command output helper (primary selection, custom commands).
// ---------------------------------------------------------------------------

struct CommandResult {
    bool started = false;
    bool ok = false;
    std::string output;
};

CommandResult runCommand(const std::vector<std::string> &args, int timeoutMs,
                         std::size_t maxBytes = 65536) {
    CommandResult result;
    if (args.empty()) {
        return result;
    }
    int pipeFds[2];
    if (::pipe(pipeFds) != 0) {
        return result;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipeFds[0]);
        ::close(pipeFds[1]);
        return result;
    }
    if (pid == 0) {
        ::dup2(pipeFds[1], STDOUT_FILENO);
        ::close(pipeFds[0]);
        ::close(pipeFds[1]);
        const int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        std::vector<char *> argv;
        argv.reserve(args.size() + 1);
        for (const std::string &arg : args) {
            argv.push_back(const_cast<char *>(arg.c_str()));
        }
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    result.started = true;
    ::close(pipeFds[1]);
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
    bool timedOut = false;
    char buffer[2048];
    while (result.output.size() < maxBytes) {
        const auto now = Clock::now();
        if (now >= deadline) {
            timedOut = true;
            break;
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        pollfd pfd{pipeFds[0], POLLIN, 0};
        const int ready = ::poll(&pfd, 1, static_cast<int>(std::max<long long>(1, remaining)));
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (ready == 0) {
            timedOut = true;
            break;
        }
        if ((pfd.revents & POLLIN) != 0) {
            const ssize_t n = ::read(pipeFds[0], buffer, sizeof(buffer));
            if (n > 0) {
                result.output.append(buffer, static_cast<std::size_t>(n));
                continue;
            }
            break;
        }
        if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
            break;
        }
    }
    ::close(pipeFds[0]);
    int status = 0;
    if (timedOut) {
        ::kill(pid, SIGTERM);
        for (int i = 0; i < 10; ++i) {
            if (waitpid(pid, &status, WNOHANG) == pid) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (waitpid(pid, &status, WNOHANG) == 0) {
            ::kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
        }
    } else {
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
    result.ok = !timedOut && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    return result;
}

std::string readPrimarySelection() {
    const std::string overrideCmd = envString("CHIME_PRIMARY_SELECTION_CMD");
    std::vector<std::vector<std::string>> candidates;
    if (!overrideCmd.empty()) {
        candidates.push_back({"/bin/sh", "-c", overrideCmd});
    } else {
        if (!findInPath("wl-paste").empty()) {
            candidates.push_back({"wl-paste", "--primary", "--no-newline"});
        }
        if (!findInPath("xclip").empty()) {
            candidates.push_back({"xclip", "-selection", "primary", "-o"});
        }
        if (!findInPath("xsel").empty()) {
            candidates.push_back({"xsel", "--primary", "--output"});
        }
    }
    for (const auto &args : candidates) {
        CommandResult res = runCommand(args, 350, 131072);
        if (res.started && res.ok) {
            std::string text = trimWhitespace(res.output);
            if (!text.empty()) {
                return text;
            }
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Warm fixed-length-NDJSON rewrite worker.
// ---------------------------------------------------------------------------

class RewriteProcess {
public:
    RewriteProcess() = default;
    ~RewriteProcess() { stop(true); }

    RewriteProcess(const RewriteProcess &) = delete;
    RewriteProcess &operator=(const RewriteProcess &) = delete;

    void stop(bool force) {
        if (out_ != nullptr) {
            std::fclose(out_);
            out_ = nullptr;
        }
        if (inFd_ >= 0) {
            ::close(inFd_);
            inFd_ = -1;
        }
        if (pid_ > 0) {
            if (force) {
                killAndReap(pid_);
            } else {
                ::kill(pid_, SIGTERM);
                int status = 0;
                for (int i = 0; i < 10; ++i) {
                    if (waitpid(pid_, &status, WNOHANG) == pid_) {
                        pid_ = -1;
                        return;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                killAndReap(pid_);
            }
            pid_ = -1;
        }
    }

    bool ensureLoaded(const std::string &executable, const std::string &modelDir,
                      std::uint64_t idleTimeoutSecs,
                      const std::atomic<bool> &cancelFlag, std::string *error) {
        if (pid_ > 0 && loadedDir_ == modelDir) {
            return true;
        }
        stop(true);
        const std::filesystem::path rewriteDir(modelDir);
        const bool hasRewriteConfig = std::filesystem::is_regular_file(rewriteDir / "config.json");
        const bool hasRewriteModel =
            std::filesystem::is_regular_file(rewriteDir / "model.safetensors");
        if (!hasRewriteConfig || !hasRewriteModel) {
            if (error != nullptr) {
                const std::string missing =
                    !hasRewriteConfig
                        ? (!hasRewriteModel ? "config.json, model.safetensors" : "config.json")
                        : "model.safetensors";
                *error = "改写模型未安装或不完整: " + modelDir + "（缺少 " + missing +
                         "）；请运行 packaging/linux/install-models.sh --set rewrite 或设置 "
                         "CHIME_REWRITE_MODEL_DIR";
            }
            return false;
        }
        if (executable.empty()) {
            if (error != nullptr) {
                *error = "找不到 rewrite worker 可执行文件 chime-rewrite-worker；请重新安装 Chime "
                         "或设置 CHIME_REWRITE_WORKER";
            }
            return false;
        }
        int inPipe[2];
        int outPipe[2];
        if (::pipe(inPipe) != 0) {
            if (error != nullptr) {
                *error = "无法创建 rewrite worker 管道";
            }
            return false;
        }
        if (::pipe(outPipe) != 0) {
            ::close(inPipe[0]);
            ::close(inPipe[1]);
            if (error != nullptr) {
                *error = "无法创建 rewrite worker 管道";
            }
            return false;
        }
        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(inPipe[0]);
            ::close(inPipe[1]);
            ::close(outPipe[0]);
            ::close(outPipe[1]);
            if (error != nullptr) {
                *error = "无法启动 rewrite worker";
            }
            return false;
        }
        if (pid == 0) {
            ::dup2(inPipe[0], STDIN_FILENO);
            ::dup2(outPipe[1], STDOUT_FILENO);
            ::close(inPipe[0]);
            ::close(inPipe[1]);
            ::close(outPipe[0]);
            ::close(outPipe[1]);
            const int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
            const std::string timeoutArg = std::to_string(idleTimeoutSecs);
            ::execl(executable.c_str(), executable.c_str(), "--idle-timeout", timeoutArg.c_str(),
                    static_cast<char *>(nullptr));
            ::_exit(127);
        }
        ::close(inPipe[0]);
        ::close(outPipe[1]);
        pid_ = pid;
        inFd_ = inPipe[1];
        out_ = ::fdopen(outPipe[0], "r");
        if (out_ == nullptr) {
            stop(true);
            if (error != nullptr) {
                *error = "无法读取 rewrite worker 输出";
            }
            return false;
        }
        // Avoid stdio read-ahead: `waitForLine` polls the underlying descriptor between
        // `getline` calls, so buffered extra lines (e.g. delta + done in one write) would make
        // poll wait for data that is already sitting in userspace memory.
        std::setvbuf(out_, nullptr, _IONBF, 0);
        const std::string loadCmd =
            "{\"type\":\"load\",\"model_dir\":" + jsonQuote(modelDir) + "}\n";
        if (!writeAll(inFd_, loadCmd)) {
            stop(true);
            if (error != nullptr) {
                *error = "无法向 rewrite worker 发送加载指令";
            }
            return false;
        }
        std::string line;
        if (!waitForLine(true, cancelFlag, 600000, &line) || line.empty()) {
            stop(true);
            if (error != nullptr) {
                *error = "rewrite worker 加载超时或已退出；请检查改写模型是否完整 "
                         "(CHIME_REWRITE_MODEL_DIR)";
            }
            return false;
        }
        auto parsed = json::parse(line);
        if (!parsed || !parsed->isObject()) {
            stop(true);
            if (error != nullptr) {
                *error = "rewrite worker 返回了无效响应";
            }
            return false;
        }
        const std::string type = parsed->stringOr("type");
        if (type != "ready") {
            if (error != nullptr) {
                *error = parsed->stringOr("message", "rewrite worker 加载失败");
            }
            stop(true);
            return false;
        }
        loadedDir_ = modelDir;
        return true;
    }

    bool rewrite(const std::string &selected, const std::string &instruction,
                 const std::atomic<bool> &cancelFlag, std::string *outText, std::string *error) {
        if (pid_ <= 0 || inFd_ < 0 || out_ == nullptr) {
            if (error != nullptr) {
                *error = "rewrite worker 未启动";
            }
            return false;
        }
        ++requestId_;
        const std::string cmd = "{\"type\":\"rewrite\",\"request_id\":" +
                                std::to_string(requestId_) + ",\"selected_text\":" +
                                jsonQuote(selected) + ",\"instruction\":" +
                                jsonQuote(instruction) + "}\n";
        if (!writeAll(inFd_, cmd)) {
            stop(true);
            if (error != nullptr) {
                *error = "rewrite worker 已退出";
            }
            return false;
        }
        for (;;) {
            std::string line;
            if (!waitForLine(false, cancelFlag, 300000, &line)) {
                stop(true);
                if (error != nullptr) {
                    *error = cancelFlag.load() ? "改写已取消" : "rewrite worker 超时或退出";
                }
                return false;
            }
            auto parsed = json::parse(line);
            if (!parsed || !parsed->isObject()) {
                continue;
            }
            const std::string type = parsed->stringOr("type");
            const auto reqId = parsed->uintOr("request_id", 0);
            if (reqId != 0 && reqId != requestId_) {
                continue;
            }
            if (type == "delta") {
                continue;
            }
            if (type == "done") {
                if (outText != nullptr) {
                    *outText = parsed->stringOr("final_text");
                }
                return true;
            }
            if (type == "cancelled") {
                if (error != nullptr) {
                    *error = "改写已取消";
                }
                return false;
            }
            if (type == "error") {
                if (error != nullptr) {
                    *error = parsed->stringOr("message", "改写失败");
                }
                return false;
            }
        }
    }

private:
    bool waitForLine(bool acceptReady, const std::atomic<bool> &cancelFlag, int timeoutMs,
                     std::string *line) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
        const int fd = ::fileno(out_);
        for (;;) {
            if (cancelFlag.load()) {
                return false;
            }
            const auto now = Clock::now();
            if (now >= deadline) {
                return false;
            }
            const auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            pollfd pfd{fd, POLLIN, 0};
            const int ready =
                ::poll(&pfd, 1, static_cast<int>(std::min<long long>(150, std::max<long long>(1, remaining))));
            if (ready < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (ready == 0) {
                // For the initial load, tolerate unrelated lines and keep waiting for `ready`.
                (void)acceptReady;
                continue;
            }
            char *buf = nullptr;
            std::size_t cap = 0;
            const ssize_t n = ::getline(&buf, &cap, out_);
            if (n <= 0) {
                std::free(buf);
                return false;
            }
            *line = trimWhitespace(std::string(buf, static_cast<std::size_t>(n)));
            std::free(buf);
            auto parsed = json::parse(*line);
            if (!parsed || !parsed->isObject()) {
                continue;
            }
            const std::string type = parsed->stringOr("type");
            if (acceptReady) {
                if (type == "ready" || type == "error") {
                    return true;
                }
                continue;
            }
            if (type == "delta") {
                continue;
            }
            return true;
        }
    }

    pid_t pid_ = -1;
    int inFd_ = -1;
    FILE *out_ = nullptr;
    std::string loadedDir_;
    std::uint64_t requestId_ = 0;
};

} // namespace

// ---------------------------------------------------------------------------
// ChimeVoiceHost::Impl
// ---------------------------------------------------------------------------

struct ChimeVoiceHost::Impl {
    ChimeBridge *bridge = nullptr;
    std::function<void()> wake;

    std::mutex mu;
    std::condition_variable cv;
    bool startRequested = false;
    bool stopRequested = false;
    bool cancelRequested = false;
    bool shutdownRequested = false;
    std::atomic<bool> active{false};
    std::atomic<bool> cancelFlag{false};
    std::deque<VoiceHostEvent> events;
    std::thread thread;
    std::string lastStatus;

    Impl(ChimeBridge *b, std::function<void()> w) : bridge(b), wake(std::move(w)) {
        thread = std::thread([this]() { run(); });
    }

    ~Impl() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (shutdownRequested) {
                return;
            }
            shutdownRequested = true;
            cancelRequested = true;
            stopRequested = true;
        }
        cancelFlag.store(true);
        if (bridge != nullptr) {
            bridge->voiceCancel();
        }
        cv.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
    }

    void pushEvent(VoiceHostEventKind kind, const std::string &text) {
        {
            std::lock_guard<std::mutex> lock(mu);
            events.push_back(VoiceHostEvent{kind, text});
        }
        if (wake) {
            wake();
        }
    }

    void pushStatus(const std::string &text) {
        if (text == lastStatus) {
            return;
        }
        lastStatus = text;
        pushEvent(VoiceHostEventKind::Status, text);
    }

    bool handleHotkey(VoicePhysicalKey key, bool pressed) {
        if (bridge == nullptr) {
            return false;
        }
        const VoiceConfigView cfg = bridge->getVoiceConfig();
        const HotkeyKind rule = parseHotkey(cfg.linux_hotkey);
        if (!cfg.enabled || !hotkeyMatches(rule, key)) {
            return false;
        }
        if (pressed) {
            if (active.load()) {
                return true;
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                if (shutdownRequested) {
                    return false;
                }
                active.store(true);
                startRequested = true;
                stopRequested = false;
                cancelRequested = false;
                cancelFlag.store(false);
            }
            cv.notify_all();
            return true;
        }
        if (active.load()) {
            {
                std::lock_guard<std::mutex> lock(mu);
                stopRequested = true;
            }
            cv.notify_all();
            return true;
        }
        return false;
    }

    void requestStop() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopRequested = true;
        }
        cv.notify_all();
    }

    void cancel() {
        {
            std::lock_guard<std::mutex> lock(mu);
            cancelRequested = true;
        }
        cancelFlag.store(true);
        if (bridge != nullptr) {
            bridge->voiceCancel();
        }
        cv.notify_all();
    }

    std::vector<VoiceHostEvent> drainEvents() {
        std::vector<VoiceHostEvent> out;
        std::lock_guard<std::mutex> lock(mu);
        while (!events.empty()) {
            out.push_back(std::move(events.front()));
            events.pop_front();
        }
        return out;
    }

    void finishSession(bool emitIdle) {
        if (bridge != nullptr) {
            bridge->voiceEnd();
        }
        if (emitIdle) {
            pushEvent(VoiceHostEventKind::Idle, {});
        }
        active.store(false);
        startRequested = false;
        stopRequested = false;
        cancelRequested = false;
        cancelFlag.store(false);
        lastStatus.clear();
    }

    std::string resolveVoiceWorker() const {
        return ChimeVoiceHost::resolveWorkerExecutable("CHIME_VOICE_WORKER",
                                                       CHIME_VOICE_WORKER_PATH,
                                                       "chime-voice-worker");
    }

    std::string resolveRewriteWorker() const {
        return ChimeVoiceHost::resolveWorkerExecutable("CHIME_REWRITE_WORKER",
                                                       CHIME_REWRITE_WORKER_PATH,
                                                       "chime-rewrite-worker");
    }

    void run() {
        RewriteProcess rewriteProcess;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [this]() {
                    return shutdownRequested || startRequested;
                });
                if (shutdownRequested) {
                    break;
                }
                startRequested = false;
                stopRequested = false;
                cancelRequested = false;
            }
            cancelFlag.store(false);
            runSession(rewriteProcess);
        }
        rewriteProcess.stop(true);
    }

    void runSession(RewriteProcess &rewriteProcess) {
        const VoiceConfigView cfg = bridge->getVoiceConfig();
        if (!cfg.enabled) {
            finishSession(true);
            return;
        }
        const auto fail = [this](const std::string &message) {
            pushEvent(VoiceHostEventKind::Error, message);
            finishSession(false);
        };

        CaptureSpec captureSpec;
        if (!resolveCaptureSpec(&captureSpec)) {
            fail("未找到音频录制工具 (parec/arecord/pw-record)；请安装 PipeWire/PulseAudio/ALSA "
                 "录音工具，或设置 CHIME_AUDIO_CAPTURE_CMD");
            return;
        }
        const std::string primarySelection = readPrimarySelection();
        const bool rewriteMode = !primarySelection.empty();

        const std::string voiceModelDir = ChimeVoiceHost::resolveVoiceModelDir();
        const std::filesystem::path voiceDir(voiceModelDir);
        const bool hasVoiceConfig = std::filesystem::is_regular_file(voiceDir / "voice_config.json");
        const bool hasVoiceModel = std::filesystem::is_regular_file(voiceDir / "model.safetensors");
        if (!hasVoiceConfig || !hasVoiceModel) {
            const std::string missing =
                !hasVoiceConfig
                    ? (!hasVoiceModel ? "voice_config.json, model.safetensors" : "voice_config.json")
                    : "model.safetensors";
            fail("语音模型未安装或不完整: " + voiceModelDir + "（缺少 " + missing +
                 "）；请运行 packaging/linux/install-models.sh --set voice 或设置 "
                 "CHIME_VOICE_MODEL_DIR");
            return;
        }
        const std::string voiceWorker = resolveVoiceWorker();
        if (voiceWorker.empty()) {
            fail("找不到语音推理程序 chime-voice-worker；请重新安装或设置 CHIME_VOICE_WORKER");
            return;
        }

        std::string tempDir = envString("XDG_RUNTIME_DIR");
        if (tempDir.empty()) {
            tempDir = "/tmp";
        } else {
            tempDir += "/chime";
            std::error_code ec;
            std::filesystem::create_directories(tempDir, ec);
            if (ec) {
                tempDir = "/tmp";
            }
        }
        std::string tempTemplate = tempDir + "/chime-voice-XXXXXX";
        std::vector<char> tempBuf(tempTemplate.begin(), tempTemplate.end());
        tempBuf.push_back('\0');
        const int tempFd = ::mkstemp(tempBuf.data());
        if (tempFd < 0) {
            fail("无法创建录音临时文件");
            return;
        }
        ::close(tempFd);
        const std::string audioPath(tempBuf.data());

        pid_t capturePid = spawnCapture(captureSpec, audioPath);
        if (capturePid <= 0) {
            ::unlink(audioPath.c_str());
            fail("无法启动音频采集");
            return;
        }

        const std::uint64_t maxRecordSecs = std::clamp<std::uint64_t>(cfg.max_record_secs, 10, 1800);
        const std::uint64_t idleTimeout =
            cfg.auto_unload_idle ? std::clamp<std::uint64_t>(cfg.idle_unload_minutes, 1, 1440) * 60
                                 : 0;
        bridge->voiceSetIdleTimeout(idleTimeout);
        std::string startErr;
        if (!bridge->voiceStart(voiceWorker, voiceModelDir, /*system_prompt*/ std::string(),
                                /*prev_commit*/ std::string(), cfg.live_preview,
                                maxRecordSecs, cfg.output_style, &startErr)) {
            killAndReap(capturePid);
            ::unlink(audioPath.c_str());
            fail(startErr.empty() ? "无法启动语音会话" : startErr);
            return;
        }
        if (cfg.linux_hotkey.empty()) {
            // Config is read-only here; unreachable because handleHotkey matched a rule.
        }
        pushStatus("语音录音中…");
        const auto recordStart = Clock::now();
        bool recordingCancelled = false;
        auto lastStatusUpdate = recordStart;
        const std::size_t maxSamples = static_cast<std::size_t>(maxRecordSecs) * 16000;
        std::vector<float> pcm;
        std::uint64_t pcmReadOffset = 0;
        std::string lastPreviewText;
        std::size_t pushedSamples = 0;
        auto pumpCapture = [&]() {
            pcmReadOffset = readPcmFromFile(audioPath, pcmReadOffset, pcm, maxSamples);
            constexpr std::size_t kPushChunk = 16000;
            while (pushedSamples < pcm.size()) {
                const std::size_t count = std::min(kPushChunk, pcm.size() - pushedSamples);
                bridge->voicePushPcm(pcm.data() + pushedSamples, count);
                pushedSamples += count;
            }
        };
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait_for(lock, std::chrono::milliseconds(60), [this]() {
                    return stopRequested || cancelRequested || shutdownRequested;
                });
                if (shutdownRequested || cancelRequested || cancelFlag.load()) {
                    recordingCancelled = true;
                }
                if (stopRequested) {
                    stopRequested = false;
                    if (!recordingCancelled) {
                        break;
                    }
                }
            }
            if (recordingCancelled) {
                break;
            }
            pumpCapture();
            if (cfg.live_preview) {
                const VoiceSnapshotView live = bridge->voiceTakeSnapshot();
                if (!live.text.empty() && live.text != lastPreviewText) {
                    lastPreviewText = live.text;
                    pushEvent(VoiceHostEventKind::Preview, live.text);
                }
            }
            const auto now = Clock::now();
            const auto elapsedMs =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - recordStart).count();
            if (elapsedMs >= static_cast<long long>(maxRecordSecs) * 1000LL) {
                break;
            }
            if (now - lastStatusUpdate >= std::chrono::milliseconds(250)) {
                lastStatusUpdate = now;
                const auto secs = static_cast<int>(elapsedMs / 1000);
                if (lastPreviewText.empty() || !cfg.live_preview) {
                    pushStatus("语音录音中… " + std::to_string(secs) + "s");
                }
            }
        }
        killAndReap(capturePid);
        capturePid = -1;
        if (recordingCancelled) {
            ::unlink(audioPath.c_str());
            bridge->voiceCancel();
            finishSession(true);
            return;
        }
        pumpCapture();
        ::unlink(audioPath.c_str());
        if (pcm.empty()) {
            bridge->voiceCancel();
            const auto heldMs =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - recordStart)
                    .count();
            if (heldMs < 300) {
                // A stray tap on the voice hotkey should not surface a microphone error.
                finishSession(true);
                return;
            }
            fail("未采集到麦克风音频，请检查录音工具、输入设备或麦克风权限");
            return;
        }
        pushStatus("语音识别中…");
        bridge->voiceStop();

        VoiceSnapshotView snapshot;
        bool cancelledDuringDecode = false;
        bool statusLoadingShown = false;
        const auto decodeDeadline =
            Clock::now() + std::chrono::seconds(static_cast<long long>(maxRecordSecs) + 600);
        for (;;) {
            if (cancelFlag.load() || Clock::now() > decodeDeadline) {
                cancelledDuringDecode = true;
                if (Clock::now() > decodeDeadline) {
                    pushEvent(VoiceHostEventKind::Error, "语音识别超时");
                }
                break;
            }
            snapshot = bridge->voiceTakeSnapshot();
            if (snapshot.state == "done" || snapshot.state == "cancelled" ||
                snapshot.state == "idle") {
                break;
            }
            if (snapshot.loading_model && !statusLoadingShown) {
                statusLoadingShown = true;
                pushStatus("正在加载语音模型…");
            } else if (!snapshot.loading_model && statusLoadingShown) {
                pushStatus("语音识别中…");
            }
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait_for(lock, std::chrono::milliseconds(80), [this]() {
                    return cancelRequested || shutdownRequested;
                });
            }
        }
        if (cancelledDuringDecode) {
            bridge->voiceCancel();
            finishSession(true);
            return;
        }
        if (snapshot.state != "done") {
            finishSession(true);
            return;
        }
        if (snapshot.has_error && !snapshot.error.empty()) {
            fail(snapshot.error);
            return;
        }
        const std::string spoken = trimWhitespace(snapshot.text);
        if (snapshot.noop || spoken.empty()) {
            finishSession(true);
            return;
        }
        if (rewriteMode) {
            pushStatus("语音改写中…");
            const std::string rewriteModelDir = ChimeVoiceHost::resolveRewriteModelDir();
            const std::string rewriteWorker = resolveRewriteWorker();
            std::string rewriteErr;
            if (!rewriteProcess.ensureLoaded(rewriteWorker, rewriteModelDir, idleTimeout,
                                             cancelFlag, &rewriteErr)) {
                fail(rewriteErr.empty() ? "改写模型加载失败" : rewriteErr);
                return;
            }
            std::string rewritten;
            if (!rewriteProcess.rewrite(primarySelection, spoken, cancelFlag, &rewritten,
                                        &rewriteErr)) {
                if (cancelFlag.load()) {
                    finishSession(true);
                    return;
                }
                fail(rewriteErr.empty() ? "语音改写失败" : rewriteErr);
                return;
            }
            if (rewritten.empty()) {
                finishSession(true);
                return;
            }
            finishSession(false);
            pushEvent(VoiceHostEventKind::Commit, rewritten);
            return;
        }
        finishSession(false);
        pushEvent(VoiceHostEventKind::Commit, spoken);
    }
};

ChimeVoiceHost::ChimeVoiceHost(ChimeBridge *bridge, std::function<void()> wake_callback)
    : impl_(std::make_unique<Impl>(bridge, std::move(wake_callback))) {}

ChimeVoiceHost::~ChimeVoiceHost() {
    if (impl_) {
        impl_->shutdown();
    }
}

bool ChimeVoiceHost::handleHotkey(VoicePhysicalKey key, bool pressed) {
    return impl_ && impl_->handleHotkey(key, pressed);
}

void ChimeVoiceHost::requestStop() {
    if (impl_) {
        impl_->requestStop();
    }
}

void ChimeVoiceHost::cancel() {
    if (impl_) {
        impl_->cancel();
    }
}

void ChimeVoiceHost::shutdown() {
    if (impl_) {
        impl_->shutdown();
    }
}

bool ChimeVoiceHost::active() const {
    return impl_ && impl_->active.load();
}

std::vector<VoiceHostEvent> ChimeVoiceHost::drainEvents() {
    if (!impl_) {
        return {};
    }
    return impl_->drainEvents();
}

std::string ChimeVoiceHost::resolveWorkerExecutable(const char *env_name,
                                                    const char *compiled_path,
                                                    const char *basename) {
    const std::string overridePath = env_name == nullptr ? std::string() : envString(env_name);
    if (isExecutableFile(overridePath)) {
        return overridePath;
    }
    const std::string compiled = compiled_path == nullptr ? std::string() : compiled_path;
    if (isExecutableFile(compiled)) {
        return compiled;
    }
    return findInPath(basename == nullptr ? std::string() : basename);
}

std::string ChimeVoiceHost::resolveVoiceModelDir() {
    const std::string overrideDir = envString("CHIME_VOICE_MODEL_DIR");
    if (!overrideDir.empty()) {
        return overrideDir;
    }
    const std::string data = userDataDir();
    return data.empty() ? std::string() : data + "/models/voice";
}

std::string ChimeVoiceHost::resolveRewriteModelDir() {
    const std::string overrideDir = envString("CHIME_REWRITE_MODEL_DIR");
    if (!overrideDir.empty()) {
        return overrideDir;
    }
    const std::string data = userDataDir();
    return data.empty() ? std::string() : data + "/models/rewrite";
}

} // namespace chime
