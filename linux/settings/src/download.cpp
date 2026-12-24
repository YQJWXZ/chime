#include "download.hpp"

#include <glib.h>
#include <libsoup/soup.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace chime::settings {
namespace {

struct RemoteFile {
    std::string url;
    std::string expectedSha256;
    /// For zip archives: the single top-level directory to strip when extracting into targetDir.
    std::string stripPrefix;
    /// True when the file is itself the final artifact (no zip extraction); target filename.
    std::string directFileName;
};

struct PackSpec {
    std::string name;
    std::filesystem::path relativeTarget;
    std::vector<RemoteFile> files;
};

constexpr const char *kRerankZipSha =
    "8134fbb6fcf728a60bccc3b6ab51629b36e6e3351704adccf8d544f82f864378";
constexpr const char *kVoiceZipSha =
    "5de82510d1fd05757320e4f14eb38f5862c5ef6acf1cffc8504e40c02ea685bf";
constexpr const char *kRewriteLoraZipSha =
    "d91812a70716e7d8af3dc476118b9e50d0657876e3223b14b7c06c5b21ad5c66";

const std::map<std::string, PackSpec> &packSpecs() {
    static const std::map<std::string, PackSpec> specs = [] {
        std::map<std::string, PackSpec> m;
        m["rerank"] = PackSpec{
            "Neural reranker (v0.30.0)",
            "neural",
            {{"https://github.com/tyrchen/chime/releases/download/v0.30.0/"
              "chime-base-model-v0.30.0.zip",
              kRerankZipSha, "neural", ""}},
        };
        m["voice"] = PackSpec{
            "Voice dictation (Qwen3-ASR 0.6B)",
            "models/voice",
            {{"https://github.com/tyrchen/chime/releases/download/v0.23.0/"
              "chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip",
              kVoiceZipSha, "qwen3-asr-0.6b-a4e8d4-g64", ""}},
        };
        std::vector<RemoteFile> rewrite;
        rewrite.push_back(
            {"https://github.com/tyrchen/chime/releases/download/v0.40.0/"
             "chime-rewrite-lora-qwen3-1.7b-r16-v16.zip",
             kRewriteLoraZipSha, "", ""});
        for (const char *file :
             {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"}) {
            rewrite.push_back({"https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/main/" +
                                   std::string(file),
                               "", "", file});
        }
        m["rewrite"] = PackSpec{"Voice rewrite (Qwen3 1.7B 4-bit + LoRA)", "models/rewrite",
                                std::move(rewrite)};
        return m;
    }();
    return specs;
}

bool runCommand(const std::vector<std::string> &args, std::string &stderrText, Language lang) {
    int pipefd[2];
    if (::pipe(pipefd) != 0) {
        stderrText = tr(lang, Str::ErrPipe);
        return false;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        stderrText = tr(lang, Str::ErrFork);
        return false;
    }
    if (pid == 0) {
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        std::vector<char *> argv;
        argv.reserve(args.size() + 1);
        for (const auto &arg : args) {
            argv.push_back(const_cast<char *>(arg.c_str()));
        }
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    std::array<char, 1024> buf {};
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf.data(), buf.size())) > 0) {
        stderrText.append(buf.data(), static_cast<std::size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

std::string makeTempFile(const char *suffix) {
    gchar *name = nullptr;
    const int fd = g_file_open_tmp(suffix, &name, nullptr);
    if (fd < 0 || name == nullptr) {
        return {};
    }
    ::close(fd);
    const std::string path(name);
    g_free(name);
    return path;
}

/// Downloads one URL to `destPath`, reporting per-chunk progress. Redirects are followed by
/// libsoup; an explicit proxy overrides the environment default.
bool fetchToFile(const std::string &url, const std::string &proxy, const std::string &phase,
                 Language lang,
                 std::uint64_t fileIndex, std::uint64_t fileCount, const std::string &destPath,
                 const std::function<void(std::uint64_t, std::uint64_t, const std::string &)> &onTick,
                 std::string &error) {
    SoupSession *session = soup_session_new_with_options(
        "user-agent", "chime-settings/0.43", "idle-timeout", 30, "timeout", 60, nullptr);
    if (!proxy.empty()) {
        GProxyResolver *resolver = g_simple_proxy_resolver_new(proxy.c_str(), nullptr);
        soup_session_set_proxy_resolver(session, resolver);
        g_object_unref(resolver);
    }
    SoupMessage *msg = soup_message_new("GET", url.c_str());
    if (msg == nullptr) {
        error = tf(lang, Str::ErrInvalidUrl, {url});
        g_object_unref(session);
        return false;
    }
    GError *gerr = nullptr;
    GInputStream *stream = soup_session_send(session, msg, nullptr, &gerr);
    if (stream == nullptr) {
        error = tf(lang, Str::ErrDownload, {gerr != nullptr ? gerr->message : "network error"});
        if (gerr != nullptr) {
            g_error_free(gerr);
        }
        g_object_unref(msg);
        g_object_unref(session);
        return false;
    }
    const guint status = soup_message_get_status(msg);
    if (status != 200U) {
        error = tf(lang, Str::ErrHttp, {std::to_string(status)});
        g_object_unref(stream);
        g_object_unref(msg);
        g_object_unref(session);
        return false;
    }
    const goffset contentLength =
        soup_message_headers_get_content_length(soup_message_get_response_headers(msg));
    const std::uint64_t total = contentLength > 0 ? static_cast<std::uint64_t>(contentLength) : 0;

    std::ofstream out(destPath, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = tf(lang, Str::ErrWriteTemp, {destPath});
        g_object_unref(stream);
        g_object_unref(msg);
        g_object_unref(session);
        return false;
    }
    std::array<char, 64 * 1024> buf {};
    std::uint64_t done = 0;
    std::uint64_t lastReport = 0;
    while (true) {
        const gssize n = g_input_stream_read(stream, buf.data(), buf.size(), nullptr, &gerr);
        if (n < 0) {
            error = tf(lang, Str::ErrReadStream,
                       {gerr != nullptr ? gerr->message : "unknown error"});
            if (gerr != nullptr) {
                g_error_free(gerr);
            }
            out.close();
            g_object_unref(stream);
            g_object_unref(msg);
            g_object_unref(session);
            return false;
        }
        if (n == 0) {
            break;
        }
        out.write(buf.data(), n);
        done += static_cast<std::uint64_t>(n);
        // Report at most every ~512 KiB to avoid flooding the UI queue.
        if (done - lastReport >= 512U * 1024U) {
            lastReport = done;
            onTick(done, total, phase);
        }
    }
    out.close();
    onTick(done, total, phase);
    (void)fileIndex;
    (void)fileCount;
    g_object_unref(stream);
    g_object_unref(msg);
    g_object_unref(session);
    return true;
}

std::string extractZipStrippingPrefix(const std::string &zipPath, const std::string &stripPrefix,
                                      const std::filesystem::path &targetDir, Language lang,
                                      std::string &error) {
    const std::string tmpExtract = makeTempFile("chime-extract-XXXXXX");
    if (tmpExtract.empty()) {
        error = tr(lang, Str::ErrExtractTempDir);
        return {};
    }
    std::filesystem::remove(tmpExtract);
    std::filesystem::create_directories(tmpExtract);
    std::string stderrText;
    if (!runCommand({"unzip", "-q", "-o", zipPath, "-d", tmpExtract}, stderrText, lang)) {
        error = tf(lang, Str::ErrExtract, {stderrText});
        std::filesystem::remove_all(tmpExtract);
        return {};
    }
    std::filesystem::path source = tmpExtract;
    if (!stripPrefix.empty()) {
        source = std::filesystem::path(tmpExtract) / stripPrefix;
    }
    std::error_code ec;
    std::filesystem::create_directories(targetDir, ec);
    if (ec) {
        error = tf(lang, Str::ErrCreateTargetDir, {targetDir.string()});
        std::filesystem::remove_all(tmpExtract);
        return {};
    }
    for (const auto &entry : std::filesystem::recursive_directory_iterator(source)) {
        const auto rel = std::filesystem::relative(entry.path(), source, ec);
        if (ec) {
            continue;
        }
        const auto dest = targetDir / rel;
        if (entry.is_directory()) {
            std::filesystem::create_directories(dest, ec);
        } else if (entry.is_regular_file()) {
            std::filesystem::create_directories(dest.parent_path(), ec);
            std::filesystem::copy_file(entry.path(), dest,
                                       std::filesystem::copy_options::overwrite_existing, ec);
        }
    }
    std::filesystem::remove_all(tmpExtract);
    return tmpExtract;
}

} // namespace

bool sha256FileHex(const std::filesystem::path &path, std::string &hex, std::string &error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = tf(Language::En, Str::ErrOpenFile, {path.string()});
        return false;
    }
    GChecksum *checksum = g_checksum_new(G_CHECKSUM_SHA256);
    if (checksum == nullptr) {
        error = tr(Language::En, Str::ErrShaInit);
        return false;
    }
    std::array<char, 256 * 1024> buf {};
    while (true) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = in.gcount();
        if (n > 0) {
            g_checksum_update(checksum, reinterpret_cast<const guchar *>(buf.data()), n);
        }
        if (!in) {
            break;
        }
    }
    hex = g_checksum_get_string(checksum);
    g_checksum_free(checksum);
    return true;
}

void downloadPackAsync(const std::string &packId, const std::filesystem::path &dataDir,
                       const std::string &proxy, Language lang, DownloadProgressFn progress,
                       DownloadDone done) {
    const auto &specs = packSpecs();
    const auto it = specs.find(packId);
    if (it == specs.end()) {
        done(packId, false, tf(lang, Str::ErrUnknownPack, {packId}));
        return;
    }
    const PackSpec &spec = it->second;
    const std::filesystem::path targetDir = dataDir / spec.relativeTarget;
    const std::size_t fileCount = spec.files.size();

    for (std::size_t i = 0; i < fileCount; ++i) {
        const RemoteFile &file = spec.files[i];
        const std::string phase = tf(
            lang, Str::PhaseDownloading,
            {packDisplayName(lang, packId), std::to_string(i + 1), std::to_string(fileCount)});
        progress(DownloadProgress{packId, phase, 0, 0, -1});

        const std::string tmpFile = makeTempFile("chime-download-XXXXXX");
        if (tmpFile.empty()) {
            done(packId, false, tr(lang, Str::ErrTempFile));
            return;
        }
        std::string error;
        const bool ok = fetchToFile(
            file.url, proxy, phase, lang, i + 1, fileCount, tmpFile,
            [&](std::uint64_t doneBytes, std::uint64_t totalBytes, const std::string &p) {
                DownloadProgress dp;
                dp.packId = packId;
                dp.phase = p;
                dp.bytesDone = doneBytes;
                dp.bytesTotal = totalBytes;
                dp.percent = totalBytes > 0
                                 ? static_cast<int>((doneBytes * 100ULL) / totalBytes)
                                 : -1;
                progress(dp);
            },
            error);

        auto cleanup = [&]() { std::error_code ec; std::filesystem::remove(tmpFile, ec); };
        if (!ok) {
            cleanup();
            done(packId, false, error);
            return;
        }
        if (!file.expectedSha256.empty()) {
            progress(DownloadProgress{packId, tr(lang, Str::PhaseVerifying), 0, 0, -1});
            std::string actual;
            if (!sha256FileHex(tmpFile, actual, error)) {
                cleanup();
                done(packId, false, error);
                return;
            }
            if (actual != file.expectedSha256) {
                cleanup();
                done(packId, false,
                     tf(lang, Str::ErrShaMismatch,
                        {file.expectedSha256.substr(0, 12), actual.substr(0, 12)}));
                return;
            }
        }
        if (!file.directFileName.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(targetDir, ec);
            if (ec) {
                cleanup();
                done(packId, false, tf(lang, Str::ErrCreateTargetDir, {targetDir.string()}));
                return;
            }
            const auto dest = targetDir / file.directFileName;
            std::filesystem::rename(tmpFile, dest, ec);
            if (ec) {
                // Cross-filesystem fallback.
                std::filesystem::copy_file(tmpFile, dest,
                                           std::filesystem::copy_options::overwrite_existing, ec);
                cleanup();
                if (ec) {
                    done(packId, false, tf(lang, Str::ErrWriteModel, {dest.string()}));
                    return;
                }
            }
        } else {
            progress(DownloadProgress{packId, tr(lang, Str::PhaseExtracting), 0, 0, -1});
            std::string extractErr;
            extractZipStrippingPrefix(tmpFile, file.stripPrefix, targetDir, lang, extractErr);
            cleanup();
            if (!extractErr.empty()) {
                done(packId, false, extractErr);
                return;
            }
        }
    }
    done(packId, true,
         tf(lang, Str::DoneInstalled, {packDisplayName(lang, packId), targetDir.string()}));
}

} // namespace chime::settings
