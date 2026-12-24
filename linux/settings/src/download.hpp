#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

#include "i18n.hpp"

namespace chime::settings {

/// Progress report forwarded from the background download thread to the UI.
struct DownloadProgress {
    /// Pack id (`rerank`, `voice`, `rewrite`).
    std::string packId;
    /// Human-readable current phase (e.g. `正在下载 voice 模型包`).
    std::string phase;
    /// Bytes transferred in the current file.
    std::uint64_t bytesDone = 0;
    /// Total bytes of the current file (`0` when the server sends no Content-Length).
    std::uint64_t bytesTotal = 0;
    /// Overall fraction complete in `0..100` (`< 0` when indeterminate).
    int percent = -1;
};

/// Progress callback invoked on the download worker thread.
using DownloadProgressFn = std::function<void(const DownloadProgress &)>;

/// Completion callback: `ok` false carries a user-facing error message in the requested language.
using DownloadDone = std::function<void(const std::string &packId, bool ok, const std::string &message)>;

/// Computes the lowercase hex SHA-256 digest of a file.
bool sha256FileHex(const std::filesystem::path &path, std::string &hex, std::string &error);

/// Downloads and installs one optional model pack (`rerank`, `voice`, or `rewrite`) into
/// `dataDir`. Blocks the calling thread; call from a worker thread. `progress` and `done` are
/// invoked on the worker thread. `lang` selects the language of phases and error messages.
void downloadPackAsync(const std::string &packId, const std::filesystem::path &dataDir,
                       const std::string &proxy, Language lang, DownloadProgressFn progress,
                       DownloadDone done);

} // namespace chime::settings
