#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace chime::settings {

/// One optional runtime model pack managed by the Linux settings app.
struct ModelPack {
    /// Stable identifier (`rerank`, `voice`, `rewrite`) also used by the download worker.
    std::string id;
    /// Human-readable display name.
    std::string name;
    /// Target directory containing the pack files.
    std::filesystem::path targetDir;
    /// Files that must exist (non-empty) relative to `targetDir` for the pack to be complete.
    std::vector<std::string> requiredFiles;
    /// True when every required file exists and has non-zero size.
    bool installed = false;
};

/// Returns the Chime user data directory (`$XDG_DATA_HOME/chime` or `~/.local/share/chime`).
std::filesystem::path resolveDataDir();

/// Builds the status entries for the three Linux optional model packs.
std::vector<ModelPack> resolveModelPacks(const std::filesystem::path &dataDir);

/// Recomputes `installed` for a single pack using its `requiredFiles`.
bool packInstalled(const ModelPack &pack);

} // namespace chime::settings
