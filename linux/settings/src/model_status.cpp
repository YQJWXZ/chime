#include "model_status.hpp"

#include <cstdlib>

namespace chime::settings {
namespace {

std::string envString(const char *name) {
    if (name == nullptr) {
        return {};
    }
    const char *value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

} // namespace

std::filesystem::path resolveDataDir() {
    const std::string xdg = envString("XDG_DATA_HOME");
    if (!xdg.empty()) {
        return std::filesystem::path(xdg) / "chime";
    }
    const std::string home = envString("HOME");
    if (!home.empty()) {
        return std::filesystem::path(home) / ".local" / "share" / "chime";
    }
    return {};
}

bool packInstalled(const ModelPack &pack) {
    if (pack.targetDir.empty()) {
        return false;
    }
    for (const auto &file : pack.requiredFiles) {
        std::error_code ec;
        const auto path = pack.targetDir / file;
        if (!std::filesystem::is_regular_file(path, ec)) {
            return false;
        }
        const auto size = std::filesystem::file_size(path, ec);
        if (ec || size == 0U) {
            return false;
        }
    }
    return true;
}

std::vector<ModelPack> resolveModelPacks(const std::filesystem::path &dataDir) {
    std::vector<ModelPack> packs;
    if (dataDir.empty()) {
        return packs;
    }
    {
        ModelPack pack;
        pack.id = "rerank";
        pack.name = "Neural reranker (v0.30.0)";
        pack.targetDir = dataDir / "neural";
        pack.requiredFiles = {"config.json", "model.safetensors"};
        pack.installed = packInstalled(pack);
        packs.push_back(std::move(pack));
    }
    {
        ModelPack pack;
        pack.id = "voice";
        pack.name = "Voice dictation (Qwen3-ASR 0.6B)";
        pack.targetDir = dataDir / "models" / "voice";
        pack.requiredFiles = {"voice_config.json", "model.safetensors"};
        pack.installed = packInstalled(pack);
        packs.push_back(std::move(pack));
    }
    {
        ModelPack pack;
        pack.id = "rewrite";
        pack.name = "Voice rewrite (Qwen3 1.7B 4-bit + LoRA)";
        pack.targetDir = dataDir / "models" / "rewrite";
        pack.requiredFiles = {"config.json", "model.safetensors", "rewrite_lora.safetensors",
                              "rewrite_lora_config.json"};
        pack.installed = packInstalled(pack);
        packs.push_back(std::move(pack));
    }
    return packs;
}

} // namespace chime::settings
