#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "download.hpp"
#include "json.hpp"
#include "model_status.hpp"

namespace {

int failures = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::printf("PASS: %s\n", what);
    }
}

} // namespace

int main() {
    // JSON parse -> dump -> parse round trip used by the settings UI.
    const auto parsed = chime::json::parse(
        R"({"scheme":"xiaohe","page_size":7,"voice":{"enabled":true,"custom_fillers":"嗯,啊"},"nested":[1,2,3]})");
    check(parsed.has_value(), "json parses settings document");
    if (parsed) {
        const std::string dumped = chime::json::dump(*parsed);
        const auto reparsed = chime::json::parse(dumped);
        check(reparsed.has_value(), "json dump re-parses");
        if (reparsed) {
            check(reparsed->stringOr("scheme") == "xiaohe", "dump preserves string");
            check(reparsed->intOr("page_size") == 7, "dump preserves integer");
            const auto *voice = reparsed->find("voice");
            check(voice != nullptr && voice->boolOr("enabled"), "dump preserves nested object");
            check(voice != nullptr &&
                      voice->stringOr("custom_fillers") == "嗯,啊",
                  "dump escapes UTF-8 strings");
        }
    }

    // SHA-256 helper matches the standard NIST vector for "abc".
    const auto tmp = std::filesystem::temp_directory_path() / "chime-settings-test.txt";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << "abc";
    }
    std::string hex;
    std::string err;
    check(chime::settings::sha256FileHex(tmp, hex, err), "sha256FileHex succeeds");
    check(hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256FileHex matches known digest");
    std::filesystem::remove(tmp);

    // Model pack detection requires non-empty required files.
    const auto root = std::filesystem::temp_directory_path() / "chime-settings-pack-test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "models" / "voice");
    {
        std::ofstream out(root / "models" / "voice" / "voice_config.json");
        out << "{}";
    }
    auto packs = chime::settings::resolveModelPacks(root);
    bool foundVoice = false;
    for (const auto &pack : packs) {
        if (pack.id == "voice") {
            foundVoice = true;
            check(!pack.installed, "incomplete voice pack reported as not installed");
        }
        if (pack.id == "rerank") {
            check(!pack.installed, "missing rerank pack reported as not installed");
        }
    }
    check(foundVoice, "resolveModelPacks includes voice pack");
    {
        std::ofstream out(root / "models" / "voice" / "model.safetensors");
        out << "weights";
    }
    packs = chime::settings::resolveModelPacks(root);
    for (const auto &pack : packs) {
        if (pack.id == "voice") {
            check(pack.installed, "complete voice pack reported as installed");
        }
    }
    std::filesystem::remove_all(root);

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("All chime-settings unit checks passed.\n");
    return 0;
}
