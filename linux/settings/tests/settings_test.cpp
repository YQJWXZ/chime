#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "download.hpp"
#include "i18n.hpp"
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

    // Every UI string has non-empty Chinese and English translations.
    bool allTranslated = true;
    for (std::size_t i = 0; i < static_cast<std::size_t>(chime::settings::Str::Count); ++i) {
        const auto id = static_cast<chime::settings::Str>(i);
        const char *zh = chime::settings::tr(chime::settings::Language::ZhCn, id);
        const char *en = chime::settings::tr(chime::settings::Language::En, id);
        if (zh == nullptr || *zh == '\0' || en == nullptr || *en == '\0') {
            allTranslated = false;
        }
    }
    check(allTranslated, "every Str has zh_CN and en text");

    // Locale + preference resolution.
    using chime::settings::Language;
    check(chime::settings::languageFromPreference("auto", "zh_CN.UTF-8") == Language::ZhCn,
          "auto + zh_CN locale selects Chinese");
    check(chime::settings::languageFromPreference("auto", "en_US.UTF-8") == Language::En,
          "auto + en_US locale selects English");
    check(chime::settings::languageFromPreference("auto", "") == Language::En,
          "auto + empty locale selects English");
    check(chime::settings::languageFromPreference("en", "zh_CN.UTF-8") == Language::En,
          "explicit en overrides zh locale");
    check(chime::settings::languageFromPreference("zh_CN", "en_US.UTF-8") == Language::ZhCn,
          "explicit zh_CN overrides en locale");
    check(chime::settings::normalizeLanguagePreference("fr") == "auto",
          "unknown preference normalizes to auto");

    // English/Chinese placeholders and pack names.
    check(chime::settings::tf(Language::En, chime::settings::Str::PhaseDownloading,
                              {"Neural reranker", "1", "2"}) == "Downloading Neural reranker (1/2)",
          "English placeholder substitution");
    check(chime::settings::tf(Language::ZhCn, chime::settings::Str::PhaseDownloading,
                              {"神经重排模型", "1", "2"}) == "正在下载 神经重排模型 (1/2)",
          "Chinese placeholder substitution");
    check(std::string(chime::settings::packDisplayName(Language::En, "voice")) ==
              "Voice dictation (Qwen3-ASR 0.6B)",
          "English pack display name");

    // ui.json language preference round trip.
    const auto uiRoot = std::filesystem::temp_directory_path() / "chime-settings-ui-test";
    std::filesystem::remove_all(uiRoot);
    check(chime::settings::loadLanguagePreference(uiRoot) == "auto",
          "missing ui.json defaults to auto");
    check(chime::settings::saveLanguagePreference(uiRoot, "en"),
          "saveLanguagePreference writes ui.json");
    check(chime::settings::loadLanguagePreference(uiRoot) == "en",
          "language preference round-trips");
    check(chime::settings::saveLanguagePreference(uiRoot, "bogus"),
          "saveLanguagePreference normalizes unknown values");
    check(chime::settings::loadLanguagePreference(uiRoot) == "auto",
          "normalized preference persisted as auto");
    std::filesystem::remove_all(uiRoot);

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("All chime-settings unit checks passed.\n");
    return 0;
}
