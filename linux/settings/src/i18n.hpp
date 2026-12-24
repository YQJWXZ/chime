#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace chime::settings {

/// Languages supported by the settings UI.
enum class Language {
    /// Simplified Chinese (`zh_CN`).
    ZhCn,
    /// English (`en`).
    En,
};

/// Identifiers for every user-visible string in `chime-settings`.
enum class Str {
    AppTitle,
    Save,
    SavedToast,
    SaveFailedToast,
    LoadFailedToast,
    PackStatusInstalled,
    PackStatusNotInstalled,
    Downloading,
    DownloadAgain,
    Download,
    TabGeneral,
    TabVoice,
    TabModels,
    GroupInterface,
    InterfaceLanguage,
    InterfaceLanguageDesc,
    LangAuto,
    LangZhCn,
    LangEnglish,
    GroupInput,
    GroupInputDesc,
    Scheme,
    SchemeDesc,
    SchemeFull,
    SchemeXiaohe,
    SchemeZiranma,
    SchemeMicrosoft,
    PanguSpacing,
    PanguSpacingDesc,
    ChinesePunctuation,
    ChinesePunctuationDesc,
    PageSize,
    PageSizeDesc,
    EnglishToggleKey,
    EnglishToggleKeyDesc,
    ToggleBothShift,
    ToggleLeftShift,
    ToggleRightShift,
    ToggleCapsLock,
    ToggleBothControl,
    ToggleLeftControl,
    ToggleRightAlt,
    ToggleLeftAlt,
    ToggleBothAlt,
    ToggleRightControl,
    OptionDisabled,
    NormalizeVariants,
    NormalizeVariantsDesc,
    GroupSmart,
    GroupSmartDesc,
    CpuRerank,
    CpuRerankDesc,
    EmojiSuggestions,
    EmojiSuggestionsDesc,
    KaomojiSuggestions,
    KaomojiSuggestionsDesc,
    RecordTraining,
    RecordTrainingDesc,
    GroupVoiceDictation,
    GroupVoiceDictationDesc,
    VoiceEnabled,
    VoiceEnabledDesc,
    VoiceHotkey,
    VoiceHotkeyDesc,
    VoiceTriggerMode,
    VoiceTriggerModeDesc,
    TriggerHold,
    TriggerHybrid,
    TriggerToggle,
    VoiceLivePreview,
    VoiceLivePreviewDesc,
    VoiceMaxRecord,
    VoiceMaxRecordDesc,
    VoiceOutputStyle,
    VoiceOutputStyleDesc,
    StyleLightClean,
    StyleWrittenPolish,
    StyleRaw,
    VoiceContextBiasing,
    VoiceContextBiasingDesc,
    VoiceClipboardFallback,
    VoiceClipboardFallbackDesc,
    VoiceCustomFillers,
    VoiceDebugMode,
    VoiceDebugModeDesc,
    GroupMemory,
    GroupMemoryDesc,
    VoiceAutoUnload,
    VoiceAutoUnloadDesc,
    VoiceIdleMinutes,
    VoiceIdleMinutesDesc,
    GroupModels,
    GroupModelsDesc,
    PackRerankName,
    PackVoiceName,
    PackRewriteName,
    ErrPipe,
    ErrFork,
    ErrInvalidUrl,
    ErrDownload,
    ErrHttp,
    ErrWriteTemp,
    ErrReadStream,
    ErrExtractTempDir,
    ErrExtract,
    ErrCreateTargetDir,
    ErrOpenFile,
    ErrShaInit,
    ErrUnknownPack,
    PhaseDownloading,
    ErrTempFile,
    PhaseVerifying,
    ErrShaMismatch,
    ErrWriteModel,
    PhaseExtracting,
    DoneInstalled,
    Count,
};

/// Translates `id` into `lang`. Every identifier is guaranteed to have both a Chinese and an
/// English string (enforced by `chime-settings-test`).
const char *tr(Language lang, Str id);

/// Substitutes each `{}` placeholder in `pattern` with the next argument in order.
std::string formatText(std::string_view pattern, const std::vector<std::string> &args);

/// Translates `id` and fills its `{}` placeholders with `args`.
std::string tf(Language lang, Str id, const std::vector<std::string> &args);

/// Normalizes a language preference to `auto`, `zh_CN`, or `en` (anything else becomes `auto`).
std::string normalizeLanguagePreference(const std::string &preference);

/// Resolves a normalized preference (`auto`, `zh_CN`, `en`) against a locale string (as found in
/// `LANGUAGE` / `LC_ALL` / `LC_MESSAGES` / `LANG`). `auto` picks Chinese when the locale starts
/// with `zh`, otherwise English.
Language languageFromPreference(const std::string &preference, const std::string &locale);

/// Resolves a preference using the current process locale environment.
Language resolveLanguage(const std::string &preference);

/// Returns the stored preference value (`zh_CN` or `en`) for an explicit `Language`.
const char *languagePreferenceValue(Language lang);

/// Resolves the Chime config directory (`$XDG_CONFIG_HOME/chime` or `~/.config/chime`).
std::filesystem::path resolveConfigDir();

/// Reads the `language` field from `<configDir>/ui.json` (defaults to `auto`).
std::string loadLanguagePreference(const std::filesystem::path &configDir);

/// Writes the normalized `language` preference to `<configDir>/ui.json`.
bool saveLanguagePreference(const std::filesystem::path &configDir, const std::string &preference);

/// Returns the localized display name of a model pack (`rerank`, `voice`, `rewrite`).
const char *packDisplayName(Language lang, const std::string &packId);

} // namespace chime::settings
