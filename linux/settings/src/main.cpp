#include <adwaita.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "chime_ffi.h"
#include "download.hpp"
#include "i18n.hpp"
#include "json.hpp"
#include "model_status.hpp"

namespace {

using chime::json::Value;
using chime::settings::Language;
using chime::settings::ModelPack;
using chime::settings::Str;
using chime::settings::tr;
using chime::settings::tf;

struct AppState;

struct PackWidgets {
    GtkWidget *row = nullptr;
    GtkWidget *statusLabel = nullptr;
    GtkWidget *button = nullptr;
    GtkWidget *progress = nullptr;
};

struct ComboBinding {
    GtkWidget *row = nullptr;
    std::vector<std::string> values;
};

struct AppState {
    GtkApplication *app = nullptr;
    GtkWidget *window = nullptr;
    GtkWidget *toastOverlay = nullptr;
    Value config;
    bool configLoaded = false;
    std::filesystem::path dataDir;
    std::filesystem::path configDir;
    std::string proxy;
    Language lang = Language::ZhCn;
    std::string langPreference = "auto";
    bool rebuildScheduled = false;
    std::string currentPage = "general";

    ComboBinding language;

    ComboBinding scheme;
    ComboBinding englishToggle;
    GtkWidget *panguSpacing = nullptr;
    GtkWidget *chinesePunctuation = nullptr;
    GtkWidget *pageSize = nullptr;
    GtkWidget *normalizeVariants = nullptr;
    GtkWidget *cpuRerank = nullptr;
    GtkWidget *recordTraining = nullptr;
    GtkWidget *emojiSuggestions = nullptr;
    GtkWidget *kaomojiSuggestions = nullptr;

    GtkWidget *voiceEnabled = nullptr;
    ComboBinding voiceHotkey;
    ComboBinding voiceTriggerMode;
    GtkWidget *voiceLivePreview = nullptr;
    GtkWidget *voiceMaxRecord = nullptr;
    ComboBinding voiceOutputStyle;
    GtkWidget *voiceContextBiasing = nullptr;
    GtkWidget *voiceClipboardFallback = nullptr;
    GtkWidget *voiceAutoUnload = nullptr;
    GtkWidget *voiceIdleMinutes = nullptr;
    GtkWidget *voiceCustomFillers = nullptr;
    GtkWidget *voiceDebugMode = nullptr;

    std::vector<ModelPack> packs;
    std::map<std::string, PackWidgets> packWidgets;
    std::set<std::string> downloading;
};

void showToast(AppState *state, const std::string &text) {
    if (state->toastOverlay == nullptr) {
        return;
    }
    AdwToast *toast = adw_toast_new(text.c_str());
    adw_toast_set_timeout(toast, 4);
    adw_toast_overlay_add_toast(ADW_TOAST_OVERLAY(state->toastOverlay), toast);
}

const Value *member(const Value &object, const char *key) {
    return object.find(key);
}

std::string stringField(const Value &object, const char *key, const std::string &fallback) {
    const Value *v = member(object, key);
    return (v != nullptr && v->isString()) ? v->string : fallback;
}

bool boolField(const Value &object, const char *key, bool fallback) {
    const Value *v = member(object, key);
    return (v != nullptr && v->isBool()) ? v->boolean : fallback;
}

std::int64_t intField(const Value &object, const char *key, std::int64_t fallback) {
    const Value *v = member(object, key);
    return (v != nullptr && v->isNumber()) ? v->intOr(key, fallback) : fallback;
}

void setString(Value &object, const char *key, const std::string &text) {
    Value v;
    v.type = Value::Type::String;
    v.string = text;
    object.object.insert_or_assign(key, std::move(v));
}

void setBool(Value &object, const char *key, bool value) {
    Value v;
    v.type = Value::Type::Bool;
    v.boolean = value;
    object.object.insert_or_assign(key, std::move(v));
}

void setNumber(Value &object, const char *key, double value) {
    Value v;
    v.type = Value::Type::Number;
    v.number = value;
    object.object.insert_or_assign(key, std::move(v));
}

Value &ensureObject(Value &parent, const char *key) {
    auto it = parent.object.find(key);
    if (it == parent.object.end() || !it->second.isObject()) {
        Value v;
        v.type = Value::Type::Object;
        it = parent.object.insert_or_assign(key, std::move(v)).first;
    }
    return it->second;
}

GtkWidget *makeSwitchRow(const char *title, const char *subtitle, bool active) {
    GtkWidget *row = adw_switch_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), title);
    if (subtitle != nullptr && *subtitle != '\0') {
        adw_action_row_set_subtitle(ADW_ACTION_ROW(row), subtitle);
    }
    adw_switch_row_set_active(ADW_SWITCH_ROW(row), active ? TRUE : FALSE);
    return row;
}

GtkWidget *makeSpinRow(const char *title, const char *subtitle, double min, double max,
                       double step, double value) {
    GtkWidget *row = adw_spin_row_new_with_range(min, max, step);
    adw_spin_row_set_digits(ADW_SPIN_ROW(row), 0);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), title);
    if (subtitle != nullptr && *subtitle != '\0') {
        adw_action_row_set_subtitle(ADW_ACTION_ROW(row), subtitle);
    }
    adw_spin_row_set_value(ADW_SPIN_ROW(row), value);
    return row;
}

GtkWidget *makeEntryRow(const char *title, const std::string &text) {
    GtkWidget *row = adw_entry_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), title);
    gtk_editable_set_text(GTK_EDITABLE(row), text.c_str());
    return row;
}

GtkWidget *makeComboRow(const char *title, const char *subtitle,
                        const std::vector<std::pair<std::string, std::string>> &options,
                        const std::string &current, ComboBinding *binding) {
    binding->values.clear();
    binding->row = nullptr;
    GtkWidget *row = adw_combo_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), title);
    if (subtitle != nullptr && *subtitle != '\0') {
        adw_action_row_set_subtitle(ADW_ACTION_ROW(row), subtitle);
    }
    std::vector<const char *> labels;
    labels.reserve(options.size());
    int selected = 0;
    for (std::size_t i = 0; i < options.size(); ++i) {
        labels.push_back(options[i].second.c_str());
        binding->values.push_back(options[i].first);
        if (options[i].first == current) {
            selected = static_cast<int>(i);
        }
    }
    labels.push_back(nullptr);
    GtkStringList *model = gtk_string_list_new(labels.data());
    adw_combo_row_set_model(ADW_COMBO_ROW(row), G_LIST_MODEL(model));
    g_object_unref(model);
    adw_combo_row_set_selected(ADW_COMBO_ROW(row), static_cast<guint>(selected));
    binding->row = row;
    return row;
}

std::string selectedValue(const ComboBinding &binding) {
    if (binding.row == nullptr || binding.values.empty()) {
        return {};
    }
    const guint selected = adw_combo_row_get_selected(ADW_COMBO_ROW(binding.row));
    if (selected >= binding.values.size()) {
        return binding.values.front();
    }
    return binding.values[selected];
}

void refreshPackRow(AppState *state, const ModelPack &pack) {
    const auto it = state->packWidgets.find(pack.id);
    if (it == state->packWidgets.end()) {
        return;
    }
    const PackWidgets &widgets = it->second;
    const bool busy = state->downloading.count(pack.id) > 0;
    const std::string status =
        std::string(tr(state->lang, pack.installed ? Str::PackStatusInstalled : Str::PackStatusNotInstalled)) +
        " · " + pack.targetDir.string();
    adw_action_row_set_subtitle(ADW_ACTION_ROW(widgets.row), status.c_str());
    if (widgets.button != nullptr) {
        gtk_button_set_label(GTK_BUTTON(widgets.button),
                             busy ? tr(state->lang, Str::Downloading)
                                  : tr(state->lang, pack.installed ? Str::DownloadAgain : Str::Download));
        gtk_widget_set_sensitive(widgets.button, busy ? FALSE : TRUE);
    }
    if (widgets.progress != nullptr && !busy) {
        gtk_widget_set_visible(widgets.progress, FALSE);
    }
}

void refreshAllPacks(AppState *state) {
    state->packs = chime::settings::resolveModelPacks(state->dataDir);
    for (const auto &pack : state->packs) {
        refreshPackRow(state, pack);
    }
}

void collectConfig(AppState *state) {
    Value &cfg = state->config;
    setString(cfg, "scheme", selectedValue(state->scheme));
    setBool(cfg, "pangu_spacing",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->panguSpacing)) == TRUE);
    setBool(cfg, "chinese_punctuation",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->chinesePunctuation)) == TRUE);
    setNumber(cfg, "page_size",
              adw_spin_row_get_value(ADW_SPIN_ROW(state->pageSize)));
    setString(cfg, "english_toggle_key", selectedValue(state->englishToggle));
    setBool(cfg, "normalize_variants",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->normalizeVariants)) == TRUE);
    setBool(cfg, "cpu_rerank_enabled",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->cpuRerank)) == TRUE);
    setBool(cfg, "record_training_samples",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->recordTraining)) == TRUE);
    setBool(cfg, "emoji_suggestions",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->emojiSuggestions)) == TRUE);
    setBool(cfg, "kaomoji_suggestions",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->kaomojiSuggestions)) == TRUE);

    Value &voice = ensureObject(cfg, "voice");
    setBool(voice, "enabled",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->voiceEnabled)) == TRUE);
    setString(voice, "linux_hotkey", selectedValue(state->voiceHotkey));
    setString(voice, "trigger_mode", selectedValue(state->voiceTriggerMode));
    setBool(voice, "live_preview",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->voiceLivePreview)) == TRUE);
    setNumber(voice, "max_record_secs",
              adw_spin_row_get_value(ADW_SPIN_ROW(state->voiceMaxRecord)));
    setString(voice, "output_style", selectedValue(state->voiceOutputStyle));
    setBool(voice, "context_biasing",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->voiceContextBiasing)) == TRUE);
    setBool(voice, "allow_clipboard_fallback",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->voiceClipboardFallback)) == TRUE);
    setBool(voice, "auto_unload_idle",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->voiceAutoUnload)) == TRUE);
    setNumber(voice, "idle_unload_minutes",
              adw_spin_row_get_value(ADW_SPIN_ROW(state->voiceIdleMinutes)));
    setString(voice, "custom_fillers",
              gtk_editable_get_text(GTK_EDITABLE(state->voiceCustomFillers)));
    setBool(voice, "debug_mode",
            adw_switch_row_get_active(ADW_SWITCH_ROW(state->voiceDebugMode)) == TRUE);
}

void saveConfig(AppState *state) {
    collectConfig(state);
    const std::string encoded = chime::json::dump(state->config);
    const bool ok = chime_config_save_default_json(encoded.c_str()) != 0;
    showToast(state, tr(state->lang, ok ? Str::SavedToast : Str::SaveFailedToast));
}

void onApplyClicked(GtkButton * /*button*/, gpointer userData) {
    saveConfig(static_cast<AppState *>(userData));
}

void onSaveAction(GSimpleAction * /*action*/, GVariant * /*parameter*/, gpointer userData) {
    saveConfig(static_cast<AppState *>(userData));
}

struct IdleProgress {
    AppState *state;
    std::string packId;
    std::string phase;
    int percent;
};

struct IdleDone {
    AppState *state;
    std::string packId;
    bool ok;
    std::string message;
};

gboolean onIdleProgress(gpointer data) {
    std::unique_ptr<IdleProgress> msg(static_cast<IdleProgress *>(data));
    AppState *state = msg->state;
    const auto it = state->packWidgets.find(msg->packId);
    if (it == state->packWidgets.end()) {
        return G_SOURCE_REMOVE;
    }
    PackWidgets &widgets = it->second;
    adw_action_row_set_subtitle(ADW_ACTION_ROW(widgets.row), msg->phase.c_str());
    if (widgets.progress != nullptr) {
        gtk_widget_set_visible(widgets.progress, TRUE);
        if (msg->percent >= 0) {
            gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(widgets.progress),
                                          static_cast<double>(msg->percent) / 100.0);
            const std::string text = std::to_string(msg->percent) + "%";
            gtk_progress_bar_set_text(GTK_PROGRESS_BAR(widgets.progress), text.c_str());
        } else {
            gtk_progress_bar_pulse(GTK_PROGRESS_BAR(widgets.progress));
            gtk_progress_bar_set_text(GTK_PROGRESS_BAR(widgets.progress), nullptr);
        }
    }
    return G_SOURCE_REMOVE;
}

gboolean onIdleDone(gpointer data) {
    std::unique_ptr<IdleDone> msg(static_cast<IdleDone *>(data));
    AppState *state = msg->state;
    state->downloading.erase(msg->packId);
    refreshAllPacks(state);
    showToast(state, msg->message);
    return G_SOURCE_REMOVE;
}

struct ClickContext {
    AppState *state;
    std::string packId;
};

void onDownloadClicked(GtkButton * /*button*/, gpointer userData) {
    std::unique_ptr<ClickContext> ctx(static_cast<ClickContext *>(userData));
    AppState *state = ctx->state;
    const std::string packId = ctx->packId;
    if (state->downloading.count(packId) > 0) {
        return;
    }
    state->downloading.insert(packId);
    refreshAllPacks(state);
    const std::filesystem::path dataDir = state->dataDir;
    const std::string proxy = state->proxy;
    const Language lang = state->lang;
    std::thread([state, packId, dataDir, proxy, lang]() {
        chime::settings::downloadPackAsync(
            packId, dataDir, proxy, lang,
            [state, packId](const chime::settings::DownloadProgress &progress) {
                auto *msg = new IdleProgress{state, packId, progress.phase, progress.percent};
                g_idle_add(onIdleProgress, msg);
            },
            [state, packId](const std::string & /*id*/, bool ok, const std::string &message) {
                auto *msg = new IdleDone{state, packId, ok, message};
                g_idle_add(onIdleDone, msg);
            });
    }).detach();
}

GtkWidget *makeGroup(const char *title, const char *description) {
    GtkWidget *group = adw_preferences_group_new();
    adw_preferences_group_set_title(ADW_PREFERENCES_GROUP(group), title);
    if (description != nullptr && *description != '\0') {
        adw_preferences_group_set_description(ADW_PREFERENCES_GROUP(group), description);
    }
    return group;
}

void add(GtkWidget *group, GtkWidget *row) {
    adw_preferences_group_add(ADW_PREFERENCES_GROUP(group), row);
}

void onLanguageChanged(GObject *object, GParamSpec *pspec, gpointer userData);

GtkWidget *buildGeneralPage(AppState *state) {
    const Language lang = state->lang;
    GtkWidget *page = adw_preferences_page_new();
    adw_preferences_page_set_title(ADW_PREFERENCES_PAGE(page), tr(lang, Str::TabGeneral));
    adw_preferences_page_set_icon_name(ADW_PREFERENCES_PAGE(page), "preferences-system-symbolic");

    GtkWidget *interfaceGroup = makeGroup(tr(lang, Str::GroupInterface), "");
    GtkWidget *languageRow = makeComboRow(
        tr(lang, Str::InterfaceLanguage), tr(lang, Str::InterfaceLanguageDesc),
        {{"auto", tr(lang, Str::LangAuto)},
         {"zh_CN", tr(lang, Str::LangZhCn)},
         {"en", tr(lang, Str::LangEnglish)}},
        state->langPreference, &state->language);
    g_signal_connect(languageRow, "notify::selected", G_CALLBACK(onLanguageChanged), state);
    add(interfaceGroup, languageRow);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(interfaceGroup));

    GtkWidget *inputGroup = makeGroup(tr(lang, Str::GroupInput), tr(lang, Str::GroupInputDesc));
    add(inputGroup,
        makeComboRow(
            tr(lang, Str::Scheme), tr(lang, Str::SchemeDesc),
            {{"full", tr(lang, Str::SchemeFull)},
             {"xiaohe", tr(lang, Str::SchemeXiaohe)},
             {"ziranma", tr(lang, Str::SchemeZiranma)},
             {"microsoft", tr(lang, Str::SchemeMicrosoft)}},
            stringField(state->config, "scheme", "full"), &state->scheme));
    state->panguSpacing =
        makeSwitchRow(tr(lang, Str::PanguSpacing), tr(lang, Str::PanguSpacingDesc),
                      boolField(state->config, "pangu_spacing", true));
    add(inputGroup, state->panguSpacing);
    state->chinesePunctuation =
        makeSwitchRow(tr(lang, Str::ChinesePunctuation), tr(lang, Str::ChinesePunctuationDesc),
                      boolField(state->config, "chinese_punctuation", true));
    add(inputGroup, state->chinesePunctuation);
    state->pageSize = makeSpinRow(tr(lang, Str::PageSize), tr(lang, Str::PageSizeDesc), 3, 9, 1,
                                  static_cast<double>(intField(state->config, "page_size", 5)));
    add(inputGroup, state->pageSize);
    add(inputGroup,
        makeComboRow(
            tr(lang, Str::EnglishToggleKey), tr(lang, Str::EnglishToggleKeyDesc),
            {{"both_shift", tr(lang, Str::ToggleBothShift)},
             {"left_shift", tr(lang, Str::ToggleLeftShift)},
             {"right_shift", tr(lang, Str::ToggleRightShift)},
             {"caps_lock", tr(lang, Str::ToggleCapsLock)},
             {"both_control", tr(lang, Str::ToggleBothControl)},
             {"left_control", tr(lang, Str::ToggleLeftControl)},
             {"right_control", tr(lang, Str::ToggleRightControl)},
             {"none", tr(lang, Str::OptionDisabled)}},
            stringField(state->config, "english_toggle_key", "both_shift"),
            &state->englishToggle));
    state->normalizeVariants =
        makeSwitchRow(tr(lang, Str::NormalizeVariants), tr(lang, Str::NormalizeVariantsDesc),
                      boolField(state->config, "normalize_variants", true));
    add(inputGroup, state->normalizeVariants);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(inputGroup));

    GtkWidget *smartGroup = makeGroup(tr(lang, Str::GroupSmart), tr(lang, Str::GroupSmartDesc));
    state->cpuRerank =
        makeSwitchRow(tr(lang, Str::CpuRerank), tr(lang, Str::CpuRerankDesc),
                      boolField(state->config, "cpu_rerank_enabled", true));
    add(smartGroup, state->cpuRerank);
    state->emojiSuggestions =
        makeSwitchRow(tr(lang, Str::EmojiSuggestions), tr(lang, Str::EmojiSuggestionsDesc),
                      boolField(state->config, "emoji_suggestions", true));
    add(smartGroup, state->emojiSuggestions);
    state->kaomojiSuggestions =
        makeSwitchRow(tr(lang, Str::KaomojiSuggestions), tr(lang, Str::KaomojiSuggestionsDesc),
                      boolField(state->config, "kaomoji_suggestions", true));
    add(smartGroup, state->kaomojiSuggestions);
    state->recordTraining =
        makeSwitchRow(tr(lang, Str::RecordTraining), tr(lang, Str::RecordTrainingDesc),
                      boolField(state->config, "record_training_samples", false));
    add(smartGroup, state->recordTraining);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(smartGroup));
    return page;
}

GtkWidget *buildVoicePage(AppState *state) {
    const Language lang = state->lang;
    GtkWidget *page = adw_preferences_page_new();
    adw_preferences_page_set_title(ADW_PREFERENCES_PAGE(page), tr(lang, Str::TabVoice));
    adw_preferences_page_set_icon_name(ADW_PREFERENCES_PAGE(page), "audio-input-microphone-symbolic");

    Value voice;
    voice.type = Value::Type::Object;
    if (const Value *existing = member(state->config, "voice");
        existing != nullptr && existing->isObject()) {
        voice = *existing;
    }

    GtkWidget *dictation =
        makeGroup(tr(lang, Str::GroupVoiceDictation), tr(lang, Str::GroupVoiceDictationDesc));
    state->voiceEnabled =
        makeSwitchRow(tr(lang, Str::VoiceEnabled), tr(lang, Str::VoiceEnabledDesc),
                      boolField(voice, "enabled", false));
    add(dictation, state->voiceEnabled);
    add(dictation,
        makeComboRow(
            tr(lang, Str::VoiceHotkey), tr(lang, Str::VoiceHotkeyDesc),
            {{"right_control", tr(lang, Str::ToggleRightControl)},
             {"left_control", tr(lang, Str::ToggleLeftControl)},
             {"both_control", tr(lang, Str::ToggleBothControl)},
             {"right_alt", tr(lang, Str::ToggleRightAlt)},
             {"left_alt", tr(lang, Str::ToggleLeftAlt)},
             {"both_alt", tr(lang, Str::ToggleBothAlt)},
             {"right_shift", tr(lang, Str::ToggleRightShift)},
             {"left_shift", tr(lang, Str::ToggleLeftShift)},
             {"none", tr(lang, Str::OptionDisabled)}},
            stringField(voice, "linux_hotkey", "right_control"), &state->voiceHotkey));
    add(dictation,
        makeComboRow(
            tr(lang, Str::VoiceTriggerMode), tr(lang, Str::VoiceTriggerModeDesc),
            {{"hold", tr(lang, Str::TriggerHold)},
             {"hybrid", tr(lang, Str::TriggerHybrid)},
             {"toggle", tr(lang, Str::TriggerToggle)}},
            stringField(voice, "trigger_mode", "hold"), &state->voiceTriggerMode));
    state->voiceLivePreview =
        makeSwitchRow(tr(lang, Str::VoiceLivePreview), tr(lang, Str::VoiceLivePreviewDesc),
                      boolField(voice, "live_preview", true));
    add(dictation, state->voiceLivePreview);
    state->voiceMaxRecord =
        makeSpinRow(tr(lang, Str::VoiceMaxRecord), tr(lang, Str::VoiceMaxRecordDesc), 10, 1800, 10,
                    static_cast<double>(intField(voice, "max_record_secs", 600)));
    add(dictation, state->voiceMaxRecord);
    add(dictation,
        makeComboRow(
            tr(lang, Str::VoiceOutputStyle), tr(lang, Str::VoiceOutputStyleDesc),
            {{"light_clean", tr(lang, Str::StyleLightClean)},
             {"written_polish", tr(lang, Str::StyleWrittenPolish)},
             {"raw", tr(lang, Str::StyleRaw)}},
            stringField(voice, "output_style", "light_clean"), &state->voiceOutputStyle));
    state->voiceContextBiasing =
        makeSwitchRow(tr(lang, Str::VoiceContextBiasing), tr(lang, Str::VoiceContextBiasingDesc),
                      boolField(voice, "context_biasing", true));
    add(dictation, state->voiceContextBiasing);
    state->voiceClipboardFallback =
        makeSwitchRow(tr(lang, Str::VoiceClipboardFallback),
                      tr(lang, Str::VoiceClipboardFallbackDesc),
                      boolField(voice, "allow_clipboard_fallback", false));
    add(dictation, state->voiceClipboardFallback);
    state->voiceCustomFillers = makeEntryRow(
        tr(lang, Str::VoiceCustomFillers), stringField(voice, "custom_fillers", ""));
    add(dictation, state->voiceCustomFillers);
    state->voiceDebugMode =
        makeSwitchRow(tr(lang, Str::VoiceDebugMode), tr(lang, Str::VoiceDebugModeDesc),
                      boolField(voice, "debug_mode", false));
    add(dictation, state->voiceDebugMode);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(dictation));

    GtkWidget *memory = makeGroup(tr(lang, Str::GroupMemory), tr(lang, Str::GroupMemoryDesc));
    state->voiceAutoUnload =
        makeSwitchRow(tr(lang, Str::VoiceAutoUnload), tr(lang, Str::VoiceAutoUnloadDesc),
                      boolField(voice, "auto_unload_idle", false));
    add(memory, state->voiceAutoUnload);
    state->voiceIdleMinutes =
        makeSpinRow(tr(lang, Str::VoiceIdleMinutes), tr(lang, Str::VoiceIdleMinutesDesc), 1, 1440,
                    1, static_cast<double>(intField(voice, "idle_unload_minutes", 5)));
    add(memory, state->voiceIdleMinutes);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(memory));
    return page;
}

GtkWidget *buildModelsPage(AppState *state) {
    const Language lang = state->lang;
    GtkWidget *page = adw_preferences_page_new();
    adw_preferences_page_set_title(ADW_PREFERENCES_PAGE(page), tr(lang, Str::TabModels));
    adw_preferences_page_set_icon_name(ADW_PREFERENCES_PAGE(page), "folder-download-symbolic");

    GtkWidget *group = makeGroup(tr(lang, Str::GroupModels), tr(lang, Str::GroupModelsDesc));
    state->packs = chime::settings::resolveModelPacks(state->dataDir);
    state->packWidgets.clear();
    for (const auto &pack : state->packs) {
        GtkWidget *row = adw_action_row_new();
        adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row),
                                      chime::settings::packDisplayName(lang, pack.id));
        const std::string status =
            std::string(tr(lang, pack.installed ? Str::PackStatusInstalled : Str::PackStatusNotInstalled)) +
            " · " + pack.targetDir.string();
        adw_action_row_set_subtitle(ADW_ACTION_ROW(row), status.c_str());
        adw_action_row_set_subtitle_selectable(ADW_ACTION_ROW(row), TRUE);

        GtkWidget *progress = gtk_progress_bar_new();
        gtk_widget_set_size_request(progress, 150, -1);
        gtk_widget_set_valign(progress, GTK_ALIGN_CENTER);
        gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(progress), TRUE);
        gtk_widget_set_visible(progress, FALSE);
        adw_action_row_add_suffix(ADW_ACTION_ROW(row), progress);

        GtkWidget *button = gtk_button_new_with_label(
            tr(lang, pack.installed ? Str::DownloadAgain : Str::Download));
        gtk_widget_set_valign(button, GTK_ALIGN_CENTER);
        auto *ctx = new ClickContext{state, pack.id};
        g_signal_connect_data(button, "clicked", G_CALLBACK(onDownloadClicked), ctx,
                              [](gpointer data, GClosure * /*closure*/) {
                                  delete static_cast<ClickContext *>(data);
                              },
                              static_cast<GConnectFlags>(0));
        adw_action_row_add_suffix(ADW_ACTION_ROW(row), button);
        add(group, row);

        PackWidgets widgets;
        widgets.row = row;
        widgets.button = button;
        widgets.progress = progress;
        state->packWidgets.insert_or_assign(pack.id, widgets);
    }
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(group));
    refreshAllPacks(state);
    return page;
}

GtkWidget *buildWindow(GtkApplication *app, AppState *state);
void onActivate(GtkApplication *app, gpointer userData);

void onLanguageChanged(GObject *object, GParamSpec * /*pspec*/, gpointer userData) {
    auto *state = static_cast<AppState *>(userData);
    if (state->rebuildScheduled || state->language.row == nullptr ||
        G_OBJECT(state->language.row) != object) {
        return;
    }
    const std::string pref = selectedValue(state->language);
    if (pref == state->langPreference) {
        return;
    }
    collectConfig(state);
    state->langPreference = pref;
    state->lang = chime::settings::resolveLanguage(pref);
    chime::settings::saveLanguagePreference(state->configDir, pref);
    state->rebuildScheduled = true;
    g_idle_add(
        [](gpointer data) -> gboolean {
            auto *st = static_cast<AppState *>(data);
            st->rebuildScheduled = false;
            st->packWidgets.clear();
            st->scheme.row = nullptr;
            st->language.row = nullptr;
            st->englishToggle.row = nullptr;
            st->voiceHotkey.row = nullptr;
            st->voiceTriggerMode.row = nullptr;
            st->voiceOutputStyle.row = nullptr;
            GtkWidget *oldWindow = st->window;
            st->window = nullptr;
            if (st->app != nullptr) {
                gtk_window_present(GTK_WINDOW(buildWindow(st->app, st)));
            }
            if (oldWindow != nullptr) {
                gtk_window_destroy(GTK_WINDOW(oldWindow));
            }
            return G_SOURCE_REMOVE;
        },
        state);
}

GtkWidget *buildWindow(GtkApplication *app, AppState *state) {
    const Language lang = state->lang;

    GtkWidget *window = adw_application_window_new(app);
    state->window = window;
    gtk_window_set_title(GTK_WINDOW(window), tr(lang, Str::AppTitle));
    gtk_window_set_default_size(GTK_WINDOW(window), 760, 720);
    gtk_widget_set_size_request(window, 620, 520);
    gtk_window_set_icon_name(GTK_WINDOW(window), "chime");

    GtkWidget *toolbar = adw_toolbar_view_new();
    GtkWidget *header = adw_header_bar_new();
    GtkWidget *switcher = adw_view_switcher_new();
    GtkWidget *stack = adw_view_stack_new();

    GtkWidget *generalPage = buildGeneralPage(state);
    GtkWidget *voicePage = buildVoicePage(state);
    GtkWidget *modelsPage = buildModelsPage(state);
    adw_view_stack_add_titled(ADW_VIEW_STACK(stack), generalPage, "general",
                              tr(lang, Str::TabGeneral));
    adw_view_stack_add_titled(ADW_VIEW_STACK(stack), voicePage, "voice", tr(lang, Str::TabVoice));
    adw_view_stack_add_titled(ADW_VIEW_STACK(stack), modelsPage, "models", tr(lang, Str::TabModels));
    GtkWidget *restored =
        adw_view_stack_get_child_by_name(ADW_VIEW_STACK(stack), state->currentPage.c_str());
    if (restored != nullptr) {
        adw_view_stack_set_visible_child(ADW_VIEW_STACK(stack), restored);
    }
    g_signal_connect(stack, "notify::visible-child", G_CALLBACK(+[](GObject *obj, GParamSpec *,
                                                                  gpointer data) {
                         auto *st = static_cast<AppState *>(data);
                         if (GtkWidget *child =
                                 adw_view_stack_get_visible_child(ADW_VIEW_STACK(obj));
                             child != nullptr) {
                             if (const char *name =
                                     adw_view_stack_page_get_name(ADW_VIEW_STACK_PAGE(child));
                                 name != nullptr) {
                                 st->currentPage = name;
                             }
                         }
                     }),
                     state);
    adw_view_switcher_set_stack(ADW_VIEW_SWITCHER(switcher), ADW_VIEW_STACK(stack));
    adw_header_bar_set_title_widget(ADW_HEADER_BAR(header), switcher);

    GtkWidget *applyButton = gtk_button_new_with_label(tr(lang, Str::Save));
    gtk_widget_add_css_class(applyButton, "suggested-action");
    adw_header_bar_pack_end(ADW_HEADER_BAR(header), applyButton);
    g_signal_connect(applyButton, "clicked", G_CALLBACK(onApplyClicked), state);
    GSimpleAction *saveAction = g_simple_action_new("save", nullptr);
    g_signal_connect(saveAction, "activate", G_CALLBACK(onSaveAction), state);
    g_action_map_add_action(G_ACTION_MAP(window), G_ACTION(saveAction));
    g_object_unref(saveAction);
    const char *saveAccels[] = {"<Control>s", nullptr};
    gtk_application_set_accels_for_action(GTK_APPLICATION(app), "win.save", saveAccels);

    state->toastOverlay = adw_toast_overlay_new();
    adw_toast_overlay_set_child(ADW_TOAST_OVERLAY(state->toastOverlay), stack);
    adw_toolbar_view_add_top_bar(ADW_TOOLBAR_VIEW(toolbar), header);
    adw_toolbar_view_set_content(ADW_TOOLBAR_VIEW(toolbar), state->toastOverlay);
    adw_application_window_set_content(ADW_APPLICATION_WINDOW(window), toolbar);

    gtk_window_present(GTK_WINDOW(window));
    return window;
}

void onActivate(GtkApplication *app, gpointer userData) {
    auto *state = static_cast<AppState *>(userData);
    if (state->window != nullptr) {
        gtk_window_present(GTK_WINDOW(state->window));
        return;
    }

    if (!state->configLoaded) {
        char *raw = chime_config_load_default_json();
        if (raw != nullptr) {
            auto parsed = chime::json::parse(raw);
            chime_string_free(raw);
            if (parsed && parsed->isObject()) {
                state->config = std::move(*parsed);
                state->configLoaded = true;
            }
        }
        if (!state->configLoaded) {
            state->config.type = Value::Type::Object;
            state->configLoaded = true;
            showToast(state, tr(state->lang, Str::LoadFailedToast));
        }
        state->proxy = stringField(state->config, "network_proxy", "");
        state->langPreference = chime::settings::loadLanguagePreference(state->configDir);
        state->lang = chime::settings::resolveLanguage(state->langPreference);
    }
    buildWindow(app, state);
}

} // namespace

int main(int argc, char **argv) {
    auto *state = new AppState();
    state->dataDir = chime::settings::resolveDataDir();
    state->configDir = chime::settings::resolveConfigDir();
    AdwApplication *app = adw_application_new("app.tyrchen.chime.Settings", G_APPLICATION_DEFAULT_FLAGS);
    state->app = GTK_APPLICATION(app);
    g_signal_connect(app, "activate", G_CALLBACK(onActivate), state);
    const int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    // `state` is intentionally kept alive for detached download threads until process exit.
    return status;
}
