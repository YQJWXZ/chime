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
#include "json.hpp"
#include "model_status.hpp"

namespace {

using chime::json::Value;
using chime::settings::ModelPack;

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
    std::string proxy;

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
        (pack.installed ? "已安装 · " : "未安装 · ") + pack.targetDir.string();
    adw_action_row_set_subtitle(ADW_ACTION_ROW(widgets.row), status.c_str());
    if (widgets.button != nullptr) {
        gtk_button_set_label(GTK_BUTTON(widgets.button),
                             busy ? "下载中…" : (pack.installed ? "重新下载" : "下载"));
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
    showToast(state, ok ? "已保存 config.toml" : "保存失败：配置无法写入");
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
    std::thread([state, packId, dataDir, proxy]() {
        chime::settings::downloadPackAsync(
            packId, dataDir, proxy,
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

GtkWidget *buildGeneralPage(AppState *state) {
    GtkWidget *page = adw_preferences_page_new();
    adw_preferences_page_set_title(ADW_PREFERENCES_PAGE(page), "通用");
    adw_preferences_page_set_icon_name(ADW_PREFERENCES_PAGE(page), "preferences-system-symbolic");

    GtkWidget *inputGroup = makeGroup("输入", "拼音方案、标点与翻页行为");
    add(inputGroup,
        makeComboRow(
            "双拼方案", "全拼或小鹤 / 自然码 / 微软双拼",
            {{"full", "全拼 (Full)"},
             {"xiaohe", "小鹤双拼 (Xiaohe)"},
             {"ziranma", "自然码 (Ziranma)"},
             {"microsoft", "微软双拼 (Microsoft)"}},
            stringField(state->config, "scheme", "full"), &state->scheme));
    state->panguSpacing =
        makeSwitchRow("中英文自动空格", "在汉字与英文 / 数字边界插入半角空格",
                      boolField(state->config, "pangu_spacing", true));
    add(inputGroup, state->panguSpacing);
    state->chinesePunctuation =
        makeSwitchRow("中文标点", "将 ASCII 标点转换为全角中文标点（豁免 3.14 / 12:30）",
                      boolField(state->config, "chinese_punctuation", true));
    add(inputGroup, state->chinesePunctuation);
    state->pageSize = makeSpinRow("候选词数量", "每页显示的候选词个数（3–9）", 3, 9, 1,
                                  static_cast<double>(intField(state->config, "page_size", 5)));
    add(inputGroup, state->pageSize);
    add(inputGroup,
        makeComboRow(
            "中英文切换键", "轻按切换内联中文 / 英文模式",
            {{"both_shift", "左右 Shift"},
             {"left_shift", "左 Shift"},
             {"right_shift", "右 Shift"},
             {"caps_lock", "Caps Lock"},
             {"both_control", "左右 Control"},
             {"left_control", "左 Control"},
             {"right_control", "右 Control"},
             {"none", "禁用"}},
            stringField(state->config, "english_toggle_key", "both_shift"),
            &state->englishToggle));
    state->normalizeVariants =
        makeSwitchRow("规范异形词", "自动将部份→部分、想像→想象等非标准写法规范化",
                      boolField(state->config, "normalize_variants", true));
    add(inputGroup, state->normalizeVariants);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(inputGroup));

    GtkWidget *smartGroup = makeGroup("智能与个性化", "完全离线的本地排序与学习");
    state->cpuRerank =
        makeSwitchRow("CPU 神经重排", "模型目录 neural/ 存在时异步重排候选词",
                      boolField(state->config, "cpu_rerank_enabled", true));
    add(smartGroup, state->cpuRerank);
    state->emojiSuggestions =
        makeSwitchRow("Emoji 建议", "在候选栏显示离线 Emoji 建议",
                      boolField(state->config, "emoji_suggestions", true));
    add(smartGroup, state->emojiSuggestions);
    state->kaomojiSuggestions =
        makeSwitchRow("颜文字建议", "在候选栏显示离线颜文字建议",
                      boolField(state->config, "kaomoji_suggestions", true));
    add(smartGroup, state->kaomojiSuggestions);
    state->recordTraining =
        makeSwitchRow("记录训练样本", "在本地 user_store.db 记录输入样本（用于个人 LoRA 导出）",
                      boolField(state->config, "record_training_samples", false));
    add(smartGroup, state->recordTraining);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(smartGroup));
    return page;
}

GtkWidget *buildVoicePage(AppState *state) {
    GtkWidget *page = adw_preferences_page_new();
    adw_preferences_page_set_title(ADW_PREFERENCES_PAGE(page), "语音");
    adw_preferences_page_set_icon_name(ADW_PREFERENCES_PAGE(page), "audio-input-microphone-symbolic");

    Value voice;
    voice.type = Value::Type::Object;
    if (const Value *existing = member(state->config, "voice");
        existing != nullptr && existing->isObject()) {
        voice = *existing;
    }

    GtkWidget *dictation = makeGroup("离线语音输入", "按住快捷键语音听写（模型见“模型”页）");
    state->voiceEnabled =
        makeSwitchRow("启用语音输入", "在 Fcitx5 / IBus 中启用按住说话听写",
                      boolField(voice, "enabled", false));
    add(dictation, state->voiceEnabled);
    add(dictation,
        makeComboRow(
            "Linux 语音热键", "按住 / 轻按的修饰键",
            {{"right_control", "右 Control"},
             {"left_control", "左 Control"},
             {"both_control", "左右 Control"},
             {"right_alt", "右 Alt"},
             {"left_alt", "左 Alt"},
             {"both_alt", "左右 Alt"},
             {"right_shift", "右 Shift"},
             {"left_shift", "左 Shift"},
             {"none", "禁用"}},
            stringField(voice, "linux_hotkey", "right_control"), &state->voiceHotkey));
    add(dictation,
        makeComboRow(
            "触发方式", "按住说话 / 轻按切换 / 混合",
            {{"hold", "按住说话 (hold)"},
             {"hybrid", "混合 (hybrid)"},
             {"toggle", "轻按切换 (toggle)"}},
            stringField(voice, "trigger_mode", "hold"), &state->voiceTriggerMode));
    state->voiceLivePreview =
        makeSwitchRow("实时预览", "录音过程中在输入框预编辑区显示流式识别结果",
                      boolField(voice, "live_preview", true));
    add(dictation, state->voiceLivePreview);
    state->voiceMaxRecord =
        makeSpinRow("最长录音秒数", "单次录音上限（10–1800 秒）", 10, 1800, 10,
                    static_cast<double>(intField(voice, "max_record_secs", 600)));
    add(dictation, state->voiceMaxRecord);
    add(dictation,
        makeComboRow(
            "输出风格", "识别文本的后处理方式",
            {{"light_clean", "轻度整理 (light_clean)"},
             {"written_polish", "书面润色 (written_polish)"},
             {"raw", "原样输出 (raw)"}},
            stringField(voice, "output_style", "light_clean"), &state->voiceOutputStyle));
    state->voiceContextBiasing =
        makeSwitchRow("上下文偏置", "将本地实体与最近文本作为识别提示",
                      boolField(voice, "context_biasing", true));
    add(dictation, state->voiceContextBiasing);
    state->voiceClipboardFallback =
        makeSwitchRow("无输入框时复制到剪贴板", "没有可编辑焦点时将结果写入剪贴板（实验性）",
                      boolField(voice, "allow_clipboard_fallback", false));
    add(dictation, state->voiceClipboardFallback);
    state->voiceCustomFillers = makeEntryRow(
        "自定义口头禅", stringField(voice, "custom_fillers", ""));
    add(dictation, state->voiceCustomFillers);
    state->voiceDebugMode =
        makeSwitchRow("调试记录", "本地记录音频与处理轨迹（仅用于离线评测）",
                      boolField(voice, "debug_mode", false));
    add(dictation, state->voiceDebugMode);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(dictation));

    GtkWidget *memory = makeGroup("内存管理", "语音与改写推理进程的驻留策略");
    state->voiceAutoUnload =
        makeSwitchRow("空闲后自动卸载", "空闲时退出语音 / 改写推理进程以释放内存",
                      boolField(voice, "auto_unload_idle", false));
    add(memory, state->voiceAutoUnload);
    state->voiceIdleMinutes =
        makeSpinRow("空闲超时分钟", "自动卸载前等待的空闲时间（1–1440 分钟）", 1, 1440, 1,
                    static_cast<double>(intField(voice, "idle_unload_minutes", 5)));
    add(memory, state->voiceIdleMinutes);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), ADW_PREFERENCES_GROUP(memory));
    return page;
}

GtkWidget *buildModelsPage(AppState *state) {
    GtkWidget *page = adw_preferences_page_new();
    adw_preferences_page_set_title(ADW_PREFERENCES_PAGE(page), "模型");
    adw_preferences_page_set_icon_name(ADW_PREFERENCES_PAGE(page), "folder-download-symbolic");

    GtkWidget *group = makeGroup("可选离线模型包",
                                 "从 GitHub Releases / Hugging Face 下载并校验 SHA-256，安装到 Chime 数据目录");
    state->packs = chime::settings::resolveModelPacks(state->dataDir);
    for (const auto &pack : state->packs) {
        GtkWidget *row = adw_action_row_new();
        adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), pack.name.c_str());
        const std::string status =
            (pack.installed ? "已安装 · " : "未安装 · ") + pack.targetDir.string();
        adw_action_row_set_subtitle(ADW_ACTION_ROW(row), status.c_str());
        adw_action_row_set_subtitle_selectable(ADW_ACTION_ROW(row), TRUE);

        GtkWidget *progress = gtk_progress_bar_new();
        gtk_widget_set_size_request(progress, 150, -1);
        gtk_widget_set_valign(progress, GTK_ALIGN_CENTER);
        gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(progress), TRUE);
        gtk_widget_set_visible(progress, FALSE);
        adw_action_row_add_suffix(ADW_ACTION_ROW(row), progress);

        GtkWidget *button = gtk_button_new_with_label(pack.installed ? "重新下载" : "下载");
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
    return page;
}

void onActivate(GtkApplication *app, gpointer userData) {
    auto *state = static_cast<AppState *>(userData);
    if (state->window != nullptr) {
        gtk_window_present(GTK_WINDOW(state->window));
        return;
    }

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
        showToast(state, "无法读取 config.toml，将使用默认值（保存时写入）");
    }
    state->proxy = stringField(state->config, "network_proxy", "");

    GtkWidget *window = adw_application_window_new(app);
    state->window = window;
    gtk_window_set_title(GTK_WINDOW(window), "Chime 设置");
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
    adw_view_stack_add_titled(ADW_VIEW_STACK(stack), generalPage, "general", "通用");
    adw_view_stack_add_titled(ADW_VIEW_STACK(stack), voicePage, "voice", "语音");
    adw_view_stack_add_titled(ADW_VIEW_STACK(stack), modelsPage, "models", "模型");
    adw_view_switcher_set_stack(ADW_VIEW_SWITCHER(switcher), ADW_VIEW_STACK(stack));
    adw_header_bar_set_title_widget(ADW_HEADER_BAR(header), switcher);

    GtkWidget *applyButton = gtk_button_new_with_label("保存");
    gtk_widget_add_css_class(applyButton, "suggested-action");
    g_signal_connect(applyButton, "clicked", G_CALLBACK(onApplyClicked), state);
    adw_header_bar_pack_end(ADW_HEADER_BAR(header), applyButton);
    GSimpleAction *saveAction = g_simple_action_new("save", nullptr);
    g_signal_connect(saveAction, "activate", G_CALLBACK(onSaveAction), state);
    g_action_map_add_action(G_ACTION_MAP(window), G_ACTION(saveAction));
    g_object_unref(saveAction);
    const char *saveAccels[] = {"<Control>s", nullptr};
    gtk_application_set_accels_for_action(app, "win.save", saveAccels);

    state->toastOverlay = adw_toast_overlay_new();
    adw_toast_overlay_set_child(ADW_TOAST_OVERLAY(state->toastOverlay), stack);
    adw_toolbar_view_add_top_bar(ADW_TOOLBAR_VIEW(toolbar), header);
    adw_toolbar_view_set_content(ADW_TOOLBAR_VIEW(toolbar), state->toastOverlay);
    adw_application_window_set_content(ADW_APPLICATION_WINDOW(window), toolbar);

    gtk_window_present(GTK_WINDOW(window));
}

} // namespace

int main(int argc, char **argv) {
    auto *state = new AppState();
    state->dataDir = chime::settings::resolveDataDir();
    AdwApplication *app = adw_application_new("app.tyrchen.chime.Settings", G_APPLICATION_DEFAULT_FLAGS);
    state->app = GTK_APPLICATION(app);
    g_signal_connect(app, "activate", G_CALLBACK(onActivate), state);
    const int status = g_application_run(G_APPLICATION(app), argc, argv);
    g_object_unref(app);
    // `state` is intentionally kept alive for detached download threads until process exit.
    return status;
}
