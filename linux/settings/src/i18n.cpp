#include "i18n.hpp"

#include <cstdlib>
#include <fstream>
#include <map>

#include "json.hpp"

namespace chime::settings {
namespace {

struct Entry {
    const char *zh;
    const char *en;
};

constexpr Entry kEntries[static_cast<std::size_t>(Str::Count)] = {
    {"保存", "Save"},
    {"Chime 设置", "Chime Settings"},
    {"已保存 config.toml", "Saved config.toml"},
    {"保存失败：配置无法写入", "Save failed: could not write config"},
    {"无法读取 config.toml，将使用默认值（保存时写入）",
     "Could not read config.toml; using defaults (written on save)"},
    {"已安装", "Installed"},
    {"未安装", "Not installed"},
    {"下载中…", "Downloading…"},
    {"重新下载", "Download again"},
    {"下载", "Download"},
    {"通用", "General"},
    {"语音", "Voice"},
    {"模型", "Models"},
    {"界面", "Interface"},
    {"界面语言", "Interface language"},
    {"选择设置窗口的显示语言；保存后立即生效", "Choose the settings window language; applies immediately"},
    {"跟随系统", "Follow system"},
    {"简体中文", "简体中文"},
    {"English", "English"},
    {"输入", "Input"},
    {"拼音方案、标点与翻页行为", "Pinyin scheme, punctuation, and paging behavior"},
    {"双拼方案", "Shuangpin scheme"},
    {"全拼或小鹤 / 自然码 / 微软双拼", "Full Pinyin or Xiaohe / Ziranma / Microsoft Shuangpin"},
    {"全拼 (Full)", "Full Pinyin (Full)"},
    {"小鹤双拼 (Xiaohe)", "Xiaohe Shuangpin (Xiaohe)"},
    {"自然码 (Ziranma)", "Ziranma Shuangpin (Ziranma)"},
    {"微软双拼 (Microsoft)", "Microsoft Shuangpin (Microsoft)"},
    {"中英文自动空格", "Automatic CJK/Latin spacing"},
    {"在汉字与英文 / 数字边界插入半角空格",
     "Insert an ASCII space at boundaries between Chinese and English/digits"},
    {"中文标点", "Chinese punctuation"},
    {"将 ASCII 标点转换为全角中文标点（豁免 3.14 / 12:30）",
     "Convert ASCII punctuation to full-width Chinese punctuation (exempts 3.14 / 12:30)"},
    {"候选词数量", "Candidate page size"},
    {"每页显示的候选词个数（3–9）", "Number of candidates shown per page (3–9)"},
    {"中英文切换键", "Chinese/English toggle key"},
    {"轻按切换内联中文 / 英文模式", "Tap to switch inline Chinese/English mode"},
    {"左右 Shift", "Both Shift"},
    {"左 Shift", "Left Shift"},
    {"右 Shift", "Right Shift"},
    {"Caps Lock", "Caps Lock"},
    {"左右 Control", "Both Control"},
    {"左 Control", "Left Control"},
    {"右 Control", "Right Control"},
    {"禁用", "Disabled"},
    {"规范异形词", "Normalize variant words"},
    {"自动将部份→部分、想像→想象等非标准写法规范化",
     "Automatically normalize non-standard variants such as 部份→部分、想像→想象"},
    {"智能与个性化", "Smart & personalization"},
    {"完全离线的本地排序与学习", "Fully offline local ranking and learning"},
    {"CPU 神经重排", "CPU neural reranking"},
    {"模型目录 neural/ 存在时异步重排候选词",
     "Asynchronously rerank candidates when the neural/ model directory exists"},
    {"Emoji 建议", "Emoji suggestions"},
    {"在候选栏显示离线 Emoji 建议", "Show offline Emoji suggestions in the candidate bar"},
    {"颜文字建议", "Kaomoji suggestions"},
    {"在候选栏显示离线颜文字建议", "Show offline kaomoji suggestions in the candidate bar"},
    {"记录训练样本", "Record training samples"},
    {"在本地 user_store.db 记录输入样本（用于个人 LoRA 导出）",
     "Record input samples in the local user_store.db (for personal LoRA export)"},
    {"离线语音输入", "Offline voice dictation"},
    {"按住快捷键语音听写（模型见“模型”页）",
     "Hold the hotkey to dictate (models are managed on the Models page)"},
    {"启用语音输入", "Enable voice dictation"},
    {"在 Fcitx5 / IBus 中启用按住说话听写", "Enable hold-to-talk dictation in Fcitx5 / IBus"},
    {"Linux 语音热键", "Linux voice hotkey"},
    {"按住 / 轻按的修饰键", "Modifier key for hold / tap"},
    {"右 Alt", "Right Alt"},
    {"左 Alt", "Left Alt"},
    {"左右 Alt", "Both Alt"},
    {"触发方式", "Trigger mode"},
    {"按住说话 / 轻按切换 / 混合", "Hold to talk / tap to toggle / hybrid"},
    {"按住说话 (hold)", "Hold to talk (hold)"},
    {"混合 (hybrid)", "Hybrid (hybrid)"},
    {"轻按切换 (toggle)", "Tap to toggle (toggle)"},
    {"实时预览", "Live preview"},
    {"录音过程中在输入框预编辑区显示流式识别结果",
     "Show streaming recognition results in the preedit while recording"},
    {"最长录音秒数", "Max recording seconds"},
    {"单次录音上限（10–1800 秒）", "Maximum duration of a single recording (10–1800 s)"},
    {"输出风格", "Output style"},
    {"识别文本的后处理方式", "Post-processing applied to recognized text"},
    {"轻度整理 (light_clean)", "Light clean (light_clean)"},
    {"书面润色 (written_polish)", "Written polish (written_polish)"},
    {"原样输出 (raw)", "Raw output (raw)"},
    {"上下文偏置", "Context biasing"},
    {"将本地实体与最近文本作为识别提示", "Use local entities and recent text as recognition hints"},
    {"无输入框时复制到剪贴板", "Copy to clipboard when no input field is focused"},
    {"没有可编辑焦点时将结果写入剪贴板（实验性）",
     "Write the result to the clipboard when no editable field has focus (experimental)"},
    {"自定义口头禅", "Custom filler words"},
    {"调试记录", "Debug trace recording"},
    {"本地记录音频与处理轨迹（仅用于离线评测）",
     "Record audio and processing traces locally (offline evaluation only)"},
    {"内存管理", "Memory management"},
    {"语音与改写推理进程的驻留策略", "Residency policy for voice and rewrite inference processes"},
    {"空闲后自动卸载", "Auto-unload when idle"},
    {"空闲时退出语音 / 改写推理进程以释放内存",
     "Exit voice / rewrite inference processes when idle to reclaim memory"},
    {"空闲超时分钟", "Idle timeout (minutes)"},
    {"自动卸载前等待的空闲时间（1–1440 分钟）",
     "Idle time to wait before auto-unloading (1–1440 minutes)"},
    {"可选离线模型包", "Optional offline model packs"},
    {"从 GitHub Releases / Hugging Face 下载并校验 SHA-256，安装到 Chime 数据目录",
     "Download from GitHub Releases / Hugging Face, verify SHA-256, and install into the Chime data directory"},
    {"神经重排模型 (v0.30.0)", "Neural reranker (v0.30.0)"},
    {"语音听写模型 (Qwen3-ASR 0.6B)", "Voice dictation (Qwen3-ASR 0.6B)"},
    {"语音改写模型 (Qwen3 1.7B 4-bit + LoRA)", "Voice rewrite (Qwen3 1.7B 4-bit + LoRA)"},
    {"无法创建管道", "Could not create pipe"},
    {"无法创建子进程", "Could not fork subprocess"},
    {"无效的下载地址: {}", "Invalid download URL: {}"},
    {"下载失败: {}", "Download failed: {}"},
    {"下载失败: HTTP {}", "Download failed: HTTP {}"},
    {"无法写入临时文件: {}", "Could not write temporary file: {}"},
    {"读取下载流失败: {}", "Failed to read download stream: {}"},
    {"无法创建临时解压目录", "Could not create temporary extraction directory"},
    {"解压失败: {}", "Extraction failed: {}"},
    {"无法创建目标目录: {}", "Could not create target directory: {}"},
    {"无法打开文件: {}", "Could not open file: {}"},
    {"无法初始化 SHA-256", "Could not initialize SHA-256"},
    {"未知模型包: {}", "Unknown model pack: {}"},
    {"正在下载 {} ({}/{})", "Downloading {} ({}/{})"},
    {"无法创建临时下载文件", "Could not create temporary download file"},
    {"正在校验 SHA-256…", "Verifying SHA-256…"},
    {"SHA-256 校验失败（期望 {}…，实际 {}…）",
     "SHA-256 verification failed (expected {}…, got {}…)"},
    {"无法写入模型文件: {}", "Could not write model file: {}"},
    {"正在解压…", "Extracting…"},
    {"{} 已安装到 {}", "{} installed to {}"},
};

std::string envString(const char *name) {
    const char *value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

std::string firstLocale() {
    for (const char *name : {"LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"}) {
        std::string value = envString(name);
        if (value.empty()) {
            continue;
        }
        const std::size_t colon = value.find(':');
        if (colon != std::string::npos) {
            value.resize(colon);
        }
        return value;
    }
    return {};
}

} // namespace

const char *tr(Language lang, Str id) {
    const auto index = static_cast<std::size_t>(id);
    if (index >= static_cast<std::size_t>(Str::Count)) {
        return "";
    }
    return lang == Language::ZhCn ? kEntries[index].zh : kEntries[index].en;
}

std::string formatText(std::string_view pattern, const std::vector<std::string> &args) {
    std::string out;
    out.reserve(pattern.size() + 16U);
    std::size_t arg = 0;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '{' && i + 1 < pattern.size() && pattern[i + 1] == '}' &&
            arg < args.size()) {
            out += args[arg++];
            ++i;
        } else {
            out += pattern[i];
        }
    }
    return out;
}

std::string tf(Language lang, Str id, const std::vector<std::string> &args) {
    return formatText(tr(lang, id), args);
}

std::string normalizeLanguagePreference(const std::string &preference) {
    if (preference == "zh_CN" || preference == "en") {
        return preference;
    }
    return "auto";
}

Language languageFromPreference(const std::string &preference, const std::string &locale) {
    if (preference == "zh_CN") {
        return Language::ZhCn;
    }
    if (preference == "en") {
        return Language::En;
    }
    std::string normalized = locale;
    for (char &ch : normalized) {
        if (ch == '-') {
            ch = '_';
        }
    }
    if (normalized == "zh" || normalized.rfind("zh_", 0) == 0) {
        return Language::ZhCn;
    }
    return Language::En;
}

Language resolveLanguage(const std::string &preference) {
    if (preference == "zh_CN") {
        return Language::ZhCn;
    }
    if (preference == "en") {
        return Language::En;
    }
    return languageFromPreference(preference, firstLocale());
}

const char *languagePreferenceValue(Language lang) {
    return lang == Language::ZhCn ? "zh_CN" : "en";
}

std::filesystem::path resolveConfigDir() {
    const std::string xdg = envString("XDG_CONFIG_HOME");
    if (!xdg.empty() && xdg[0] == '/') {
        return std::filesystem::path(xdg) / "chime";
    }
    const std::string home = envString("HOME");
    if (!home.empty()) {
        return std::filesystem::path(home) / ".config" / "chime";
    }
    return std::filesystem::temp_directory_path() / "chime";
}

std::string loadLanguagePreference(const std::filesystem::path &configDir) {
    if (configDir.empty()) {
        return "auto";
    }
    std::ifstream in(configDir / "ui.json", std::ios::binary);
    if (!in) {
        return "auto";
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto parsed = chime::json::parse(text);
    if (!parsed || !parsed->isObject()) {
        return "auto";
    }
    return normalizeLanguagePreference(parsed->stringOr("language", "auto"));
}

bool saveLanguagePreference(const std::filesystem::path &configDir, const std::string &preference) {
    if (configDir.empty()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(configDir, ec);
    if (ec) {
        return false;
    }
    chime::json::Value doc;
    doc.type = chime::json::Value::Type::Object;
    chime::json::Value lang;
    lang.type = chime::json::Value::Type::String;
    lang.string = normalizeLanguagePreference(preference);
    doc.object.insert_or_assign("language", std::move(lang));
    std::ofstream out(configDir / "ui.json", std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out << chime::json::dump(doc) << "\n";
    return static_cast<bool>(out);
}

const char *packDisplayName(Language lang, const std::string &packId) {
    if (packId == "rerank") {
        return tr(lang, Str::PackRerankName);
    }
    if (packId == "voice") {
        return tr(lang, Str::PackVoiceName);
    }
    if (packId == "rewrite") {
        return tr(lang, Str::PackRewriteName);
    }
    return "";
}

} // namespace chime::settings
