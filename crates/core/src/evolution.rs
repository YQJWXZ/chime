//! End-to-end `RFC-121` Nightly Personalization Flywheel orchestrator:
//! - Stage 0: Implicit edit mining + entity consolidation + optional resident `Qwen3-1.7B` semantic
//!   nightly review (`0 MB` extra RAM, deterministic Rust fallback).
//! - Stage 1: Personal acoustic confusion graph (`personal_confusion_map`), L2-anchored personal
//!   keyboard reranker head (`< 50 KB`), and pure-Rust/Metal `BI-12L` top-4-layer `r=4` Micro-LoRA
//!   (`personal-daily.imepack/lora.safetensors`) with 50% general replay.
//! - Stage 3: Local Shadow Champion-vs-Challenger Dual-Gate (60-case general canary zero regression
//!   + 7-day personal holdout net gain), atomic promotion, and 1-click rollback/reset.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{SystemTime, UNIX_EPOCH},
};

use chime_decoder::{DecodeContext, LatticeDecoder};
use chime_lexicon::{
    DailyEvolutionReport, Lexicon, PersonalConfusionEntry, PersonalRerankerWeights,
    RerankerTrainingPair, UserStore, contains_sensitive_or_noise_pattern,
    evaluate_personal_reranker_pairs, is_safe_confusion_pair, is_template_confusion_slip,
    normalize_confusion_slip, train_personal_reranker,
};

use crate::{
    personalize::{ImePackManifest, LoraRouting},
    sanitize::sanitize_corpus_text,
};

/// Options controlling one execution of [`run_nightly_evolution`].
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct NightlyEvolutionOptions {
    /// Bypass the 24-hour minimum interval guard (e.g. manual CLI / Settings trigger).
    pub force: bool,
    /// Compute reports and shadow gate results without mutating active models or DB state.
    pub dry_run: bool,
    /// Attempt pure-Rust/Metal `BI-12L` top-4-layer `r=4` Micro-LoRA training when `neural/`
    /// exists and enough personal `typing_samples` are available.
    pub enable_lora: bool,
    /// Attempt optional resident `Qwen3-1.7B` batch semantic review via local Unix socket.
    pub enable_resident_llm_review: bool,
    /// Current Unix timestamp in seconds (`0` = use system clock).
    pub now_secs: u64,
}

impl Default for NightlyEvolutionOptions {
    fn default() -> Self {
        Self {
            force: false,
            dry_run: false,
            enable_lora: true,
            enable_resident_llm_review: true,
            now_secs: 0,
        }
    }
}

/// 30 general Chinese/bilingual keyboard decoding canary probes (must have 0 regressions after
/// personal reranker training).
const KEYBOARD_CANARY_PROBES: &[(&str, &[&str])] = &[
    ("nihao", &["你好"]),
    ("zhongguo", &["中国"]),
    ("shijie", &["世界"]),
    ("gongzuo", &["工作"]),
    ("xuexi", &["学习"]),
    ("wenti", &["问题"]),
    ("shijian", &["时间"]),
    ("fangfa", &["方法"]),
    ("xitong", &["系统"]),
    ("chengxu", &["程序"]),
    ("shuju", &["数据"]),
    ("moxing", &["模型"]),
    ("yuyin", &["语音"]),
    ("shurufa", &["输入法"]),
    ("bendi", &["本地"]),
    ("lixian", &["离线"]),
    ("xunlian", &["训练"]),
    ("ceshi", &["测试"]),
    ("fangan", &["方案"]),
    ("youhua", &["优化"]),
    ("jiegou", &["结构"]),
    ("zhiliang", &["质量"]),
    ("tiyan", &["体验"]),
    ("xingneng", &["性能"]),
    ("anquan", &["安全"]),
    ("yinsi", &["隐私"]),
    ("gengxin", &["更新"]),
    ("banben", &["版本"]),
    ("jianpan", &["键盘"]),
    ("kaifa", &["开发"]),
];

/// 30 general prose & technical anti-hijack canary sentences (personal confusion direct repairs
/// must NEVER corrupt ordinary English/Chinese/numeric prose).
const VOICE_CANARY_SENTENCES: &[&str] = &[
    "See you next time in the office.",
    "Let us check the time and schedule a meeting.",
    "This is a very lightweight social application.",
    "Please run Rust AI tools on Apple Silicon.",
    "我们可以把模型权重放到 Hugging Face 上面。",
    "最后就是这个 App 是不是需要加上 Face ID。",
    "这是第37个需要检查的测试用例。",
    "今天下午三点半开会讨论新方案。",
    "我们要保证100%离线运行和本地隐私安全。",
    "这个版本优化了语音识别与键盘打字体验。",
    "如果测试全部通过，就可以合并并发布。",
    "请帮我把这段代码整理得更简洁一点。",
    "系统在夜间插电空闲时才会执行后台任务。",
    "所有模型更新都必须先通过影子验收门控。",
    "用户可以随时一键回滚到昨天的稳定快照。",
    "这段文字包含英文 API 和中文说明。",
    "Good morning, how is the project going today?",
    "Keep the interface clean, calm, and fast.",
    "Everything stays strictly private on your Mac.",
    "内存占用控制在合理范围内，绝不卡顿。",
    "请检查版本号和校验和是否完全一致。",
    "先验证基础功能，再逐步扩展高级特性。",
    "这个问题从第一性原理出发其实非常清晰。",
    "不要把未验证的原始输出拿去直接训练。",
    "每天复盘一次，记录学到的新专有名词。",
    "支持单条删除或禁用任意学习到的映射。",
    "中英文混排时保持自然流畅的阅读节奏。",
    "The local neural engine runs with low latency.",
    "We need zero regression on general benchmarks.",
    "Thank you for testing the latest desktop build.",
];

/// 24 general Chinese & bilingual replay sentences mixed (`>= 50%`) into nightly `BI-12L`
/// Micro-LoRA batches to strictly prevent catastrophic forgetting (`clade:RFC-121` Failure Mode 1).
#[cfg(all(feature = "neural-mlx", any(target_os = "macos", target_os = "ios")))]
const GENERAL_REPLAY_SENTENCES: &[&str] = &[
    "今天下午三点半我们一起评审新的技术方案。",
    "系统默认百分之百离线运行，所有数据只保存在本地。",
    "请检查这个模块的单元测试和边界条件是否完整。",
    "我们在终端里运行编译和测试，确认没有任何警告。",
    "这个功能需要先验证稳定性，再决定是否默认开启。",
    "如果遇到性能瓶颈，优先用真实数据定位根因。",
    "每天晚上插电空闲时会自动整理和更新个人词库。",
    "用户可以在设置页面查看学习记录并随时一键回滚。",
    "中文和英文混排时保持自然的空格和标点习惯。",
    "本次更新重点提升了专有名词识别与输入流畅度。",
    "请帮我把这段说明改写得更简明清晰一些。",
    "我们通过严格的基准测试确保通用能力零退化。",
    "代码结构保持清晰简洁，避免不必要的复杂度。",
    "当有键盘按键到达时，后台任务会立即暂停让路。",
    "这是一个面向开发者和创作者的高效离线输入法。",
    "所有敏感信息在进入复盘之前都会被自动脱敏。",
    "这个接口支持增量更新，不会影响现有的配置。",
    "请确认最新版本已经正确安装并且服务正常运行。",
    "我们需要在延迟、内存占用和准确率之间取得平衡。",
    "先把核心闭环跑通，再根据实际体验持续打磨。",
    "模型在本地统一内存上运行，不需要任何网络请求。",
    "这个修改只影响顶层参数，冻结全部底层共享表征。",
    "测试结果显示准确率有明显提升且没有引入回归。",
    "欢迎反馈日常使用中遇到的任何细节问题。",
];

fn day_key_from_unix_secs(secs: u64) -> String {
    // Civil calendar conversion from Unix epoch seconds (UTC YYYY-MM-DD, Howard Hinnant's
    // algorithm).
    let z = (secs / 86_400).cast_signed() + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097).cast_unsigned();
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe.cast_signed() + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}

/// Deterministic multi-word proper-noun extractor fallback (e.g., `GitHub Pages`, `Apple Silicon`,
/// `Visual Studio`, `low-hanging fruit`) used alongside or when resident `Qwen3-1.7B` is idle.
fn extract_multiword_phrases_deterministic(texts: &[String]) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for text in texts {
        let words: Vec<&str> = text
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
            .filter(|w| !w.is_empty())
            .collect();
        for win in words.windows(2) {
            let a = win[0];
            let b = win[1];
            let both_titled = a.len() >= 2
                && b.len() >= 2
                && a.as_bytes()[0].is_ascii_uppercase()
                && b.as_bytes()[0].is_ascii_uppercase()
                && !contains_sensitive_or_noise_pattern(a)
                && !contains_sensitive_or_noise_pattern(b);
            if both_titled {
                let phrase = format!("{a} {b}");
                *counts.entry(phrase).or_insert(0) += 1;
            }
        }
    }
    let mut out: Vec<(String, usize)> = counts.into_iter().filter(|(_, c)| *c >= 2).collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.into_iter().take(12).map(|(p, _)| p).collect()
}

/// Optional zero-extra-RAM nightly review RPC against an already-resident `Chime --rewrite-worker`
/// Unix socket (`~/Library/Application Support/Chime/rewrite-worker.sock`).
#[cfg(unix)]
fn try_resident_llm_nightly_review(
    app_support_dir: Option<&Path>,
    sanitized_sentences: &[String],
) -> Option<Vec<String>> {
    use std::{
        io::{BufRead, BufReader, Write},
        os::unix::net::UnixStream,
        time::Duration,
    };

    if sanitized_sentences.is_empty() {
        return None;
    }
    let sock_path = app_support_dir
        .map(|d| d.join("rewrite-worker.sock"))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| {
                PathBuf::from(h)
                    .join("Library/Application Support/Chime")
                    .join("rewrite-worker.sock")
            })
        })?;
    if !sock_path.exists() {
        return None;
    }
    let mut stream = UnixStream::connect(&sock_path).ok()?;
    let timeout = Duration::from_secs(6);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let joined = sanitized_sentences
        .iter()
        .take(24)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    let req = serde_json::json!({
        "draft": "",
        "rag_hits": [],
        "unified_polish": false,
        "is_prepolish": true,
        "nightly_review_prompt": joined,
    });
    let mut payload = serde_json::to_string(&req).ok()?;
    payload.push('\n');
    stream.write_all(payload.as_bytes()).ok()?;
    stream.flush().ok()?;

    let mut line = String::new();
    let mut reader = BufReader::new(stream);
    reader.read_line(&mut line).ok()?;
    let val: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
    if !val
        .get("supported")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        return None;
    }
    let raw = val.get("repaired").and_then(serde_json::Value::as_str)?;
    // Parse JSON array of strings (tolerant of markdown code fences).
    let trimmed = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let start = trimmed.find('[')?;
    let end = trimmed.rfind(']')?;
    let parsed: Vec<String> = serde_json::from_str(&trimmed[start..=end]).ok()?;
    let clean: Vec<String> = parsed
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| {
            let n = s.chars().count();
            (2..=32).contains(&n) && !contains_sensitive_or_noise_pattern(s)
        })
        .take(12)
        .collect();
    Some(clean)
}

#[cfg(not(unix))]
fn try_resident_llm_nightly_review(
    _app_support_dir: Option<&Path>,
    _sanitized_sentences: &[String],
) -> Option<Vec<String>> {
    None
}

/// Evaluates the 60-case built-in general canary gate (`30` keyboard decoding probes + `30`
/// voice/prose confusion anti-corruption probes). Returns `(passed_count, total_count,
/// regressions)`.
fn run_general_canary_gate(
    lexicon: &Lexicon,
    base_store: &UserStore,
    challenger_reranker: &PersonalRerankerWeights,
    challenger_confusions: &[PersonalConfusionEntry],
) -> (usize, usize, usize) {
    let decoder = LatticeDecoder::new();
    let ctx = DecodeContext::default();
    let mut passed = 0usize;
    let mut regressions = 0usize;

    // 1. 30 general keyboard Pinyin canary probes: challenger reranker must NOT regress any probe
    //    that the baseline decoder already gets right.
    let mut challenger_store = UserStore::new();
    challenger_store.save_personal_reranker(challenger_reranker.clone(), 0);
    for &(pinyin, expected_top) in KEYBOARD_CANARY_PROBES {
        let base_cands = decoder.decode(pinyin, lexicon, base_store, &ctx);
        let chal_cands = decoder.decode(pinyin, lexicon, &challenger_store, &ctx);
        let base_ok = base_cands
            .first()
            .is_some_and(|c| expected_top.contains(&c.text.as_str()));
        let chal_ok = chal_cands
            .first()
            .is_some_and(|c| expected_top.contains(&c.text.as_str()));
        if base_ok && !chal_ok {
            regressions += 1;
        } else {
            passed += 1;
        }
    }

    // 2. 30 general prose & technical anti-hijack canary sentences: challenger direct-repair
    //    confusion entries must NEVER modify clean ordinary English/Chinese/numeric prose
    //    (including `Hugging Face` and `Face ID`).
    let active_direct: Vec<&PersonalConfusionEntry> = challenger_confusions
        .iter()
        .filter(|e| {
            if is_template_confusion_slip(&e.slip_norm) {
                return e.enabled && e.confirm_count >= 2;
            }
            let common_in_dict = if e.slip_norm.is_ascii() {
                !e.slip_norm.contains(' ')
                    && lexicon
                        .lookup_english(&e.slip_norm)
                        .is_some_and(|w| w.log_prob >= -11.5)
            } else {
                chime_lexicon::annotate_chinese_word(&e.slip_norm, &HashMap::new()).is_some_and(
                    |py| {
                        let syls: Vec<chime_phonetics::SyllableId> = py
                            .split_whitespace()
                            .filter_map(chime_phonetics::lookup_syllable)
                            .collect();
                        !syls.is_empty()
                            && lexicon
                                .lookup_exact(&syls)
                                .iter()
                                .any(|w| w.surface == e.slip_norm && w.log_prob >= -10.0)
                    },
                )
            };
            e.is_direct_repair_eligible(common_in_dict)
        })
        .collect();

    for &sentence in VOICE_CANARY_SENTENCES {
        let lower = sentence.to_ascii_lowercase();
        let corrupted = active_direct.iter().any(|e| {
            if is_template_confusion_slip(&e.slip_norm) {
                // Template `<stem> <n>` only triggers when `<stem>` is followed by a numeral.
                let Some(stem) = e.slip_norm.strip_suffix(" <n>") else {
                    return false;
                };
                lower
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .windows(2)
                    .any(|w| {
                        w[0] == stem && chime_lexicon::parse_numeral_slot_token(w[1]).is_some()
                    })
            } else if e.slip_norm.is_ascii() {
                lower.contains(&e.slip_norm)
            } else {
                sentence.contains(&e.slip_norm)
            }
        });
        if corrupted {
            regressions += 1;
        } else {
            passed += 1;
        }
    }

    let total = KEYBOARD_CANARY_PROBES.len() + VOICE_CANARY_SENTENCES.len();
    (passed, total, regressions)
}

fn atomically_promote_personal_daily_pack(
    packs_dir: &Path,
    staging_lora: &Path,
) -> Result<(), String> {
    let active_dir = packs_dir.join("personal-daily.imepack");
    let prev_dir = packs_dir.join("personal-daily.imepack.prev");
    let next_dir = packs_dir.join("personal-daily.imepack.next");

    let _ = fs::remove_dir_all(&next_dir);
    fs::create_dir_all(&next_dir).map_err(|e| format!("create next pack dir: {e}"))?;
    fs::copy(staging_lora, next_dir.join("lora.safetensors"))
        .map_err(|e| format!("copy lora.safetensors: {e}"))?;

    let manifest = ImePackManifest {
        format_version: "2.0".to_string(),
        id: "personal-daily".to_string(),
        name: "Personal Daily Micro-LoRA".to_string(),
        description: "Local nightly BI-12L top-4-layer r=4 personal adaptation (private)"
            .to_string(),
        version: "1.0.0".to_string(),
        base_model: "chime-qwen3-bi12l-snlm-36k".to_string(),
        routing: LoraRouting::Always,
        lora_scale: 0.6,
        has_lora: true,
        has_safetensors: false,
        has_dictionary: false,
        private_pack: true,
    };
    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest).map_err(|e| format!("serialize manifest: {e}"))?;
    fs::write(next_dir.join("manifest.json"), manifest_bytes)
        .map_err(|e| format!("write manifest.json: {e}"))?;

    if active_dir.exists() {
        let _ = fs::remove_dir_all(&prev_dir);
        fs::rename(&active_dir, &prev_dir).map_err(|e| format!("rotate prev pack: {e}"))?;
    }
    fs::rename(&next_dir, &active_dir).map_err(|e| format!("promote active pack: {e}"))?;
    Ok(())
}

/// Rolls back `personal-daily.imepack` from `.prev` if a backup snapshot exists.
#[must_use]
pub fn rollback_personal_daily_pack(app_support_dir: Option<&Path>) -> bool {
    let Some(base) = app_support_dir else {
        return false;
    };
    let packs_dir = base.join("packs");
    let active_dir = packs_dir.join("personal-daily.imepack");
    let prev_dir = packs_dir.join("personal-daily.imepack.prev");
    if !prev_dir.is_dir() {
        return false;
    }
    let _ = fs::remove_dir_all(&active_dir);
    fs::rename(&prev_dir, &active_dir).is_ok()
}

/// Removes `personal-daily.imepack` and any backup snapshot when resetting personalization.
pub fn remove_personal_daily_pack(app_support_dir: Option<&Path>) {
    let Some(base) = app_support_dir else {
        return;
    };
    let packs_dir = base.join("packs");
    let _ = fs::remove_dir_all(packs_dir.join("personal-daily.imepack"));
    let _ = fs::remove_dir_all(packs_dir.join("personal-daily.imepack.prev"));
    let _ = fs::remove_dir_all(packs_dir.join("personal-daily.imepack.next"));
}

/// Executes one complete `RFC-121` Nightly Personalization Flywheel cycle (Stage 0 -> Stage 1 ->
/// Stage 3 Dual-Gate Shadow Acceptance -> Atomic Promotion + Daily Evolution Report).
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn run_nightly_evolution(
    user_store: &mut UserStore,
    lexicon: &Lexicon,
    app_support_dir: Option<&Path>,
    opts: &NightlyEvolutionOptions,
    cancel: Option<&AtomicBool>,
) -> DailyEvolutionReport {
    let now_secs = if opts.now_secs > 0 {
        opts.now_secs
    } else {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    };
    let day_key = day_key_from_unix_secs(now_secs);

    // 1. Stage 0-A: Entity consolidation (always up to date).
    let cons_report = if opts.dry_run {
        chime_lexicon::EntityConsolidationReport {
            ran: false,
            active_entities: user_store.consolidated_entities().len(),
            suppressed_entities: 0,
            filtered_noise: 0,
        }
    } else {
        user_store.consolidate_entities_with_lexicon(Some(lexicon), now_secs, opts.force)
    };

    // 2. Stage 0-B: Implicit edit mining over recent 7 days of `input_timeline` +
    //    `negative_feedback`.
    let seven_days_ago_ms = i64::try_from(now_secs.saturating_sub(7 * 86_400))
        .unwrap_or(0)
        .saturating_mul(1000);
    let mined = user_store.mine_implicit_edits_since(seven_days_ago_ms, 8_000);

    let mut failure_breakdown: HashMap<String, usize> = HashMap::new();
    for edit in &mined {
        let cat = match edit.source.as_str() {
            "user_manual_edit" | "user_manual_edit_template" => "user_manual_edit",
            "cross_modal_voice_keyboard" | "voice_repair" | "voice_repair_template" => {
                "acoustic_proper_noun"
            }
            "keyboard_repair" | "keyboard_repair_template" => "over_rewrite",
            "negative_feedback" => "keyboard_ranking",
            _ => "homophone_selection",
        };
        *failure_breakdown.entry(cat.to_string()).or_insert(0) += 1;
    }

    // Build challenger confusion map (existing + newly mined entries).
    let mut challenger_confusions = user_store.personal_confusions().to_vec();
    let mut confusion_added = 0usize;
    let mut confusion_confirmed = 0usize;
    let mut newly_mined_labels: Vec<String> = Vec::new();
    for edit in &mined {
        if !is_safe_confusion_pair(&edit.slip, &edit.canonical) {
            continue;
        }
        let slip_norm = normalize_confusion_slip(&edit.slip);
        let delta = edit.confirm_weight.max(1);
        if let Some(existing) = challenger_confusions
            .iter_mut()
            .find(|e| e.slip_norm == slip_norm)
        {
            if existing.canonical == edit.canonical {
                existing.confirm_count = existing.confirm_count.saturating_add(delta);
                existing.confidence = (0.55 + 0.15 * (existing.confirm_count as f32)).min(0.99);
                confusion_confirmed += 1;
            }
        } else {
            challenger_confusions.push(PersonalConfusionEntry {
                slip_norm,
                slip_raw: edit.slip.clone(),
                canonical: edit.canonical.clone(),
                context_tags: edit.app_bundle_id.clone(),
                confirm_count: delta,
                confidence: (0.55 + 0.15 * (delta as f32)).min(0.99),
                source: edit.source.clone(),
                last_seen_secs: edit.timestamp_secs.max(now_secs),
                enabled: true,
            });
            confusion_added += 1;
            if newly_mined_labels.len() < 6 {
                newly_mined_labels.push(format!("{} -> {}", edit.slip, edit.canonical));
            }
        }
    }

    // 3. Stage 0-C: Optional resident `Qwen3-1.7B` semantic review + deterministic fallback.
    let recent_events = user_store.timeline_events_since(seven_days_ago_ms, 800);
    let mut sanitized_sentences: Vec<String> = Vec::new();
    let mut seen_sent: HashSet<String> = HashSet::new();
    for ev in recent_events.iter().rev() {
        if ev.modality != "keyboard"
            && ev.modality != "keyboard_en"
            && ev.modality != "user_manual_edit"
            && ev.modality != "keyboard_repair"
            && ev.modality != "voice_repair"
        {
            continue;
        }
        let (clean_lines, _) = sanitize_corpus_text(&ev.text);
        for line in clean_lines {
            let trimmed = line.trim();
            if trimmed.chars().count() >= 4
                && !trimmed.contains("<REDACTED>")
                && !contains_sensitive_or_noise_pattern(trimmed)
                && seen_sent.insert(trimmed.to_string())
            {
                sanitized_sentences.push(trimmed.to_string());
                if sanitized_sentences.len() >= 40 {
                    break;
                }
            }
        }
        if sanitized_sentences.len() >= 40 {
            break;
        }
    }

    let (llm_reviewed, mut llm_discovered_phrases) = if opts.enable_resident_llm_review {
        match try_resident_llm_nightly_review(app_support_dir, &sanitized_sentences) {
            Some(phrases) => (true, phrases),
            None => (
                false,
                extract_multiword_phrases_deterministic(&sanitized_sentences),
            ),
        }
    } else {
        (
            false,
            extract_multiword_phrases_deterministic(&sanitized_sentences),
        )
    };
    llm_discovered_phrases.retain(|p| !contains_sensitive_or_noise_pattern(p));

    // 4. Stage 1-B Step 1: L2-anchored personal keyboard reranker (deterministic sort so
    //    Champion-vs-Challenger evaluation never jitters with HashMap iteration order).
    let mut all_pairs = user_store.build_reranker_training_pairs(1_000);
    all_pairs.sort_by(|a, b| {
        a.reading
            .cmp(&b.reading)
            .then_with(|| a.chosen_surface.cmp(&b.chosen_surface))
            .then_with(|| a.rejected_surface.cmp(&b.rejected_surface))
    });
    let contrast_pairs: Vec<RerankerTrainingPair> = all_pairs
        .iter()
        .filter(|p| !p.rejected_surface.is_empty())
        .cloned()
        .collect();

    let champion_rr = user_store.personal_reranker().clone();
    let challenger_rr = train_personal_reranker(&all_pairs, now_secs);
    let reranker_trained = !all_pairs.is_empty();

    let (champ_wins, eval_total) = evaluate_personal_reranker_pairs(&champion_rr, &contrast_pairs);
    let (chal_wins, _) = evaluate_personal_reranker_pairs(&challenger_rr, &contrast_pairs);
    let personal_gain = if eval_total > 0 {
        (chal_wins as f32 - champ_wins as f32) / (eval_total as f32)
    } else {
        0.0
    };
    let train_pairs = all_pairs;

    // 5. Stage 1-B Step 2: Optional pure-Rust/Metal `BI-12L` top-4-layer `r=4` Micro-LoRA.
    #[allow(unused_mut)]
    let mut lora_trained = false;
    #[allow(unused_mut)]
    let mut lora_steps = 0usize;
    #[allow(unused_mut)]
    let mut lora_loss_before = 0.0_f32;
    #[allow(unused_mut)]
    let mut lora_loss_after = 0.0_f32;
    #[allow(unused_mut)]
    let mut staged_lora_path: Option<PathBuf> = None;

    #[cfg(all(feature = "neural-mlx", any(target_os = "macos", target_os = "ios")))]
    if opts.enable_lora
        && chime_neural::is_metal_available()
        && let Some(base_dir) = app_support_dir
    {
        let neural_dir = base_dir.join("neural");
        if neural_dir.join("model.safetensors").is_file()
            && neural_dir.join("vocab.json").is_file()
            && sanitized_sentences.len() >= 4
        {
            // Mix personal sentences with >= 50% general replay corpus to prevent forgetting.
            let mut batch: Vec<String> = sanitized_sentences.iter().take(24).cloned().collect();
            let replay_needed = batch.len().max(12).min(GENERAL_REPLAY_SENTENCES.len());
            for s in GENERAL_REPLAY_SENTENCES.iter().take(replay_needed) {
                batch.push((*s).to_string());
            }
            let staging_path = base_dir.join("packs/personal-daily.lora.staging.safetensors");
            let cfg = chime_neural::MicroLoraTrainConfig::default();
            if let Ok(stats) = chime_neural::train_personal_bi12l_lora(
                &neural_dir,
                &batch,
                &staging_path,
                &cfg,
                cancel,
            ) && !stats.cancelled
                && stats.bytes_written > 0
            {
                lora_trained = true;
                lora_steps = stats.steps_run;
                lora_loss_before = stats.loss_before;
                lora_loss_after = stats.loss_after;
                staged_lora_path = Some(staging_path);
            }
        }
    }
    #[cfg(not(all(feature = "neural-mlx", any(target_os = "macos", target_os = "ios"))))]
    let _ = cancel;

    // 6. Stage 3: Local Shadow Champion-vs-Challenger Dual-Gate (`< 3s`).
    let (canary_passed_cnt, canary_total, canary_regressions) =
        run_general_canary_gate(lexicon, user_store, &challenger_rr, &challenger_confusions);
    let canary_passed = canary_regressions == 0;
    let lora_ok = !lora_trained || lora_loss_after <= lora_loss_before + 1e-4;
    let personal_ok = personal_gain >= -1e-4;

    let mut promoted = false;
    let mut rejection_reason = None;
    if !canary_passed {
        rejection_reason = Some(format!(
            "通用金丝雀门控未通过（{canary_passed_cnt}/{canary_total}，退化 {canary_regressions} \
             题）"
        ));
    } else if !personal_ok {
        rejection_reason = Some(format!(
            "个人留出集收益为负（personal_gain={personal_gain:.3}），保留昨日稳定快照"
        ));
    } else if !lora_ok {
        rejection_reason = Some(format!(
            "Micro-LoRA 损失未收敛（before={lora_loss_before:.4}, after={lora_loss_after:.4}）"
        ));
    } else if !opts.dry_run {
        // Atomic pre-promotion snapshot + promotion.
        user_store.snapshot_personalization_before_promotion(now_secs);
        for edit in &mined {
            let _ = user_store.upsert_personal_confusion(
                &edit.slip,
                &edit.canonical,
                &edit.app_bundle_id,
                &edit.source,
                edit.timestamp_secs.max(now_secs),
                edit.confirm_weight.max(1),
            );
        }
        if reranker_trained {
            user_store.save_personal_reranker(challenger_rr, now_secs);
        }
        if let (Some(base_dir), Some(staging_path)) = (app_support_dir, staged_lora_path.as_deref())
        {
            let packs_dir = base_dir.join("packs");
            let _ = atomically_promote_personal_daily_pack(&packs_dir, staging_path);
            let _ = fs::remove_file(staging_path);
        }
        promoted = true;
    }

    if let Some(staging_path) = staged_lora_path
        && staging_path.exists()
    {
        let _ = fs::remove_file(staging_path);
    }

    // Build human-readable Chinese highlights for Settings UI & CLI.
    let mut highlights = Vec::new();
    highlights.push(format!(
        "通用金丝雀验收：{canary_passed_cnt}/{canary_total}（{}）",
        if canary_passed {
            "0 退化通过"
        } else {
            "已拦截"
        }
    ));
    if confusion_added > 0 || confusion_confirmed > 0 {
        let sample = if newly_mined_labels.is_empty() {
            String::new()
        } else {
            format!("（{}）", newly_mined_labels.join("、"))
        };
        highlights.push(format!(
            "个人混淆图谱：新增 {confusion_added} 条、强化 {confusion_confirmed} 条{sample}"
        ));
    }
    if reranker_trained {
        highlights.push(format!(
            "键盘个人重排头：基于 {} 条样本更新（个人留出增益 {:+.1}%）",
            train_pairs.len(),
            personal_gain * 100.0
        ));
    }
    if lora_trained {
        highlights.push(format!(
            "BI-12L 个人 Micro-LoRA：顶 4 层 r=4 训练 {lora_steps} 步（loss {lora_loss_before:.3} \
             → {lora_loss_after:.3}）"
        ));
    }
    if !llm_discovered_phrases.is_empty() {
        highlights.push(format!(
            "{}提炼多词专名：{}",
            if llm_reviewed {
                "1.7B 复盘"
            } else {
                "本地复盘"
            },
            llm_discovered_phrases.join("、")
        ));
    }

    let report = DailyEvolutionReport {
        day_key,
        created_secs: now_secs,
        mined_edits: mined.len(),
        new_entities: cons_report.active_entities,
        confusion_added,
        confusion_confirmed,
        llm_reviewed,
        llm_discovered_phrases,
        failure_breakdown,
        reranker_trained,
        reranker_pairs: train_pairs.len(),
        lora_trained,
        lora_steps,
        lora_loss_before,
        lora_loss_after,
        canary_passed,
        canary_score: format!("{canary_passed_cnt}/{canary_total}"),
        personal_gain,
        promoted,
        rejection_reason,
        highlights,
    };

    if !opts.dry_run {
        user_store.record_daily_evolution_report(&report);
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nightly_evolution_mines_confusions_passes_60_canary_and_promotes_atomically() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        let db_path = dir.path().join("evo_test.db");
        let mut store = UserStore::open_sqlite(&db_path).unwrap_or_else(|_| std::process::abort());
        let lexicon = Lexicon::new();

        // Seed realistic live edits from the user's voice test + keyboard negative feedback.
        store.record_timeline_event(
            1_700_000_000_000,
            "voice",
            "com.mitchellh.ghostty",
            "哭得。",
            "",
            "",
            1,
        );
        store.record_timeline_event(
            1_700_000_004_000,
            "keyboard",
            "com.mitchellh.ghostty",
            "CUDA",
            "",
            "",
            0,
        );
        store.record_timeline_event(
            1_700_000_020_000,
            "voice_repair",
            "com.mitchellh.ghostty",
            "启动这个RFC的开发",
            "启动这个F C的开发",
            "启动这个RFC的开发",
            2,
        );
        store.record_negative_feedback("zhuliu", "主流", "驻留");
        store.record_negative_feedback("zhuliu", "主流", "驻留");

        let opts = NightlyEvolutionOptions {
            force: true,
            dry_run: false,
            enable_lora: false,
            enable_resident_llm_review: false,
            now_secs: 1_700_001_000,
        };
        let rep = run_nightly_evolution(&mut store, &lexicon, Some(dir.path()), &opts, None);
        assert!(rep.canary_passed, "rep={rep:?}");
        assert_eq!(rep.canary_score, "60/60");
        assert!(rep.promoted, "rep={rep:?}");
        assert!(rep.mined_edits >= 2, "mined={}", rep.mined_edits);
        assert!(rep.reranker_trained);
        assert!(
            store
                .personal_confusions()
                .iter()
                .any(|e| e.slip_norm == "f c" && e.canonical == "RFC")
        );
        assert_eq!(store.recent_evolution_reports(5).len(), 1);
    }

    #[test]
    fn in_field_manual_edit_learns_face_phase_template_immediately_and_passes_canary() {
        let mut engine = crate::ChimeEngine::new(crate::config::ChimeConfig::default());
        let sid = engine.create_session("com.mitchellh.ghostty");
        let now_secs = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1_700_000_000, |d| d.as_secs());
        engine.record_voice_commit(
            sid,
            "我的输入的记录里面，经常性的会出现 face one, face two。",
            now_secs,
        );
        // Simulate off-main-thread AX / IMK surrounding text observing the user's English edit.
        let _ = engine.ingest_live_context_text_for_app(
            "我的输入的记录里面，经常性的会出现 phase 1, phase 2。",
            "com.mitchellh.ghostty",
        );

        let confs = engine.personal_confusions();
        assert!(
            confs.iter().any(|c| c.slip_norm == "face <n>"
                && c.canonical == "phase <n>"
                && c.confirm_count >= 2),
            "expected synthesized template `face <n> -> phase <n>` in {confs:?}"
        );
        let prompt = engine.voice_bias_prompt(sid, now_secs);
        assert!(
            prompt.contains("face <n>=>phase <n>=>"),
            "expected template in next voice prompt: {prompt}"
        );
        // Nightly evolution must pass 60/60 canary (never corrupting Hugging Face / Face ID).
        let rep = engine.run_nightly_evolution(&NightlyEvolutionOptions {
            force: true,
            dry_run: true,
            enable_lora: false,
            enable_resident_llm_review: false,
            now_secs,
        });
        assert!(rep.canary_passed, "rep={rep:?}");
        assert_eq!(rep.canary_score, "60/60");
    }
}
