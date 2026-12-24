//! Portable CPU `Chime --voice-worker` subprocess loop.
//!
//! Speaks the exact same binary framed stdin/stdout protocol as the Apple Metal worker
//! ([`crate::protocol`]) but drives [`Qwen3AsrEngine`] on the portable CPU backend. Streaming
//! previews (`HostMsg::Init.live_preview`) run on a background thread so slow CPU greedy decoding
//! never blocks key-up `Flush` finalization: each preview is cooperatively cancelled through a
//! shared generation token (`PreviewCancel`), and only one preview is in flight at a time. Hotword
//! trie logit biasing and deterministic delivery polish are supported; neural Pass-2 and LM rescue
//! are not wired into the portable worker yet.

use std::{
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    SAMPLE_RATE, VoiceError, VoiceOutputStyle,
    hotword_trie::HotwordTrieConfig,
    mel::has_speech_energy,
    model::{PreviewCancel, Qwen3AsrEngine, StreamCache},
    protocol::{
        HostMsg, InboundHostFrame, VoiceDebugTrace, WorkerMsg, read_host_frame, write_json_frame,
    },
};

/// Default idle residency timeout for the worker (`120` seconds, matching the Apple worker).
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 120;

const MAX_FINAL_TOKENS: usize = 384;
const FINAL_TAIL_PAD_SAMPLES: usize = SAMPLE_RATE / 5;
const ACTIVE_RECV_POLL: Duration = Duration::from_millis(50);
/// Minimum captured audio before the first CPU live preview fires (CPU decode is slower than real
/// time, so tiny windows would only waste compute without producing a usable draft).
const PREVIEW_MIN_SAMPLES: usize = SAMPLE_RATE;
/// Minimum newly captured audio between consecutive CPU previews.
const PREVIEW_STEP_SAMPLES: usize = SAMPLE_RATE;
/// Minimum wall-clock spacing between preview dispatches (keeps CPU contention bounded while
/// preserving prompt cancellation when the user releases the hotkey).
const PREVIEW_MIN_INTERVAL: Duration = Duration::from_millis(500);

struct ActiveUtterance {
    session_id: u64,
    system_prompt: String,
    hotword_terms: Vec<String>,
    output_style: VoiceOutputStyle,
    live_preview: bool,
    max_samples: usize,
    pcm: Vec<f32>,
    total_samples: usize,
    last_preview_samples: usize,
    next_preview_not_before: Instant,
    last_emitted: String,
}

/// Background CPU preview job submitted to the preview thread.
struct PreviewJob {
    session_id: u64,
    generation: u64,
    pcm: Vec<f32>,
    system_prompt: String,
    hotword_terms: Vec<String>,
    max_tokens: usize,
}

struct PreviewOutcome {
    session_id: u64,
    generation: u64,
    result: Result<Option<String>, VoiceError>,
}

fn split_hotword_terms(text: &str, terms: &mut Vec<String>) {
    for part in text.split([',', '，', ';', '；']) {
        let clean = part.trim();
        if !clean.is_empty() && !terms.iter().any(|e| e.eq_ignore_ascii_case(clean)) {
            terms.push(clean.to_owned());
        }
    }
}

/// Mirrors the Apple worker's `parse_prompt_payload` term extraction: `memory:` entries plus the
/// first normal prompt line (the host's screen/context terms), skipping control metadata lines.
fn extract_hotword_terms(system_prompt: &str) -> Vec<String> {
    if !HotwordTrieConfig::default().enabled {
        return Vec::new();
    }
    let mut terms = Vec::new();
    let mut saw_primary_line = false;
    for line in system_prompt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("memory:") {
            split_hotword_terms(rest, &mut terms);
            continue;
        }
        if [
            "debug_dir:",
            "pack_dicts:",
            "en_dict:",
            "history:",
            "confusions:",
            "mode:",
            "prev:",
        ]
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
        {
            continue;
        }
        if !saw_primary_line {
            saw_primary_line = true;
            let body = trimmed
                .strip_prefix("terms:")
                .or_else(|| trimmed.strip_prefix("bias:"))
                .unwrap_or(trimmed);
            split_hotword_terms(body, &mut terms);
        }
    }
    terms
}

impl ActiveUtterance {
    fn new(
        session_id: u64,
        system_prompt: &str,
        live_preview: bool,
        output_style: VoiceOutputStyle,
        max_record_secs: u64,
    ) -> Self {
        let max_secs = usize::try_from(max_record_secs.clamp(1, 1800)).unwrap_or(1800);
        Self {
            session_id,
            system_prompt: system_prompt.to_owned(),
            hotword_terms: extract_hotword_terms(system_prompt),
            output_style,
            live_preview,
            max_samples: max_secs.saturating_mul(SAMPLE_RATE),
            pcm: Vec::new(),
            total_samples: 0,
            last_preview_samples: 0,
            next_preview_not_before: Instant::now(),
            last_emitted: String::new(),
        }
    }

    fn ready_for_preview(&self, now: Instant) -> bool {
        if !self.live_preview || now < self.next_preview_not_before {
            return false;
        }
        let min_samples = if self.last_preview_samples == 0 {
            PREVIEW_MIN_SAMPLES
        } else {
            self.last_preview_samples
                .saturating_add(PREVIEW_STEP_SAMPLES)
        };
        self.pcm.len() >= min_samples && has_speech_energy(&self.pcm)
    }

    fn push_pcm(&mut self, samples: &[f32]) {
        let room = self.max_samples.saturating_sub(self.pcm.len());
        let take = room.min(samples.len());
        if take > 0 {
            self.pcm.extend_from_slice(&samples[..take]);
            self.total_samples = self.total_samples.saturating_add(take);
        }
    }
}

/// Applies the shared deterministic polishing pipeline for a single CPU ASR draft.
#[must_use]
pub fn deliver_single_utterance(
    _eng: &Qwen3AsrEngine,
    raw_draft: &str,
    _system_prompt: &str,
    style: VoiceOutputStyle,
) -> String {
    crate::polish_voice_transcript(raw_draft.trim(), style, true)
}

fn spawn_preview_thread(
    engine: Arc<Qwen3AsrEngine>,
    control_gen: Arc<AtomicU64>,
) -> (mpsc::Sender<PreviewJob>, mpsc::Receiver<PreviewOutcome>) {
    let (job_tx, job_rx) = mpsc::channel::<PreviewJob>();
    let (out_tx, out_rx) = mpsc::channel::<PreviewOutcome>();
    let _ = thread::Builder::new()
        .name("chime-voice-cpu-preview".into())
        .spawn(move || {
            let mut cache = StreamCache::default();
            while let Ok(job) = job_rx.recv() {
                let cancel = PreviewCancel::new(&control_gen, job.generation);
                let result = engine.transcribe_streaming_with_hotwords(
                    &job.pcm,
                    &job.system_prompt,
                    &job.hotword_terms,
                    job.max_tokens,
                    &mut cache,
                    false,
                    Some(cancel),
                );
                if out_tx
                    .send(PreviewOutcome {
                        session_id: job.session_id,
                        generation: job.generation,
                        result,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
    (job_tx, out_rx)
}

fn maybe_dispatch_preview(
    active: &mut Option<ActiveUtterance>,
    preview_tx: Option<&mpsc::Sender<PreviewJob>>,
    preview_in_flight: &mut bool,
    control_gen: &AtomicU64,
) {
    if *preview_in_flight {
        return;
    }
    let Some(utt) = active.as_mut() else {
        return;
    };
    let now = Instant::now();
    if !utt.ready_for_preview(now) {
        return;
    }
    let Some(tx) = preview_tx else {
        return;
    };
    let generation = control_gen.load(Ordering::Acquire);
    let approx_secs = utt.pcm.len().div_ceil(SAMPLE_RATE);
    let max_tokens = (approx_secs * 10 + 12).clamp(24, 160);
    let job = PreviewJob {
        session_id: utt.session_id,
        generation,
        pcm: utt.pcm.clone(),
        system_prompt: utt.system_prompt.clone(),
        hotword_terms: utt.hotword_terms.clone(),
        max_tokens,
    };
    utt.last_preview_samples = utt.pcm.len();
    utt.next_preview_not_before = now + PREVIEW_MIN_INTERVAL;
    if tx.send(job).is_ok() {
        *preview_in_flight = true;
    }
}

/// Runs the portable CPU worker on process `stdin`/`stdout` until `Shutdown`, EOF, or idle expiry.
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal protocol or I/O errors.
pub fn run_stdio_worker(idle_timeout: Option<Duration>) -> Result<(), VoiceError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_worker_io(stdin, stdout.lock(), idle_timeout)
}

#[allow(clippy::too_many_lines)]
fn run_worker_io<R: Read + Send + 'static, W: Write>(
    mut reader: R,
    mut writer: W,
    idle_timeout: Option<Duration>,
) -> Result<(), VoiceError> {
    let (tx, rx) = mpsc::channel::<Result<InboundHostFrame, VoiceError>>();
    let _reader = thread::Builder::new()
        .name("chime-voice-cpu-stdin".into())
        .spawn(move || {
            loop {
                let frame = read_host_frame(&mut reader);
                let stop = matches!(&frame, Ok(InboundHostFrame::Eof) | Err(_));
                if tx.send(frame).is_err() || stop {
                    break;
                }
            }
        });

    let control_gen = Arc::new(AtomicU64::new(0));
    let mut loaded_dir: Option<PathBuf> = None;
    let mut engine: Option<Arc<Qwen3AsrEngine>> = None;
    let mut preview_tx: Option<mpsc::Sender<PreviewJob>> = None;
    let mut preview_rx: Option<mpsc::Receiver<PreviewOutcome>> = None;
    let mut preview_in_flight = false;
    let mut active: Option<ActiveUtterance> = None;
    let mut current_idle_timeout = idle_timeout;

    loop {
        let frame_res = if active.is_some() {
            match rx.recv_timeout(ACTIVE_RECV_POLL) {
                Ok(frame) => Some(frame),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else if let Some(timeout) = current_idle_timeout {
            match rx.recv_timeout(timeout) {
                Ok(frame) => Some(frame),
                Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                    break;
                }
            }
        } else {
            match rx.recv() {
                Ok(frame) => Some(frame),
                Err(mpsc::RecvError) => break,
            }
        };

        // Drain completed background previews promptly while recording.
        if let Some(prx) = preview_rx.as_ref() {
            while let Ok(outcome) = prx.try_recv() {
                preview_in_flight = false;
                let cur_gen = control_gen.load(Ordering::Acquire);
                let Some(utt) = active.as_ref() else {
                    continue;
                };
                let session_id = utt.session_id;
                let system_prompt = utt.system_prompt.clone();
                let output_style = utt.output_style;
                if outcome.session_id != session_id || outcome.generation != cur_gen {
                    continue;
                }
                match outcome.result {
                    Ok(Some(raw)) => {
                        let text = engine.as_deref().map_or_else(
                            || raw.clone(),
                            |eng| deliver_single_utterance(eng, &raw, &system_prompt, output_style),
                        );
                        if !text.is_empty()
                            && active.as_ref().is_some_and(|u| text != u.last_emitted)
                        {
                            if let Some(utt_mut) = active.as_mut() {
                                utt_mut.last_emitted.clone_from(&text);
                            }
                            write_json_frame(
                                &mut writer,
                                &WorkerMsg::Partial {
                                    session_id,
                                    text,
                                    replace_prev: false,
                                },
                            )?;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        write_json_frame(
                            &mut writer,
                            &WorkerMsg::Error {
                                session_id,
                                message: e.to_string(),
                            },
                        )?;
                    }
                }
            }
        }

        let Some(frame_res) = frame_res else {
            maybe_dispatch_preview(
                &mut active,
                preview_tx.as_ref(),
                &mut preview_in_flight,
                &control_gen,
            );
            continue;
        };

        let frame = match frame_res {
            Ok(frame) => frame,
            Err(e) => {
                let _ = write_json_frame(
                    &mut writer,
                    &WorkerMsg::Error {
                        session_id: active.as_ref().map_or(0, |u| u.session_id),
                        message: e.to_string(),
                    },
                );
                break;
            }
        };

        match frame {
            InboundHostFrame::Eof | InboundHostFrame::Control(HostMsg::Shutdown) => break,
            InboundHostFrame::Control(HostMsg::LmRescueResponse { .. }) => {}
            InboundHostFrame::Control(HostMsg::Cancel) => {
                control_gen.fetch_add(1, Ordering::Release);
                active = None;
            }
            InboundHostFrame::Control(HostMsg::SetIdleTimeout { idle_timeout_secs }) => {
                current_idle_timeout =
                    (idle_timeout_secs > 0).then(|| Duration::from_secs(idle_timeout_secs));
            }
            InboundHostFrame::Control(HostMsg::Init {
                session_id,
                model_dir,
                system_prompt,
                live_preview,
                max_record_secs,
                output_style,
                prev_commit: _,
            }) => {
                control_gen.fetch_add(1, Ordering::Release);
                let dir_path = PathBuf::from(&model_dir);
                let needs_load =
                    loaded_dir.as_deref() != Some(dir_path.as_path()) || engine.is_none();
                if needs_load {
                    write_json_frame(&mut writer, &WorkerMsg::Loading { session_id })?;
                    match Qwen3AsrEngine::load_from_dir(Path::new(&model_dir)) {
                        Ok(loaded) => {
                            let loaded = Arc::new(loaded);
                            let (ptx, prx) =
                                spawn_preview_thread(Arc::clone(&loaded), Arc::clone(&control_gen));
                            preview_tx = Some(ptx);
                            preview_rx = Some(prx);
                            preview_in_flight = false;
                            engine = Some(loaded);
                            loaded_dir = Some(dir_path);
                        }
                        Err(e) => {
                            write_json_frame(
                                &mut writer,
                                &WorkerMsg::Error {
                                    session_id,
                                    message: e.to_string(),
                                },
                            )?;
                            active = None;
                            continue;
                        }
                    }
                }
                let native_written = engine.as_ref().is_some_and(|e| e.supports_written_style());
                active = Some(ActiveUtterance::new(
                    session_id,
                    &system_prompt,
                    live_preview,
                    output_style,
                    max_record_secs,
                ));
                write_json_frame(
                    &mut writer,
                    &WorkerMsg::Ready {
                        session_id,
                        native_written,
                    },
                )?;
            }
            InboundHostFrame::Pcm(samples) => {
                if let Some(utt) = active.as_mut() {
                    utt.push_pcm(&samples);
                }
                maybe_dispatch_preview(
                    &mut active,
                    preview_tx.as_ref(),
                    &mut preview_in_flight,
                    &control_gen,
                );
            }
            InboundHostFrame::Control(HostMsg::Flush) => {
                control_gen.fetch_add(1, Ordering::Release);
                finish_utterance(engine.as_deref(), active.take(), &mut writer)?;
            }
        }
    }

    Ok(())
}

fn finish_utterance<W: Write>(
    engine: Option<&Qwen3AsrEngine>,
    utt: Option<ActiveUtterance>,
    writer: &mut W,
) -> Result<(), VoiceError> {
    let Some(mut utt) = utt else {
        write_json_frame(
            writer,
            &WorkerMsg::Final {
                session_id: 0,
                text: String::new(),
                replace_prev: false,
                noop: false,
                debug: None,
            },
        )?;
        return Ok(());
    };
    let Some(eng) = engine else {
        write_json_frame(
            writer,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: "voice model is not loaded".into(),
            },
        )?;
        return Ok(());
    };

    let audio_ms = (utt.total_samples as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
    if utt.pcm.is_empty() || !has_speech_energy(&utt.pcm) {
        write_json_frame(
            writer,
            &WorkerMsg::Final {
                session_id: utt.session_id,
                text: String::new(),
                replace_prev: false,
                noop: false,
                debug: Some(VoiceDebugTrace {
                    audio_ms,
                    model_version: eng.model_version().to_owned(),
                    ..VoiceDebugTrace::default()
                }),
            },
        )?;
        return Ok(());
    }

    let mut pcm = std::mem::take(&mut utt.pcm);
    pcm.resize(pcm.len() + FINAL_TAIL_PAD_SAMPLES, 0.0);
    let started = Instant::now();
    match eng.transcribe_with_hotwords(
        &pcm,
        &utt.system_prompt,
        &utt.hotword_terms,
        MAX_FINAL_TOKENS,
    ) {
        Ok(raw) => {
            let pass1_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let text = deliver_single_utterance(eng, &raw, &utt.system_prompt, utt.output_style);
            let stage_trace = serde_json::json!({
                "backend": "cpu",
                "pass2": "deterministic",
                "output_style": utt.output_style,
            })
            .to_string();
            write_json_frame(
                writer,
                &WorkerMsg::Final {
                    session_id: utt.session_id,
                    text,
                    replace_prev: false,
                    noop: false,
                    debug: Some(VoiceDebugTrace {
                        pass1_draft: raw,
                        pass1_ms,
                        pass2_ms: 0,
                        audio_ms,
                        model_version: eng.model_version().to_owned(),
                        stage_trace,
                        ..VoiceDebugTrace::default()
                    }),
                },
            )?;
        }
        Err(e) => {
            write_json_frame(
                writer,
                &WorkerMsg::Error {
                    session_id: utt.session_id,
                    message: e.to_string(),
                },
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::assert_is_empty,
        clippy::expect_used,
        clippy::panic,
        clippy::unwrap_used
    )]

    use std::io::Cursor;

    use tempfile::tempdir;

    use super::*;
    use crate::{
        model::tests::{speech_like_pcm, write_tiny_pack},
        protocol::{read_worker_msg, write_pcm_frame},
    };

    fn init_frame(session_id: u64, model_dir: &Path) -> HostMsg {
        HostMsg::Init {
            session_id,
            model_dir: model_dir.to_string_lossy().into_owned(),
            system_prompt: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
            prev_commit: String::new(),
        }
    }

    fn decode_all(mut bytes: &[u8]) -> Vec<WorkerMsg> {
        let mut msgs = Vec::new();
        while let Some(msg) = read_worker_msg(&mut bytes).expect("decode worker output") {
            msgs.push(msg);
        }
        msgs
    }

    #[test]
    fn extracts_hotword_terms_from_prompt_payload() {
        let prompt = "Qwen3-ASR, 小明, Qwen3-ASR\nmode: deliver\nmemory: 瘦金体, \
                      Chime\ndebug_dir: /tmp/chime\nhistory: ignored, terms\nconfusions: 甲->乙";
        assert_eq!(
            extract_hotword_terms(prompt),
            vec!["Qwen3-ASR", "小明", "瘦金体", "Chime"]
        );
        assert!(extract_hotword_terms("").is_empty());
        assert_eq!(
            extract_hotword_terms("terms: Rust；Clippy"),
            vec!["Rust", "Clippy"]
        );
    }

    #[test]
    fn protocol_worker_loads_ready_transcribes_and_finishes() {
        let dir = tempdir().unwrap();
        write_tiny_pack(dir.path());

        let mut input = Vec::new();
        write_json_frame(&mut input, &init_frame(7, dir.path())).unwrap();
        write_pcm_frame(&mut input, &speech_like_pcm()).unwrap();
        write_json_frame(&mut input, &HostMsg::Flush).unwrap();
        write_json_frame(
            &mut input,
            &HostMsg::SetIdleTimeout {
                idle_timeout_secs: 5,
            },
        )
        .unwrap();
        write_json_frame(&mut input, &HostMsg::Shutdown).unwrap();

        let mut output = Vec::new();
        run_worker_io(
            Cursor::new(input),
            &mut output,
            Some(Duration::from_secs(5)),
        )
        .expect("worker exits cleanly");
        let msgs = decode_all(&output);

        assert!(matches!(msgs[0], WorkerMsg::Loading { session_id: 7 }));
        assert!(matches!(
            msgs[1],
            WorkerMsg::Ready {
                session_id: 7,
                native_written: false
            }
        ));
        match &msgs[2] {
            WorkerMsg::Final {
                session_id,
                debug: Some(debug),
                ..
            } => {
                assert_eq!(*session_id, 7);
                assert_eq!(
                    debug.model_version,
                    dir.path().file_name().unwrap().to_str().unwrap()
                );
                assert!(debug.audio_ms > 0);
                assert!(debug.stage_trace.contains("\"backend\":\"cpu\""));
            }
            other => panic!("expected Final, got {other:?}"),
        }
    }

    #[test]
    fn protocol_worker_reports_load_error_and_cancel_discards_session() {
        let dir = tempdir().unwrap();
        let missing = dir.path().join("missing-model");
        let mut input = Vec::new();
        write_json_frame(&mut input, &init_frame(1, &missing)).unwrap();
        write_json_frame(&mut input, &HostMsg::Shutdown).unwrap();

        let mut output = Vec::new();
        run_worker_io(
            Cursor::new(input),
            &mut output,
            Some(Duration::from_secs(5)),
        )
        .expect("worker exits cleanly");
        let msgs = decode_all(&output);
        assert!(matches!(msgs[0], WorkerMsg::Loading { session_id: 1 }));
        assert!(matches!(msgs[1], WorkerMsg::Error { session_id: 1, .. }));

        let mut input = Vec::new();
        write_json_frame(&mut input, &init_frame(2, missing.parent().unwrap())).unwrap();
        write_json_frame(&mut input, &HostMsg::Cancel).unwrap();
        write_json_frame(&mut input, &HostMsg::Flush).unwrap();
        write_json_frame(&mut input, &HostMsg::Shutdown).unwrap();

        let mut output = Vec::new();
        run_worker_io(
            Cursor::new(input),
            &mut output,
            Some(Duration::from_secs(5)),
        )
        .expect("worker exits cleanly");
        let msgs = decode_all(&output);
        assert!(matches!(
            msgs[msgs.len() - 1],
            WorkerMsg::Final { session_id: 0, .. }
        ));
    }

    #[test]
    fn silence_flush_returns_empty_final_without_decoding() {
        let dir = tempdir().unwrap();
        write_tiny_pack(dir.path());
        let mut input = Vec::new();
        write_json_frame(&mut input, &init_frame(3, dir.path())).unwrap();
        write_pcm_frame(&mut input, &vec![0.0_f32; 1_600]).unwrap();
        write_json_frame(&mut input, &HostMsg::Flush).unwrap();

        let mut output = Vec::new();
        run_worker_io(
            Cursor::new(input),
            &mut output,
            Some(Duration::from_secs(5)),
        )
        .expect("worker exits cleanly");
        let msgs = decode_all(&output);
        match msgs.last().unwrap() {
            WorkerMsg::Final {
                session_id: 3,
                text,
                debug: Some(debug),
                ..
            } => {
                assert!(text.is_empty());
                assert_eq!(debug.audio_ms, 100);
                assert!(debug.pass1_draft.is_empty());
            }
            other => panic!("expected Final, got {other:?}"),
        }
    }
}
