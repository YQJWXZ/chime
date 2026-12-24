//! Portable CPU `Chime --voice-worker` subprocess loop.
//!
//! Speaks the exact same binary framed stdin/stdout protocol as the Apple Metal worker
//! ([`crate::protocol`]) but drives [`Qwen3AsrEngine`] on the portable CPU backend. Previews are
//! intentionally final-only: CPU greedy decoding cannot be pre-empted mid-frame by `Flush`, so
//! emitting synchronous `Partial` previews would delay key-up finalization instead of helping.
//! `HostMsg::Init.live_preview` is therefore accepted and ignored on this backend. Hotword trie
//! logit biasing and deterministic delivery polish are supported; neural Pass-2 and LM rescue are
//! not wired into the portable worker yet.

use std::{
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use crate::{
    SAMPLE_RATE, VoiceError, VoiceOutputStyle,
    hotword_trie::HotwordTrieConfig,
    mel::has_speech_energy,
    model::Qwen3AsrEngine,
    protocol::{
        HostMsg, InboundHostFrame, VoiceDebugTrace, WorkerMsg, read_host_frame, write_json_frame,
    },
};

/// Default idle residency timeout for the worker (`120` seconds, matching the Apple worker).
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 120;

const MAX_FINAL_TOKENS: usize = 384;
const FINAL_TAIL_PAD_SAMPLES: usize = SAMPLE_RATE / 5;
const ACTIVE_RECV_POLL: Duration = Duration::from_secs(30);

struct ActiveUtterance {
    session_id: u64,
    system_prompt: String,
    hotword_terms: Vec<String>,
    output_style: VoiceOutputStyle,
    max_samples: usize,
    pcm: Vec<f32>,
    total_samples: usize,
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
        output_style: VoiceOutputStyle,
        max_record_secs: u64,
    ) -> Self {
        let max_secs = usize::try_from(max_record_secs.clamp(1, 1800)).unwrap_or(1800);
        Self {
            session_id,
            system_prompt: system_prompt.to_owned(),
            hotword_terms: extract_hotword_terms(system_prompt),
            output_style,
            max_samples: max_secs.saturating_mul(SAMPLE_RATE),
            pcm: Vec::new(),
            total_samples: 0,
        }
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

    let mut loaded_dir: Option<PathBuf> = None;
    let mut engine: Option<Qwen3AsrEngine> = None;
    let mut active: Option<ActiveUtterance> = None;
    let mut current_idle_timeout = idle_timeout;

    loop {
        let frame_res = if active.is_some() {
            match rx.recv_timeout(ACTIVE_RECV_POLL) {
                Ok(frame) => frame,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else if let Some(timeout) = current_idle_timeout {
            match rx.recv_timeout(timeout) {
                Ok(frame) => frame,
                Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                    break;
                }
            }
        } else {
            match rx.recv() {
                Ok(frame) => frame,
                Err(mpsc::RecvError) => break,
            }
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
                live_preview: _,
                max_record_secs,
                output_style,
                prev_commit: _,
            }) => {
                let dir_path = PathBuf::from(&model_dir);
                let needs_load =
                    loaded_dir.as_deref() != Some(dir_path.as_path()) || engine.is_none();
                if needs_load {
                    write_json_frame(&mut writer, &WorkerMsg::Loading { session_id })?;
                    match Qwen3AsrEngine::load_from_dir(Path::new(&model_dir)) {
                        Ok(loaded) => {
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
                let native_written = engine
                    .as_ref()
                    .is_some_and(Qwen3AsrEngine::supports_written_style);
                active = Some(ActiveUtterance::new(
                    session_id,
                    &system_prompt,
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
            }
            InboundHostFrame::Control(HostMsg::Flush) => {
                finish_utterance(engine.as_ref(), active.take(), &mut writer)?;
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
