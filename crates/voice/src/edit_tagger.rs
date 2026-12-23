//! Non-autoregressive Bidirectional Edit-Tagging Pass 2 (`BidirEditTagger`, 6-layer Qwen3-0.6B
//! Full-BPE, 4-bit Native Metal 3.1, `< 10 ms`).
//!
//! Replaces unconstrained free-form autoregressive Pass 2 rewriting for all `[APPEND]` utterances:
//! every draft atom is tagged in ONE unmasked bidirectional Metal forward pass with bounded
//! operations (`KEEP`, `DEL`, `SUB_B`, `SUB_I`), a 7-class trailing-punctuation head, and an
//! open-vocabulary bilinear entity pointer over retrieved `rag_terms`.
//!
//! Because reconstruction can ONLY copy or delete original draft atoms, insert from 6 fixed
//! punctuation marks, or substitute an exact string from `rag_terms`, LLM question-answering
//! fabrication (`#445`), English script wipeout (`#424`), and premature EOS truncation (`#446`,
//! `#411`, `#52`) are structurally impossible.

use std::{collections::HashMap, fs, path::Path, sync::Mutex};

use chime_metal::MetalBidirQwen3;
use chime_tensor::{ByteLevelBpe, load_optional_tensors_f32};
use serde::Deserialize;

use crate::{VoiceError, phonetic_rag::PhoneticMemoryIndex};

const PUNCT_CHARS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];
/// Default `train_v29_bidir_edit_tagger.py` `punct_head` training class weights that were NOT
/// baked into the `v0.25.0` safetensors bias (`bayes_action_prior_weights` was baked, while
/// `punct_head` kept its `5.14x` comma-over-NONE odds skew). Subtracting `ln(w)` restores exact
/// Bayes posteriors at zero extra download cost.
const LEGACY_V25_PUNCT_PRIOR_WEIGHTS: [f32; 7] = [0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2];
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required to delete a known spoken hesitation
/// filler (`呃`/`嗯`/`啊`/`额`/`um`/`uh`).
const FILLER_DEL_MIN_MARGIN: f32 = 0.60;
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required to delete an ordinary non-filler
/// content atom (`P(DEL) >= 90%`). Because non-autoregressive tagging scores each character
/// independently, moderate-confidence `DEL` near a filler (`"希望呃，就是"` -> `"希"`, `"看一下呃"`
/// -> `"看一"`) rips two-character words in half unless content deletions require high confidence.
const CONTENT_DEL_MIN_MARGIN: f32 = 2.20;
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required for the weaker character of an
/// adjacent 2-character spoken discourse filler (`就是`/`然后`/`那个`/`这个`) when the stronger
/// character already clears [`CONTENT_DEL_MIN_MARGIN`], preventing non-autoregressive margin
/// cliffs from tearing `"就是"` into `"" + "是"`.
const DISCOURSE_PAIR_MIN_MARGIN: f32 = 1.20;
const ACT_KEEP: i32 = 0;

fn is_two_char_discourse_filler(a: &str, b: &str) -> bool {
    matches!((a, b), ("就", "是") | ("然", "后") | ("那" | "这", "个"))
}

/// Converts raw per-atom `KEEP`/`DEL` logits into span-coherent deletion decisions:
/// 1. Requires `FILLER_DEL_MIN_MARGIN` for single hesitation fillers (`呃`/`嗯`/…) and
///    `CONTENT_DEL_MIN_MARGIN` for general content atoms.
/// 2. Keeps 2-character spoken discourse fillers (`就是`/`然后`/`那个`/`这个`) atomic when both
///    characters predict `DEL`, one clears `CONTENT_DEL_MIN_MARGIN`, and the other clears
///    `DISCOURSE_PAIR_MIN_MARGIN` — preventing `"同时又不是，呃，就是很多"` ->
///    `"同时又不是是很多"`.
/// 3. Never rips a repeated 2-character unit `AB AB` (`一个一个`) into an orphaned `B` (`个长文`):
///    if the first `AB` is deleted and the second `AB` has `[DEL, KEEP]`, restores the second `A`
///    so the surviving unit stays intact (`一个长文`).
fn apply_coherent_del_margins(atoms: &[String], raw_acts: &[i32], act_logits: &[f32]) -> Vec<i32> {
    let n = atoms.len().min(raw_acts.len());
    let mut acts: Vec<i32> = (0..n)
        .map(|i| {
            let act = raw_acts[i];
            if act == ACT_DEL {
                let atom_str = atoms[i].as_str();
                let is_punct = atom_str.chars().count() == 1
                    && atom_str.chars().next().is_some_and(is_punct_char);
                if !is_punct
                    && let (Some(&k_lg), Some(&d_lg)) =
                        (act_logits.get(i * 4), act_logits.get(i * 4 + 1))
                {
                    let min_margin = if is_spoken_hesitation_atom(atom_str) {
                        FILLER_DEL_MIN_MARGIN
                    } else {
                        CONTENT_DEL_MIN_MARGIN
                    };
                    if d_lg - k_lg < min_margin {
                        return ACT_KEEP;
                    }
                }
            }
            act
        })
        .collect();

    // Atomic 2-character discourse filler hysteresis (`就是` / `然后` / `那个` / `这个`).
    for i in 0..n.saturating_sub(1) {
        if raw_acts[i] == ACT_DEL
            && raw_acts[i + 1] == ACT_DEL
            && (acts[i] == ACT_DEL) != (acts[i + 1] == ACT_DEL)
            && is_two_char_discourse_filler(&atoms[i], &atoms[i + 1])
            && let (Some(&k0), Some(&d0), Some(&k1), Some(&d1)) = (
                act_logits.get(i * 4),
                act_logits.get(i * 4 + 1),
                act_logits.get((i + 1) * 4),
                act_logits.get((i + 1) * 4 + 1),
            )
        {
            let m0 = d0 - k0;
            let m1 = d1 - k1;
            if m0.max(m1) >= CONTENT_DEL_MIN_MARGIN && m0.min(m1) >= DISCOURSE_PAIR_MIN_MARGIN {
                acts[i] = ACT_DEL;
                acts[i + 1] = ACT_DEL;
            }
        }
    }

    // Repeated 2-character unit integrity (`一个一个长文` -> `一个长文`, never `个长文`).
    for i in 0..n.saturating_sub(3) {
        if atoms[i] == atoms[i + 2]
            && atoms[i + 1] == atoms[i + 3]
            && atoms[i].chars().all(is_cjk)
            && atoms[i + 1].chars().all(is_cjk)
            && acts[i] == ACT_DEL
            && acts[i + 1] == ACT_DEL
            && acts[i + 2] == ACT_DEL
            && acts[i + 3] == ACT_KEEP
        {
            acts[i + 2] = ACT_KEEP;
        }
    }

    acts
}

fn is_spoken_hesitation_atom(atom: &str) -> bool {
    matches!(
        atom.to_ascii_lowercase().as_str(),
        "呃" | "嗯" | "啊" | "额" | "唉" | "唔" | "哦" | "um" | "uh" | "er" | "erm"
    )
}

fn has_explicit_self_correction_cue(draft: &str) -> bool {
    const CUES: [&str; 10] = [
        "不对",
        "说错",
        "重说",
        "不是",
        "等等",
        "改成",
        "换成",
        "算了",
        "scratch that",
        "actually no",
    ];
    let low = draft.to_ascii_lowercase();
    CUES.iter().any(|cue| low.contains(cue))
}

/// Prevents non-autoregressive `DEL` runs from silently wiping multi-atom non-filler content spans
/// (e.g. `"UI的话，我"` before `"呃，就是"`) when the utterance contains neither an explicit
/// self-correction cue (`不对`/`说错`/`重说`) nor an immediate stutter repetition of the next span.
fn guard_non_filler_content_deletions(draft: &str, atoms: &[String], acts: &mut [i32]) {
    if has_explicit_self_correction_cue(draft) {
        return;
    }
    let n = atoms.len().min(acts.len());
    let mut i = 0;
    while i < n {
        if acts[i] != ACT_DEL {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && acts[i] == ACT_DEL {
            i += 1;
        }
        let end = i;
        let non_filler_indices: Vec<usize> = (start..end)
            .filter(|&k| {
                let a = atoms[k].as_str();
                let is_p = a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char);
                !is_p && !is_spoken_hesitation_atom(a)
            })
            .collect();
        if non_filler_indices.len() < 2 {
            continue;
        }
        // Allow genuine stutter deletions where the deleted non-filler span repeats immediately
        // after `end` (e.g. `这个 这个` or `然后 然后`).
        let del_seq: Vec<&str> = non_filler_indices
            .iter()
            .map(|&k| atoms[k].as_str())
            .collect();
        let next_seq: Vec<&str> = (end..n)
            .filter(|&k| acts[k] != ACT_DEL)
            .map(|k| atoms[k].as_str())
            .filter(|a| {
                let is_p = a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char);
                !is_p && !is_spoken_hesitation_atom(a)
            })
            .take(del_seq.len())
            .collect();
        if del_seq == next_seq {
            continue;
        }
        // Restore every non-filler content atom (and any internal punctuation inside the span),
        // while still keeping hesitation fillers inside the run deleted.
        for k in start..end {
            if !is_spoken_hesitation_atom(&atoms[k]) {
                acts[k] = ACT_KEEP;
            }
        }
    }
}
const ACT_DEL: i32 = 1;
const ACT_SUB_B: i32 = 2;
const ACT_SUB_I: i32 = 3;

const UTT_ABORT: i32 = 1;
const UTT_REWRITE: i32 = 2;

const MAX_SEQ_LEN: usize = 384;
const MAX_ENTITIES: usize = 16;
const MAX_PREV_CHARS: usize = 96;

/// Decision produced by [`BidirEditTagger::edit_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditTagDecision {
    /// Cleaned text produced exclusively via bounded copy/delete/punct/entity-sub edits.
    Append(String),
    /// Utterance-level abort/cancel (`"算了"` / pure hesitation fillers).
    AbortNoop,
    /// Explicit cross-sentence rewrite intent (only emitted when `has_prev == true`).
    RewritePrev,
    /// Intra-utterance spoken self-repair / slot replacement detected by the frozen-backbone
    /// `SemanticRepairRouter` (`DES-372`). Carries the bounded `v3` fast-path reconstruction as an
    /// immediate zero-degradation fallback when the slow-channel 1.7B model is unavailable.
    SemanticRepair {
        /// Exact `v3` fast-path output to use if the slow channel is unavailable or guarded out.
        fast_fallback: String,
        /// Router confidence probability scaled to `[0..=1000]`.
        score_milli: u16,
    },
}

#[derive(Debug, Deserialize)]
struct EditTaggerConfig {
    hidden_size: usize,
    /// Present when `action_head.2.bias` already had `-ln(w)` baked during export (`v0.25.0+`).
    #[serde(default)]
    bayes_action_prior_weights: Option<Vec<f32>>,
    /// Present when `punct_head.2.bias` already had `-ln(w)` baked during export (`v2+`).
    #[serde(default)]
    bayes_punct_prior_weights: Option<Vec<f32>>,
    /// Present when entity pointer includes a learnable `NULL` slot 0 (`v6+`).
    #[serde(default)]
    has_null_ent_slot: bool,
    /// Present when the model was trained with `|P:<prev_tail>` cross-sentence context (`v6+`).
    #[serde(default)]
    supports_prev_context: bool,
    /// Calibrated probability threshold for escalating to the `Qwen3-1.7B` slow channel.
    #[serde(default = "default_repair_router_threshold")]
    repair_router_threshold: f32,
    /// Attention heads in the optional 1-layer Transformer `SemanticRepairRouter` (`v8b+`).
    #[serde(default = "default_repair_router_num_heads")]
    repair_router_num_heads: usize,
}

const fn default_repair_router_threshold() -> f32 {
    0.70
}

const fn default_repair_router_num_heads() -> usize {
    4
}

/// Pure-Rust FP32 dense linear projection (`weight [out_dim, in_dim]`, `bias [out_dim]`) for
/// zero-MLX `BidirEditTagger` classification, pointer, and router heads.
#[derive(Debug)]
struct CpuDenseLinear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl CpuDenseLinear {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let (w_shape, weight) = map
            .remove(&w_key)
            .ok_or_else(|| VoiceError::Mlx(format!("missing tensor `{w_key}`")))?;
        let (_b_shape, bias) = map
            .remove(&b_key)
            .ok_or_else(|| VoiceError::Mlx(format!("missing tensor `{b_key}`")))?;
        if w_shape.len() != 2 || bias.len() != w_shape[0] {
            return Err(VoiceError::Mlx(format!(
                "invalid linear head shape for `{prefix}`: w={w_shape:?}, b={}",
                bias.len()
            )));
        }
        Ok(Self {
            weight,
            bias,
            out_dim: w_shape[0],
            in_dim: w_shape[1],
        })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * self.out_dim];
        let k_chunks = self.in_dim / 8;
        let k_rem_start = k_chunks * 8;
        for r in 0..rows {
            let x_row = &x[r * self.in_dim..(r + 1) * self.in_dim];
            let y_row = &mut out[r * self.out_dim..(r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w_row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = [0.0_f32; 8];
                let x_c = x_row[..k_rem_start].as_chunks::<8>().0;
                let w_c = w_row[..k_rem_start].as_chunks::<8>().0;
                for (xv, wv) in x_c.iter().zip(w_c.iter()) {
                    for i in 0..8 {
                        acc[i] = xv[i].mul_add(wv[i], acc[i]);
                    }
                }
                let mut sum = self.bias[o]
                    + ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                    + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                for k in k_rem_start..self.in_dim {
                    sum = x_row[k].mul_add(w_row[k], sum);
                }
                y_row[o] = sum;
            }
        }
        out
    }
}

#[derive(Debug)]
struct CpuMlpHead {
    l0: CpuDenseLinear,
    l2: CpuDenseLinear,
}

impl CpuMlpHead {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let l0 = CpuDenseLinear::from_map(map, &format!("{prefix}.0"))?;
        let l2 = CpuDenseLinear::from_map(map, &format!("{prefix}.2"))?;
        Ok(Self { l0, l2 })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.l0.forward(x, rows);
        for v in &mut h {
            *v = *v / (1.0_f32 + (-*v).exp());
        }
        self.l2.forward(&h, rows)
    }
}

fn cpu_rms_norm(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    #[allow(clippy::cast_precision_loss)]
    let inv_d = 1.0_f32 / (dim as f32);
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let sq_sum: f32 = src.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0_f32 / (sq_sum * inv_d + eps).sqrt();
        for i in 0..dim {
            dst[i] = src[i] * inv_rms * weight[i];
        }
    }
    out
}

#[derive(Debug)]
struct CpuRepairRouterTransformer {
    in_proj: CpuDenseLinear,
    pos_emb: Vec<f32>,
    norm1: Vec<f32>,
    qkv: CpuDenseLinear,
    o_proj: CpuDenseLinear,
    norm2: Vec<f32>,
    ff1: CpuDenseLinear,
    ff2: CpuDenseLinear,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    max_pos: usize,
}

impl CpuRepairRouterTransformer {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        num_heads: usize,
    ) -> Result<Self, VoiceError> {
        let in_proj = CpuDenseLinear::from_map(map, "repair_router.in_proj")?;
        let (pos_shape, pos_emb) = map
            .remove("repair_router.pos_emb")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.pos_emb".into()))?;
        let (_, norm1) = map
            .remove("repair_router.norm1")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.norm1".into()))?;
        let qkv = CpuDenseLinear::from_map(map, "repair_router.qkv")?;
        let o_proj = CpuDenseLinear::from_map(map, "repair_router.o_proj")?;
        let (_, norm2) = map
            .remove("repair_router.norm2")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.norm2".into()))?;
        let ff1 = CpuDenseLinear::from_map(map, "repair_router.ff1")?;
        let ff2 = CpuDenseLinear::from_map(map, "repair_router.ff2")?;
        if pos_shape.len() != 2 || pos_shape[1] == 0 || !pos_shape[1].is_multiple_of(num_heads) {
            return Err(VoiceError::Mlx(format!(
                "invalid repair_router.pos_emb shape {pos_shape:?} for num_heads={num_heads}"
            )));
        }
        let max_pos = pos_shape[0];
        let d_model = pos_shape[1];
        Ok(Self {
            in_proj,
            pos_emb,
            norm1,
            qkv,
            o_proj,
            norm2,
            ff1,
            ff2,
            d_model,
            num_heads,
            head_dim: d_model / num_heads,
            max_pos,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, h_draft: &[f32], seq: usize) -> Vec<f32> {
        let d = self.d_model;
        let mut x = self.in_proj.forward(h_draft, seq);
        for s in 0..seq {
            let p_idx = s.min(self.max_pos.saturating_sub(1));
            let pos_row = &self.pos_emb[p_idx * d..(p_idx + 1) * d];
            let x_row = &mut x[s * d..(s + 1) * d];
            for i in 0..d {
                x_row[i] += pos_row[i];
            }
        }

        let xn = cpu_rms_norm(&x, &self.norm1, seq, d, 1e-6);
        let qkv = self.qkv.forward(&xn, seq); // [S, 3*d]
        let mut attn_out = vec![0.0_f32; seq * d];
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut scores = vec![0.0_f32; seq];

        for h in 0..self.num_heads {
            let h_off = h * self.head_dim;
            for i in 0..seq {
                let q_row = &qkv[i * 3 * d + h_off..i * 3 * d + h_off + self.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..seq {
                    let k_row = &qkv[j * 3 * d + d + h_off..j * 3 * d + d + h_off + self.head_dim];
                    let mut dot = 0.0_f32;
                    for t in 0..self.head_dim {
                        dot = q_row[t].mul_add(k_row[t], dot);
                    }
                    let sc = dot * scale;
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let inv_sum = if sum_e > 0.0 { 1.0_f32 / sum_e } else { 0.0 };
                let out_slice = &mut attn_out[i * d + h_off..i * d + h_off + self.head_dim];
                for (j, &w_raw) in scores.iter().enumerate() {
                    let w = w_raw * inv_sum;
                    let v_row =
                        &qkv[j * 3 * d + 2 * d + h_off..j * 3 * d + 2 * d + h_off + self.head_dim];
                    for t in 0..self.head_dim {
                        out_slice[t] = w.mul_add(v_row[t], out_slice[t]);
                    }
                }
            }
        }
        let o_out = self.o_proj.forward(&attn_out, seq);
        for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
            *xv += *ov;
        }

        let xn2 = cpu_rms_norm(&x, &self.norm2, seq, d, 1e-6);
        let mut f1 = self.ff1.forward(&xn2, seq);
        for v in &mut f1 {
            *v = *v / (1.0_f32 + (-*v).exp());
        }
        let f2 = self.ff2.forward(&f1, seq);
        for (xv, fv) in x.iter_mut().zip(f2.iter()) {
            *xv += *fv;
        }
        x
    }
}

#[derive(Debug)]
struct CpuRepairRouterHead {
    transformer: Option<CpuRepairRouterTransformer>,
    probes: Vec<f32>,
    num_probes: usize,
    pool_dim: usize,
    fc1: CpuDenseLinear,
    fc2: CpuDenseLinear,
    inv_sqrt_d: f32,
    threshold: f32,
}

impl CpuRepairRouterHead {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        hidden_size: usize,
        num_heads: usize,
        threshold: f32,
    ) -> Result<Self, VoiceError> {
        let transformer = if map.contains_key("repair_router.in_proj.weight") {
            Some(CpuRepairRouterTransformer::from_map(map, num_heads.max(1))?)
        } else {
            None
        };
        let (p_shape, probes) = map
            .remove("repair_router.probes")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.probes".into()))?;
        if p_shape.len() != 2 {
            return Err(VoiceError::Mlx(format!(
                "invalid repair_router.probes shape {p_shape:?}"
            )));
        }
        let num_probes = p_shape[0];
        let pool_dim = transformer.as_ref().map_or(hidden_size, |t| t.d_model);
        let fc1 = CpuDenseLinear::from_map(map, "repair_router.fc1")?;
        let fc2 = CpuDenseLinear::from_map(map, "repair_router.fc2")?;
        #[allow(clippy::cast_precision_loss)]
        let inv_sqrt_d = 1.0_f32 / (pool_dim as f32).sqrt();
        Ok(Self {
            transformer,
            probes,
            num_probes,
            pool_dim,
            fc1,
            fc2,
            inv_sqrt_d,
            threshold,
        })
    }

    fn forward_logit(&self, h_draft: &[f32], seq: usize) -> f32 {
        let owned;
        let h_in: &[f32] = if let Some(ref tr) = self.transformer {
            owned = tr.forward(h_draft, seq);
            &owned
        } else {
            h_draft
        };
        let d = self.pool_dim;
        let mut flat = vec![0.0_f32; self.num_probes * d];
        let mut weights = vec![0.0_f32; seq];
        for p in 0..self.num_probes {
            let probe = &self.probes[p * d..(p + 1) * d];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..seq {
                let row = &h_in[s * d..(s + 1) * d];
                let mut dot = 0.0_f32;
                for i in 0..d {
                    dot = row[i].mul_add(probe[i], dot);
                }
                let sc = dot * self.inv_sqrt_d;
                weights[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0_f32;
            for w in &mut weights {
                *w = (*w - max_s).exp();
                sum_e += *w;
            }
            let inv_sum = if sum_e > 0.0 { 1.0_f32 / sum_e } else { 0.0 };
            let dst = &mut flat[p * d..(p + 1) * d];
            for (s, &w_raw) in weights.iter().enumerate() {
                let w = w_raw * inv_sum;
                let row = &h_in[s * d..(s + 1) * d];
                for i in 0..d {
                    dst[i] = w.mul_add(row[i], dst[i]);
                }
            }
        }
        let mut h1 = self.fc1.forward(&flat, 1);
        for v in &mut h1 {
            *v = *v / (1.0_f32 + (-*v).exp());
        }
        let out = self.fc2.forward(&h1, 1);
        out.first().copied().unwrap_or(0.0)
    }
}

fn argmax_row_f32(row: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    i32::try_from(best_i).unwrap_or(0)
}

#[derive(Debug)]
struct MetalEditTaggerInner {
    backbone: MetalBidirQwen3,
    action_head: CpuMlpHead,
    punct_head: CpuMlpHead,
    ent_q: CpuDenseLinear,
    ent_k: CpuDenseLinear,
    null_ent_key: Option<Vec<f32>>,
    utt_head: CpuMlpHead,
    repair_router: Option<CpuRepairRouterHead>,
}

/// Raw head predictions returned by the native Metal 3.1 backend.
struct EditTaggerRawOutput {
    utt_cls: i32,
    act_logits: Vec<f32>,
    raw_acts: Vec<i32>,
    pncs: Vec<i32>,
    ptrs: Vec<i32>,
    repair_prob_opt: Option<f32>,
}

const EDIT_TAGGER_HEAD_TENSORS: &[&str] = &[
    "action_head.0.weight",
    "action_head.0.bias",
    "action_head.2.weight",
    "action_head.2.bias",
    "punct_head.0.weight",
    "punct_head.0.bias",
    "punct_head.2.weight",
    "punct_head.2.bias",
    "utt_head.0.weight",
    "utt_head.0.bias",
    "utt_head.2.weight",
    "utt_head.2.bias",
    "ent_q.weight",
    "ent_q.bias",
    "ent_k.weight",
    "ent_k.bias",
    "null_ent_key",
    "repair_router.probes",
    "repair_router.fc1.weight",
    "repair_router.fc1.bias",
    "repair_router.fc2.weight",
    "repair_router.fc2.bias",
    "repair_router.in_proj.weight",
    "repair_router.in_proj.bias",
    "repair_router.pos_emb",
    "repair_router.norm1",
    "repair_router.qkv.weight",
    "repair_router.qkv.bias",
    "repair_router.o_proj.weight",
    "repair_router.o_proj.bias",
    "repair_router.norm2",
    "repair_router.ff1.weight",
    "repair_router.ff1.bias",
    "repair_router.ff2.weight",
    "repair_router.ff2.bias",
];

/// 6-layer Bidirectional Qwen3-0.6B Edit-Tagging Pass 2 engine (`< 10 ms` on Apple Silicon Metal).
#[derive(Debug)]
pub struct BidirEditTagger {
    cfg: EditTaggerConfig,
    bpe: ByteLevelBpe,
    bos_id: u32,
    inner: Box<Mutex<MetalEditTaggerInner>>,
}

impl BidirEditTagger {
    /// Loads a `BidirEditTagger` directory containing `config.json`, `vocab.json`, `merges.txt`,
    /// and `model.safetensors` (4-bit) or `edit_tagger_fp16.safetensors` on native Metal 3.1.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if any weight, config, or tokenizer file is missing or malformed.
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        let cfg_bytes = fs::read(dir.join("config.json"))?;
        let cfg: EditTaggerConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger config.json parse failed: {e}")))?;
        let bpe = ByteLevelBpe::from_dir(dir)?;
        let bos_id = bpe
            .raw_token_id("<|endoftext|>")
            .or_else(|| bpe.raw_token_id("<|im_start|>"))
            .unwrap_or(151_643);

        let st_path = [
            dir.join("model.safetensors"),
            dir.join("edit_tagger_fp16.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            VoiceError::Mlx(format!(
                "missing edit_tagger safetensors in {}",
                dir.display()
            ))
        })?;

        let backbone = MetalBidirQwen3::load(dir, Some(&st_path), MAX_SEQ_LEN)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger native metal load failed: {e}")))?;
        let mut heads = load_optional_tensors_f32(&st_path, EDIT_TAGGER_HEAD_TENSORS)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger head load failed: {e}")))?;
        let action_head = CpuMlpHead::from_map(&mut heads, "action_head")?;
        let mut punct_head = CpuMlpHead::from_map(&mut heads, "punct_head")?;
        if cfg.bayes_action_prior_weights.is_some() && cfg.bayes_punct_prior_weights.is_none() {
            for (b, &w) in punct_head
                .l2
                .bias
                .iter_mut()
                .zip(LEGACY_V25_PUNCT_PRIOR_WEIGHTS.iter())
            {
                *b -= w.ln();
            }
        }
        let ent_q = CpuDenseLinear::from_map(&mut heads, "ent_q")?;
        let ent_k = CpuDenseLinear::from_map(&mut heads, "ent_k")?;
        let null_ent_key = heads.remove("null_ent_key").map(|(_, v)| v);
        let utt_head = CpuMlpHead::from_map(&mut heads, "utt_head")?;
        let repair_router = if heads.contains_key("repair_router.probes") {
            Some(CpuRepairRouterHead::from_map(
                &mut heads,
                cfg.hidden_size,
                cfg.repair_router_num_heads,
                cfg.repair_router_threshold,
            )?)
        } else {
            None
        };
        let inner = Box::new(Mutex::new(MetalEditTaggerInner {
            backbone,
            action_head,
            punct_head,
            ent_q,
            ent_k,
            null_ent_key,
            utt_head,
            repair_router,
        }));

        let tagger = Self {
            cfg,
            bpe,
            bos_id,
            inner,
        };
        // Warm up bidirectional Metal kernels on a tiny synthetic draft.
        let _ = tagger.edit_draft("今天天气不错。", &["天气".to_string()], false);
        Ok(tagger)
    }

    /// Returns `true` (always running on the zero-MLX native Metal 3.1 backend).
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        true
    }

    /// Releases transient GPU scratchpad & KV working memory when idle.
    pub fn trim_memory(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.backbone.trim_memory();
        }
    }

    /// Runs ONE unmasked bidirectional Metal forward pass to tag `draft` against `entities`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    pub fn edit_draft(
        &self,
        draft: &str,
        entities: &[String],
        has_prev: bool,
    ) -> Result<EditTagDecision, VoiceError> {
        self.edit_draft_with_prev(draft, entities, None, has_prev)
    }

    /// Runs ONE unmasked bidirectional Metal forward pass to tag `draft` against `entities` and
    /// optional previous committed utterance context (`|P:<prev_tail>` for `v6+` checkpoints).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn edit_draft_with_prev(
        &self,
        draft: &str,
        entities: &[String],
        prev_text: Option<&str>,
        has_prev: bool,
    ) -> Result<EditTagDecision, VoiceError> {
        let atoms = split_edit_atoms(draft);
        if atoms.is_empty() {
            return Ok(EditTagDecision::AbortNoop);
        }
        let capped_ents: &[String] = &entities[..entities.len().min(MAX_ENTITIES)];
        let (ids, atom_pos, ent_pos, draft_tok_len) =
            self.encode_input(&atoms, capped_ents, prev_text);

        let content_chars = draft
            .chars()
            .filter(|c| !c.is_whitespace() && !is_punct_char(*c))
            .count();

        let raw_out = {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| VoiceError::Mlx("edit_tagger metal mutex poisoned".into()))?;
            self.eval_heads_native_metal(
                &mut inner,
                &ids,
                &atom_pos,
                &ent_pos,
                draft_tok_len,
                content_chars,
            )?
        };

        if raw_out.utt_cls == UTT_ABORT {
            if let Some(prob) = raw_out.repair_prob_opt {
                #[allow(clippy::cast_sign_loss)]
                let score_milli = (prob * 1000.0).round().clamp(0.0, 1000.0) as u16;
                return Ok(EditTagDecision::SemanticRepair {
                    fast_fallback: draft.trim().to_string(),
                    score_milli,
                });
            }
            return Ok(EditTagDecision::AbortNoop);
        }
        if raw_out.utt_cls == UTT_REWRITE && has_prev {
            return Ok(EditTagDecision::RewritePrev);
        }

        let act_logits = &raw_out.act_logits;
        let pncs = &raw_out.pncs;
        let mut acts = apply_coherent_del_margins(&atoms, &raw_out.raw_acts, act_logits);
        guard_non_filler_content_deletions(draft, &atoms, &mut acts);
        // Multi-modal prosody boundary invariant: Pass-1 ASR hears rising intonation & pauses,
        // whereas text-only `BidirEditTagger` does not. Deleting an acoustic sentence boundary
        // (`？`/`！`/`。`) into ZERO punctuation (when the preceding kept content atom has
        // `pncs[prev] == 0`) destroys prosodic structure (`是吗？就只有这两个。` ->
        // `是吗就只有这两个。`). Preserve `?`/`!` whenever the preceding clause survives, and
        // require `CONTENT_DEL_MIN_MARGIN` before deleting `。`/`.` to nothing.
        for i in 0..acts.len() {
            if acts[i] != ACT_DEL {
                continue;
            }
            let atom_str = atoms.get(i).map_or("", String::as_str);
            let mut ch_iter = atom_str.chars();
            let Some(ch) = ch_iter.next() else {
                continue;
            };
            if ch_iter.next().is_some() || crate::postprocess::punct_precedence(ch) < 3 {
                continue;
            }
            let prev_kept = (0..i).rev().find(|&j| acts[j] != ACT_DEL);
            let Some(prev_idx) = prev_kept else {
                continue;
            };
            let prev_re_puncts = pncs.get(prev_idx).copied().unwrap_or(0) > 0;
            if prev_re_puncts {
                continue;
            }
            let prev_is_content = atoms.get(prev_idx).is_some_and(|a| {
                !(a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char))
            });
            if !prev_is_content {
                continue;
            }
            if matches!(ch, '？' | '！' | '?' | '!') {
                acts[i] = ACT_KEEP;
            } else if let (Some(&k_lg), Some(&d_lg)) =
                (act_logits.get(i * 4), act_logits.get(i * 4 + 1))
                && d_lg - k_lg < CONTENT_DEL_MIN_MARGIN
            {
                acts[i] = ACT_KEEP;
            }
        }
        let reconstructed = crate::postprocess::normalize_script_punctuation_and_spacing(
            &reconstruct_from_tags(&atoms, &acts, pncs, &raw_out.ptrs, capped_ents),
        );
        if let Some(prob) = raw_out.repair_prob_opt {
            #[allow(clippy::cast_sign_loss)]
            let score_milli = (prob * 1000.0).round().clamp(0.0, 1000.0) as u16;
            return Ok(EditTagDecision::SemanticRepair {
                fast_fallback: reconstructed,
                score_milli,
            });
        }
        Ok(EditTagDecision::Append(reconstructed))
    }

    fn eval_heads_native_metal(
        &self,
        inner: &mut MetalEditTaggerInner,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
        draft_tok_len: usize,
        content_chars: usize,
    ) -> Result<EditTaggerRawOutput, VoiceError> {
        let h_all = inner.backbone.forward_hidden_f32(ids).map_err(|e| {
            VoiceError::Mlx(format!("edit_tagger native metal forward failed: {e}"))
        })?;
        let d = self.cfg.hidden_size;

        let repair_prob_opt = if content_chars > 5
            && let Some(ref router) = inner.repair_router
        {
            let dl = draft_tok_len.max(1).min(ids.len());
            let logit = router.forward_logit(&h_all[..dl * d], dl);
            let prob = 1.0_f32 / (1.0_f32 + (-logit).exp());
            (prob >= router.threshold).then_some(prob)
        } else {
            None
        };

        let a_count = atom_pos.len();
        let mut h_atoms = Vec::with_capacity(a_count * d);
        for &p in atom_pos {
            h_atoms.extend_from_slice(&h_all[p * d..(p + 1) * d]);
        }
        let h_bos = &h_all[..d];

        let act_logits = inner.action_head.forward(&h_atoms, a_count);
        let pnc_logits = inner.punct_head.forward(&h_atoms, a_count);
        let utt_logits = inner.utt_head.forward(h_bos, 1);

        let utt_cls = argmax_row_f32(&utt_logits);
        let pncs: Vec<i32> = (0..a_count)
            .map(|i| argmax_row_f32(&pnc_logits[i * 7..(i + 1) * 7]))
            .collect();

        let (raw_acts, ptrs) = if ent_pos.is_empty() {
            let acts = (0..a_count)
                .map(|i| argmax_row_f32(&act_logits[i * 4..i * 4 + 2]))
                .collect();
            (acts, vec![-1; a_count])
        } else {
            let acts = (0..a_count)
                .map(|i| argmax_row_f32(&act_logits[i * 4..(i + 1) * 4]))
                .collect();
            let e_count = ent_pos.len();
            let mut h_ents = Vec::with_capacity(e_count * d);
            for &p in ent_pos {
                h_ents.extend_from_slice(&h_all[p * d..(p + 1) * d]);
            }
            let q_e = inner.ent_q.forward(&h_atoms, a_count);
            let k_e = inner.ent_k.forward(&h_ents, e_count);
            let k_dim = inner.ent_q.out_dim;
            let has_null_slot = inner.null_ent_key.is_some() || self.cfg.has_null_ent_slot;
            let mut k_all: Vec<f32> =
                Vec::with_capacity((e_count + usize::from(inner.null_ent_key.is_some())) * k_dim);
            if let Some(ref k_null) = inner.null_ent_key {
                k_all.extend_from_slice(k_null);
            }
            k_all.extend_from_slice(&k_e);
            let n_keys = k_all.len() / k_dim;
            let mut ptrs = Vec::with_capacity(a_count);
            for i in 0..a_count {
                let q_row = &q_e[i * k_dim..(i + 1) * k_dim];
                let mut best_k = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for k in 0..n_keys {
                    let k_row = &k_all[k * k_dim..(k + 1) * k_dim];
                    let mut dot = 0.0_f32;
                    for t in 0..k_dim {
                        dot = q_row[t].mul_add(k_row[t], dot);
                    }
                    if dot > best_s {
                        best_s = dot;
                        best_k = k;
                    }
                }
                let raw = i32::try_from(best_k).unwrap_or(0);
                ptrs.push(if has_null_slot {
                    if raw <= 0 { -1 } else { raw - 1 }
                } else {
                    raw
                });
            }
            (acts, ptrs)
        };

        Ok(EditTaggerRawOutput {
            utt_cls,
            act_logits,
            raw_acts,
            pncs,
            ptrs,
            repair_prob_opt,
        })
    }

    /// Evaluates the optional `SemanticRepairRouter` probability (`[0.0, 1.0]`) on `draft` alone.
    ///
    /// Returns `Ok(None)` when the loaded checkpoint does not carry `repair_router.*` tensors.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    pub fn predict_repair_prob(&self, draft: &str) -> Result<Option<f32>, VoiceError> {
        let atoms = split_edit_atoms(draft);
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| VoiceError::Mlx("edit_tagger metal mutex poisoned".into()))?;
        if inner.repair_router.is_none() {
            return Ok(None);
        }
        if atoms.is_empty() {
            return Ok(Some(0.0));
        }
        let (ids, _, _, draft_tok_len) = self.encode_input(&atoms, &[], None);
        let h_all = inner.backbone.forward_hidden_f32(&ids).map_err(|e| {
            VoiceError::Mlx(format!("edit_tagger native metal forward failed: {e}"))
        })?;
        let d = self.cfg.hidden_size;
        let dl = draft_tok_len.max(1).min(ids.len());
        let logit = inner
            .repair_router
            .as_ref()
            .map_or(0.0, |r| r.forward_logit(&h_all[..dl * d], dl));
        Ok(Some(1.0_f32 / (1.0_f32 + (-logit).exp())))
    }

    fn encode_input(
        &self,
        atoms: &[String],
        entities: &[String],
        prev_text: Option<&str>,
    ) -> (Vec<u32>, Vec<usize>, Vec<usize>, usize) {
        let mut ids: Vec<u32> = Vec::with_capacity(atoms.len() * 2 + entities.len() * 4 + 24);
        ids.push(self.bos_id);
        let mut atom_pos = Vec::with_capacity(atoms.len());
        for a in atoms {
            atom_pos.push(ids.len());
            let toks = self.bpe.encode_u32(a);
            if toks.is_empty() {
                ids.push(self.bos_id);
            } else {
                ids.extend(toks);
            }
        }
        let draft_tok_len = ids.len().min(MAX_SEQ_LEN);
        let mut ent_pos = Vec::with_capacity(entities.len());
        for (idx, ent) in entities.iter().take(MAX_ENTITIES).enumerate() {
            ent_pos.push(ids.len());
            ids.extend(self.bpe.encode_u32(&format!("|{}:", idx + 1)));
            ids.extend(self.bpe.encode_u32(ent));
        }
        if self.cfg.supports_prev_context
            && let Some(prev) = prev_text
        {
            let trimmed = prev.trim();
            if !trimmed.is_empty() {
                let tail: String = trimmed
                    .chars()
                    .rev()
                    .take(MAX_PREV_CHARS)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                ids.extend(self.bpe.encode_u32("|P:"));
                ids.extend(self.bpe.encode_u32(&tail));
            }
        }
        if ids.len() > MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN);
        }
        let last_i = ids.len().saturating_sub(1);
        for p in &mut atom_pos {
            if *p > last_i {
                *p = last_i;
            }
        }
        for p in &mut ent_pos {
            if *p > last_i {
                *p = last_i;
            }
        }
        (ids, atom_pos, ent_pos, draft_tok_len)
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}')
}

fn is_punct_char(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '？' | '！' | '、' | '；' | '：' | ',' | '.' | '?' | '!' | ';' | ':'
    )
}

fn is_ascii_word_char(ch: char) -> bool {
    ch.is_ascii()
        && (ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '+' | '-' | '/' | '#' | '@'))
}

/// Deterministic atom splitter matching `tools/train_v29_bidir_edit_tagger.py::split_edit_atoms`
/// bit-for-bit.
#[must_use]
pub fn split_edit_atoms(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut atoms = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if is_cjk(ch) || is_punct_char(ch) {
            atoms.push(ch.to_string());
            i += 1;
            continue;
        }
        if is_ascii_word_char(ch) {
            let mut j = i + 1;
            while j < chars.len() && is_ascii_word_char(chars[j]) {
                j += 1;
            }
            let mut word: String = chars[i..j].iter().collect();
            let mut trail = Vec::new();
            while word.len() > 1
                && word
                    .chars()
                    .last()
                    .is_some_and(|c| matches!(c, '.' | ',' | '?' | '!' | ';' | ':'))
            {
                if let Some(tp) = word.pop() {
                    trail.push(tp);
                }
            }
            atoms.push(word);
            for tp in trail.into_iter().rev() {
                atoms.push(tp.to_string());
            }
            i = j;
            continue;
        }
        atoms.push(ch.to_string());
        i += 1;
    }
    atoms
}

fn needs_ascii_space(prev: &str, nxt: &str) -> bool {
    let Some(p_end) = prev.chars().last() else {
        return false;
    };
    let Some(n_beg) = nxt.chars().next() else {
        return false;
    };
    p_end.is_ascii_alphanumeric() && n_beg.is_ascii_alphanumeric()
}

fn is_spoken_or_ascii_digit(c: char) -> bool {
    c.is_ascii_digit()
        || matches!(
            c,
            '零' | '〇'
                | '一'
                | '二'
                | '两'
                | '三'
                | '四'
                | '五'
                | '六'
                | '七'
                | '八'
                | '九'
                | '十'
                | '百'
                | '千'
        )
}

fn ascii_levenshtein(a: &[u8], b: &[u8]) -> usize {
    let m = b.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for (i, &ac) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn phonetic_initial_group(b: u8) -> u8 {
    match b {
        b'c' | b'k' | b'q' => b'k',
        b's' | b'z' => b's',
        b'f' | b'v' => b'f',
        b'i' | b'y' => b'i',
        other => other,
    }
}

/// Universal acoustic & lexical grounding invariant for `SUB_B..SUB_I` entity replacement:
/// 1. **Digit preservation**: if `span_atoms` contains spoken or Arabic digits (`idea三八`, `I D
///    R三八零`, `a一百`), `entity` MUST contain an ASCII digit (`IDEA-380`, `A100`) — never
///    overwrite a numeric identifier with a digit-less word (`Please`, `In`).
/// 2. **Cross-script & ASCII grounding**: pure-CJK spans require phonetic match (`卡购` <->
///    `cargo`, `可拉得` <-> `clade`); ASCII spans replaced by pure-ASCII entities require exact
///    compacted equality (`post mortem` <-> `postmortem`, `ML Training`), phonetic RAG match
///    (`a一百` <-> `A100`, `Laria` <-> `Lyria`), or high lexical similarity (`>= 0.55` with
///    matching initial phonetic class) — structurally blocking `idea` -> `Please` and `I D R` ->
///    `In`.
fn is_sub_span_grounded(span_atoms: &[String], entity: &str) -> bool {
    let joined: String = span_atoms.iter().map(String::as_str).collect();
    if joined.is_empty() {
        return false;
    }
    let entity_has_cjk = entity.chars().any(is_cjk);
    // Invariant 1: never drop spoken or Arabic digits when replacing with a digit-less ASCII word.
    let span_has_digit = joined.chars().any(is_spoken_or_ascii_digit);
    let entity_has_digit = entity
        .chars()
        .any(|c| c.is_ascii_digit() || is_spoken_or_ascii_digit(c));
    if span_has_digit && !entity_has_digit && !entity_has_cjk {
        return false;
    }
    if entity_has_cjk {
        let span_has_cjk = joined.chars().any(is_cjk);
        let entity_has_ascii = entity.chars().any(|c| c.is_ascii_alphanumeric());
        // Invariant 3: a pure-CJK entity (`是要`) MUST NEVER overwrite a pure-ASCII span
        // (`rewrite`), and any CJK replacement requires phonetic or character grounding.
        if !span_has_cjk && !entity_has_ascii {
            return false;
        }
        if joined == entity {
            return true;
        }
        if !PhoneticMemoryIndex::from_terms([entity])
            .retrieve_for_draft(&joined, 1)
            .is_empty()
        {
            return true;
        }
        let shared_cjk = joined
            .chars()
            .filter(|&c| is_cjk(c) && entity.chars().any(|ec| ec == c))
            .count();
        if shared_cjk >= 1 && joined.chars().filter(|&c| is_cjk(c)).count() >= 2 {
            return true;
        }
        if entity_has_ascii {
            let span_alnum: String = joined
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let ent_alnum: String = entity
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if !span_alnum.is_empty() && span_alnum == ent_alnum {
                return true;
            }
        }
        return false;
    }

    let span_has_ascii = span_atoms
        .iter()
        .any(|a| a.chars().any(|c| c.is_ascii_alphanumeric()));
    if span_has_ascii {
        let span_alnum: String = joined
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let ent_alnum: String = entity
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if !span_alnum.is_empty() && span_alnum == ent_alnum {
            return true;
        }
        if !PhoneticMemoryIndex::from_terms([entity])
            .retrieve_for_draft(&joined, 1)
            .is_empty()
        {
            return true;
        }
        if !span_alnum.is_empty() && !ent_alnum.is_empty() {
            let a = span_alnum.as_bytes();
            let b = ent_alnum.as_bytes();
            let max_len = a.len().max(b.len());
            let is_two_char_swap = a.len() == 2 && b.len() == 2 && a[0] == b[1] && a[1] == b[0];
            if is_two_char_swap {
                return true;
            }
            if max_len >= 3 {
                let dist = ascii_levenshtein(a, b);
                // High overall lexical similarity (`>= 75%`, e.g. `lmtraining` <-> `mltraining`),
                // or moderate similarity (`>= 55%`) with matching initial phonetic group.
                if dist * 4 <= max_len
                    || (phonetic_initial_group(a[0]) == phonetic_initial_group(b[0])
                        && dist * 20 <= max_len * 9)
                {
                    return true;
                }
            }
        }
        return false;
    }

    !PhoneticMemoryIndex::from_terms([entity])
        .retrieve_for_draft(&joined, 1)
        .is_empty()
}

fn single_punct_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    let ch = it.next()?;
    if it.next().is_none() && is_punct_char(ch) {
        Some(ch)
    } else {
        None
    }
}

/// Emits a punctuation token under the universal [`crate::postprocess::punct_precedence`] lattice:
/// - Drops leading punctuation (when filler deletion removed everything before it).
/// - Collapses ANY adjacent punctuation collision (`？` + `，` -> `？`, `，` + `。` -> `。`, `，` +
///   `，` -> `，`, `？` + `。` -> `？`), making consecutive punctuation impossible.
fn push_punct_with_precedence<'a>(out: &mut Vec<&'a str>, punct: &'a str) {
    let Some(new_ch) = single_punct_char(punct) else {
        out.push(punct);
        return;
    };
    if out.is_empty() {
        return;
    }
    if let Some(&prev) = out.last()
        && let Some(prev_ch) = single_punct_char(prev)
    {
        if crate::postprocess::punct_precedence(new_ch)
            > crate::postprocess::punct_precedence(prev_ch)
        {
            out.pop();
            out.push(punct);
        }
        return;
    }
    out.push(punct);
}

/// Deterministic reconstruction matching
/// `tools/train_v29_bidir_edit_tagger.py::reconstruct_from_tags` bit-for-bit, upgraded with the
/// universal punctuation precedence lattice so filler deletion can never create adjacent marks.
/// Returns `true` when `atoms[i]` is the opening comma of a comma-wrapped hesitation filler
/// (`，呃，` / `，嗯，`) whose flanking commas and filler atoms were all marked `ACT_DEL`, AND both
/// flanking clauses are long independent clauses (`>= 8` non-punct atoms on the left AND `>= 8`
/// non-punct atoms on the right). For short clauses (`那数字，呃，已经很好了。` ->
/// `那数字已经很好了。`, `...句子里的逗号，嗯，不应该存在。` -> `...句子里的逗号不应该存在。`),
/// dropping the filler drops BOTH flanking commas so no orphan comma remains (#818/#820).
fn is_deleted_comma_wrapped_filler(atoms: &[String], actions: &[i32], i: usize) -> bool {
    let n = atoms.len();
    if !matches!(atoms[i].as_str(), "，" | ",") || i + 2 >= n {
        return false;
    }
    let mut j = i + 1;
    while j < n
        && actions.get(j).copied().unwrap_or(ACT_KEEP) == ACT_DEL
        && is_spoken_hesitation_atom(&atoms[j])
    {
        j += 1;
    }
    if !(j > i + 1
        && j < n
        && matches!(atoms[j].as_str(), "，" | ",")
        && actions.get(j).copied().unwrap_or(ACT_KEEP) == ACT_DEL)
    {
        return false;
    }
    let left_clause_atoms = (0..i)
        .rev()
        .take_while(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) == ACT_DEL
                || single_punct_char(&atoms[k]).is_none()
        })
        .filter(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) != ACT_DEL
                && single_punct_char(&atoms[k]).is_none()
        })
        .count();
    let right_clause_atoms = (j + 1..n)
        .take_while(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) == ACT_DEL
                || single_punct_char(&atoms[k]).is_none()
        })
        .filter(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) != ACT_DEL
                && single_punct_char(&atoms[k]).is_none()
        })
        .count();
    left_clause_atoms >= 8 && right_clause_atoms >= 8
}

/// Deterministic reconstruction matching
/// `tools/train_v29_bidir_edit_tagger.py::reconstruct_from_tags` bit-for-bit, upgraded with the
/// universal punctuation precedence lattice so filler deletion can never create adjacent marks.
#[must_use]
pub fn reconstruct_from_tags(
    atoms: &[String],
    actions: &[i32],
    puncts: &[i32],
    ent_ptrs: &[i32],
    entities: &[String],
) -> String {
    let mut out: Vec<&str> = Vec::with_capacity(atoms.len() * 2);
    let mut in_active_sub = false;
    let n = atoms.len();
    for i in 0..n {
        let act = actions.get(i).copied().unwrap_or(ACT_KEEP);
        let p_id = puncts.get(i).copied().unwrap_or(0);
        if act == ACT_DEL {
            if !out.is_empty()
                && out.last().and_then(|s| single_punct_char(s)).is_none()
                && is_deleted_comma_wrapped_filler(atoms, actions, i)
            {
                push_punct_with_precedence(&mut out, "，");
            }
            in_active_sub = false;
            continue;
        }
        if act == ACT_SUB_B {
            let mut span_end = i + 1;
            while span_end < n && actions.get(span_end).copied().unwrap_or(ACT_KEEP) == ACT_SUB_I {
                span_end += 1;
            }
            let is_single_atom_sub = span_end == i + 1;
            // General self-identity invariant: if a single-atom span ALREADY matches an entity in
            // `entities` verbatim (case-insensitively), keep that exact entity rather than letting
            // a noisy pointer overwrite it with a distractor (e.g. `ML` -> `Colab`).
            let exact_self = if is_single_atom_sub {
                entities
                    .iter()
                    .find(|e| e.eq_ignore_ascii_case(&atoms[i]))
                    .map(String::as_str)
            } else {
                None
            };
            let ptr = ent_ptrs.get(i).copied().unwrap_or(-1);
            let matched = exact_self.or_else(|| {
                if ptr >= 0 {
                    usize::try_from(ptr)
                        .ok()
                        .and_then(|idx| entities.get(idx))
                        .map(String::as_str)
                        .filter(|ent| is_sub_span_grounded(&atoms[i..span_end], ent))
                } else {
                    None
                }
            });
            in_active_sub = matched.is_some();
            let piece = matched.unwrap_or(atoms[i].as_str());
            if let Some(&prev) = out.last()
                && needs_ascii_space(prev, piece)
            {
                out.push(" ");
            }
            out.push(piece);
        } else if act == ACT_SUB_I {
            if !in_active_sub {
                let piece = atoms[i].as_str();
                if let Some(&prev) = out.last()
                    && needs_ascii_space(prev, piece)
                {
                    out.push(" ");
                }
                out.push(piece);
            }
        } else {
            in_active_sub = false;
            let piece = atoms[i].as_str();
            if single_punct_char(piece).is_some() {
                push_punct_with_precedence(&mut out, piece);
                continue;
            }
            if let Some(&prev) = out.last()
                && needs_ascii_space(prev, piece)
            {
                out.push(" ");
            }
            out.push(piece);
        }

        let is_span_end = act == ACT_KEEP
            || (matches!(act, ACT_SUB_B | ACT_SUB_I)
                && (i + 1 >= n || actions.get(i + 1).copied().unwrap_or(ACT_KEEP) != ACT_SUB_I));
        if is_span_end && (1..7).contains(&p_id) {
            let mut nxt_is_kept_p = false;
            for (j, nxt_atom) in atoms.iter().enumerate().skip(i + 1) {
                if actions.get(j).copied().unwrap_or(ACT_KEEP) != ACT_DEL {
                    nxt_is_kept_p = single_punct_char(nxt_atom).is_some();
                    break;
                }
            }
            if !nxt_is_kept_p
                && let Ok(idx) = usize::try_from(p_id)
                && let Some(&p_str) = PUNCT_CHARS.get(idx)
            {
                push_punct_with_precedence(&mut out, p_str);
            }
        }
    }
    out.concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_edit_atoms_preserves_identifiers_and_detaches_trailing_punct() {
        assert_eq!(
            split_edit_atoms("检查一下agents.md和v0.24，再看debug."),
            vec![
                "检",
                "查",
                "一",
                "下",
                "agents.md",
                "和",
                "v0.24",
                "，",
                "再",
                "看",
                "debug",
                "."
            ]
        );
    }

    #[test]
    fn reconstruct_from_tags_handles_entity_sub_filler_del_and_spacing() {
        let atoms = split_edit_atoms("a一百，呃，如果要用post mortem写到clade里面。");
        // [a, 一, 百, ，, 呃, ，, 如, 果, 要, 用, post, mortem, 写, 到, clade, 里, 面, 。]
        let mut acts = vec![ACT_KEEP; atoms.len()];
        let pncs = vec![0; atoms.len()];
        let mut ptrs = vec![0; atoms.len()];
        // a一百 -> A100 (slot 0)
        acts[0] = ACT_SUB_B;
        acts[1] = ACT_SUB_I;
        acts[2] = ACT_SUB_I;
        ptrs[0] = 0;
        // 呃， -> DEL
        acts[4] = ACT_DEL;
        acts[5] = ACT_DEL;
        // post mortem -> postmortem (slot 1)
        acts[10] = ACT_SUB_B;
        acts[11] = ACT_SUB_I;
        ptrs[10] = 1;

        let ents = vec!["A100".to_string(), "postmortem".to_string()];
        let out = reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, &ents);
        assert_eq!(out, "A100，如果要用postmortem写到clade里面。");
    }

    #[test]
    fn guard_non_filler_content_deletions_protects_real_words() {
        let draft4 = "UI的话，我希望呃，就是content的部分应该铺满整个screen。";
        let atoms4 = split_edit_atoms(draft4);
        let mut acts4 = vec![ACT_KEEP; atoms4.len()];
        for a in acts4.iter_mut().take(5) {
            *a = ACT_DEL;
        }
        acts4[7] = ACT_DEL; // 呃
        guard_non_filler_content_deletions(draft4, &atoms4, &mut acts4);
        assert_eq!(acts4[0], ACT_KEEP);
        assert_eq!(acts4[4], ACT_KEEP);
        assert_eq!(acts4[7], ACT_DEL);
    }

    #[test]
    fn punct_precedence_lattice_prevents_any_consecutive_or_leading_punct() {
        // Live regression: `怎么办？呃，我觉得` with `DEL(呃)` must collapse `？,` -> `？`
        let atoms1 = split_edit_atoms("未来怎么办？呃，我觉得应该存下来。");
        let mut acts1 = vec![ACT_KEEP; atoms1.len()];
        let del_idx = atoms1.iter().position(|a| a == "呃").unwrap_or(0);
        assert_eq!(atoms1[del_idx], "呃");
        acts1[del_idx] = ACT_DEL;
        let out1 = reconstruct_from_tags(
            &atoms1,
            &acts1,
            &vec![0; atoms1.len()],
            &vec![0; atoms1.len()],
            &[],
        );
        assert_eq!(out1, "未来怎么办？我觉得应该存下来。");

        // Stronger sentence terminator replaces weaker clause comma (`好的，呃。` -> `好的。`)
        let atoms2 = split_edit_atoms("好的，呃。");
        let mut acts2 = vec![ACT_KEEP; atoms2.len()];
        acts2[3] = ACT_DEL; // 呃
        let out2 = reconstruct_from_tags(
            &atoms2,
            &acts2,
            &vec![0; atoms2.len()],
            &vec![0; atoms2.len()],
            &[],
        );
        assert_eq!(out2, "好的。");

        // Leading punctuation left behind after deleting initial filler (`呃，注意看。` ->
        // `注意看。`)
        let atoms3 = split_edit_atoms("呃，注意看。");
        let mut acts3 = vec![ACT_KEEP; atoms3.len()];
        acts3[0] = ACT_DEL; // 呃
        let out3 = reconstruct_from_tags(
            &atoms3,
            &acts3,
            &vec![0; atoms3.len()],
            &vec![0; atoms3.len()],
            &[],
        );
        assert_eq!(out3, "注意看。");
    }

    #[test]
    fn coherent_del_margins_keep_discourse_pairs_atomic_and_preserve_repeat_tail() {
        // Atomic 2-char discourse filler `就是`: `就(+3.91)` + `是(+2.11)` -> both DEL, never `是`
        let atoms1 = split_edit_atoms("不是就是很多");
        let raw1 = vec![ACT_KEEP, ACT_KEEP, ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP];
        let logits1 = vec![
            5.0, 0.0, 0.0, 0.0, // 不
            5.0, 0.0, 0.0, 0.0, // 是
            3.5, 7.41, 0.0, 0.0, // 就 (+3.91)
            4.92, 7.03, 0.0, 0.0, // 是 (+2.11)
            5.0, 0.0, 0.0, 0.0, // 很
            5.0, 0.0, 0.0, 0.0, // 多
        ];
        let acts1 = apply_coherent_del_margins(&atoms1, &raw1, &logits1);
        assert_eq!(
            acts1,
            vec![ACT_KEEP, ACT_KEEP, ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP]
        );

        // Repeated 2-char unit `一个一个长文`: first `一个` DEL, second `一(+2.86) 个(+1.28)` must
        // restore `一` to KEEP so `一个长文` stays intact (never orphaned `个长文`).
        let atoms2 = split_edit_atoms("一个一个长文");
        let raw2 = vec![ACT_DEL, ACT_DEL, ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP];
        let logits2 = vec![
            3.49, 7.33, 0.0, 0.0, // 一 (+3.84)
            3.93, 7.10, 0.0, 0.0, // 个 (+3.17)
            4.12, 6.98, 0.0, 0.0, // 一 (+2.86)
            5.61, 6.89, 0.0, 0.0, // 个 (+1.28)
            5.0, 0.0, 0.0, 0.0, // 长
            5.0, 0.0, 0.0, 0.0, // 文
        ];
        let acts2 = apply_coherent_del_margins(&atoms2, &raw2, &logits2);
        assert_eq!(
            acts2,
            vec![ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP, ACT_KEEP, ACT_KEEP]
        );
    }

    #[test]
    #[ignore = "requires local installed edit_tagger weights"]
    fn edit_tagger_id568_live_weights_regression() {
        let dir = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR").unwrap_or_else(|_| {
            format!(
                "{}/Library/Application Support/Chime/voice-models/edit_tagger",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let Ok(tagger) = BidirEditTagger::load_from_dir(Path::new(&dir)) else {
            return;
        };
        let draft = "就是一个一个长文，那在不同的输入法下面呃，不是呃，\
                     不同的字体下面怎么样让它能显示的干净漂亮？";
        let out = tagger.edit_draft(draft, &[], false);
        assert!(
            matches!(
                out,
                Ok(EditTagDecision::Append(ref s))
                    if s.contains("一个长文")
                        && !s.contains("输入法下面")
                        && s.contains("在不同的字体下面")
            ),
            "unexpected #568 output: {out:?}"
        );
        let neg = "同时又不是，呃，就是很多if else。";
        let out_neg = tagger.edit_draft(neg, &[], false);
        assert!(
            matches!(
                out_neg,
                Ok(EditTagDecision::Append(ref s))
                    if s.contains("同时又不是") && !s.contains("不是是") && s.contains("很多if else")
            ),
            "unexpected negation output: {out_neg:?}"
        );
        // Live regression #572 / #574: unrelated `In` / `Please` in `rag_terms` MUST NEVER
        // overwrite `idea三八零` or `I D R三八零`.
        let id574 = "说的是把idea三八零直接fix掉吧，结果输出来的东西是错的。";
        let out574 = tagger.edit_draft(id574, &["Please".to_string()], false);
        assert!(
            matches!(
                out574,
                Ok(EditTagDecision::Append(ref s))
                    if !s.contains("Please") && s.contains("idea")
            ),
            "unexpected #574 output: {out574:?}"
        );
        let id572 = "把I D R三八零直接fix掉吧。";
        let out572 = tagger.edit_draft(id572, &["In".to_string(), "Please".to_string()], false);
        assert!(
            matches!(
                out572,
                Ok(EditTagDecision::Append(ref s)) if !s.contains("把In") && !s.contains("Please")
            ),
            "unexpected #572 output: {out572:?}"
        );
    }

    #[test]
    fn sub_span_grounding_blocks_digit_drop_and_unrelated_ascii_substitutions() {
        // #574: `idea三八` MUST NOT be replaced by digit-less unrelated `Please`
        let s574: Vec<String> = ["idea", "三", "八"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(!is_sub_span_grounded(&s574, "Please"));
        // #572: `I D R三八零` MUST NOT be replaced by `In`
        let s572: Vec<String> = ["I", "D", "R", "三", "八", "零"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(!is_sub_span_grounded(&s572, "In"));
        // Unrelated single-word ASCII swap (`ML` -> `Colab`) blocked
        assert!(!is_sub_span_grounded(&["ML".to_string()], "Colab"));
        // Valid grounding preserved: `post mortem` -> `postmortem`, `a一百` -> `A100`, `ML
        // Training`
        assert!(is_sub_span_grounded(
            &["post".to_string(), "mortem".to_string()],
            "postmortem"
        ));
        assert!(is_sub_span_grounded(
            &["a".to_string(), "一".to_string(), "百".to_string()],
            "A100"
        ));
        assert!(is_sub_span_grounded(
            &["ML".to_string(), "Training".to_string()],
            "ML Training"
        ));
        // #645: pure-CJK entity (`是要`) MUST NEVER overwrite pure-ASCII (`rewrite`) or an
        // unrelated CJK span (`没有`), while phonetically grounded CJK repairs (`受精体` ->
        // `瘦金体`, `低信原理` -> `第一性原理`) stay allowed.
        assert!(!is_sub_span_grounded(&["rewrite".to_string()], "是要"));
        assert!(!is_sub_span_grounded(
            &["rewrite".to_string(), "呃".to_string()],
            "是要"
        ));
        assert!(!is_sub_span_grounded(
            &["没".to_string(), "有".to_string()],
            "是要"
        ));
        assert!(is_sub_span_grounded(
            &["受".to_string(), "精".to_string(), "体".to_string()],
            "瘦金体"
        ));
        assert!(is_sub_span_grounded(
            &[
                "低".to_string(),
                "信".to_string(),
                "原".to_string(),
                "理".to_string()
            ],
            "第一性原理"
        ));
    }

    #[test]
    #[ignore = "requires local installed edit_tagger weights"]
    #[allow(clippy::cast_precision_loss, clippy::expect_used)]
    fn edit_tagger_native_metal_speed_and_smoke() {
        let dir = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR").unwrap_or_else(|_| {
            format!(
                "{}/Library/Application Support/Chime/voice-models/edit_tagger",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let path = Path::new(&dir);
        let metal = BidirEditTagger::load_from_dir(path).expect("load native metal edit_tagger");
        assert!(metal.is_native_metal());

        let cases: &[(&str, &[&str], bool)] = &[
            ("今天天气不错。", &["天气"], false),
            (
                "就是一个一个长文，那在不同的输入法下面呃，不是呃，\
                 不同的字体下面怎么样让它能显示的干净漂亮？",
                &[],
                false,
            ),
            ("同时又不是，呃，就是很多if else。", &[], false),
            (
                "说的是把idea三八零直接fix掉吧，结果输出来的东西是错的。",
                &["Please", "IDEA-380"],
                false,
            ),
            ("把卡购编译一下，然后运行测验。", &["cargo"], false),
            ("呃，算了。", &[], false),
            ("把这个改成明天下午三点吧。", &[], true),
            (
                "我们用这个可拉得来管理所有的架构文档和设计评审。",
                &["Clade", "RFC-67"],
                false,
            ),
        ];

        let mut metal_total_us = 0u128;
        for (draft, ents, has_prev) in cases {
            let ents_vec: Vec<String> = ents.iter().map(|s| (*s).to_string()).collect();
            let t0 = std::time::Instant::now();
            let out_m = metal
                .edit_draft(draft, &ents_vec, *has_prev)
                .expect("metal edit_draft");
            metal_total_us += t0.elapsed().as_micros();
            eprintln!("  [{draft}] -> {out_m:?}");
        }
        let n = cases.len() as f64;
        eprintln!(
            "BidirEditTagger native Metal PASS ({}/{} cases) | avg: {:.2} ms",
            cases.len(),
            cases.len(),
            (metal_total_us as f64) / n / 1000.0,
        );
    }
}
