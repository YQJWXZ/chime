//! Compact vocabulary and greedy canonical-BPE encoder shared by CPU and Metal rerankers.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Compact vocabulary mapping UTF-8 word/character/subword pieces to token indices
/// (`0..vocab_size`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactVocab {
    pieces: HashMap<String, u32>,
    unk_token: u32,
    bos_token: u32,
}

impl CompactVocab {
    /// Constructs a vocabulary from an ordered slice of token strings (`[BOS, UNK, ...]`).
    #[must_use]
    pub fn from_tokens(tokens: &[String]) -> Self {
        let mut pieces = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            if let Ok(id) = u32::try_from(idx) {
                pieces.insert(tok.clone(), id);
            }
        }
        Self {
            pieces,
            bos_token: 0,
            unk_token: 1.min(u32::try_from(tokens.len().saturating_sub(1)).unwrap_or(0)),
        }
    }

    /// Greedy longest-match subword/character tokenizer over `text` (up to 6-char pieces).
    /// Encodes `text` using canonical BPE merge-rank order (lower token ID = earlier merge) so
    /// Stage-2 neural scoring sees the exact same subword segmentation as Qwen3 pretraining
    /// (e.g. `非常好了` -> `["非常", "好了"]` instead of OOD greedy `["非常好", "了"]`, `挺好的` ->
    /// `["挺", "好的"]`).
    #[must_use]
    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.chars().count() + usize::from(prepend_bos));
        if prepend_bos {
            ids.push(self.bos_token);
        }
        let mut spans: smallvec::SmallVec<[(usize, usize); 64]> = smallvec::SmallVec::new();
        for run in text.split_whitespace() {
            spans.clear();
            let mut it = run.char_indices().peekable();
            while let Some((b0, _)) = it.next() {
                let b1 = it.peek().map_or(run.len(), |&(next_b, _)| next_b);
                spans.push((b0, b1));
            }
            while spans.len() > 1 {
                // Canonical BPE: merge the adjacent pair whose combined token has the smallest ID.
                let mut best: Option<(u32, usize, usize)> = None; // (token_id, start_idx, width)
                for idx in 0..spans.len() - 1 {
                    let slice = &run[spans[idx].0..spans[idx + 1].1];
                    if let Some(&tid) = self.pieces.get(slice)
                        && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                    {
                        best = Some((tid, idx, 2));
                    }
                }
                // Pruned-vocab fallback: if no 2-piece merge exists, allow a direct 3-piece span
                // when an intermediate 2-char token was pruned from the compact vocabulary.
                if best.is_none() && spans.len() >= 3 {
                    for idx in 0..spans.len() - 2 {
                        let slice = &run[spans[idx].0..spans[idx + 2].1];
                        if let Some(&tid) = self.pieces.get(slice)
                            && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                        {
                            best = Some((tid, idx, 3));
                        }
                    }
                }
                let Some((_, idx, width)) = best else {
                    break;
                };
                let merged_end = spans[idx + width - 1].1;
                spans[idx].1 = merged_end;
                for _ in 1..width {
                    spans.remove(idx + 1);
                }
            }
            for &(b0, b1) in &spans {
                let tid = self
                    .pieces
                    .get(&run[b0..b1])
                    .copied()
                    .unwrap_or(self.unk_token);
                ids.push(tid);
            }
        }
        ids
    }

    /// Encodes `text` using canonical BPE merge-rank order while preserving exact UTF-8 byte spans
    /// `(token_id, byte_start, byte_end)` in `text` (`clade:RFC-99` P0).
    #[must_use]
    pub fn encode_with_spans(&self, text: &str) -> Vec<(u32, usize, usize)> {
        let mut out = Vec::with_capacity(text.chars().count());
        let mut spans: smallvec::SmallVec<[(usize, usize); 64]> = smallvec::SmallVec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() {
                if let Some(ch) = text[i..].chars().next()
                    && ch.is_whitespace()
                {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            if i >= bytes.len() {
                break;
            }
            let run_start = i;
            while i < bytes.len() {
                if let Some(ch) = text[i..].chars().next()
                    && !ch.is_whitespace()
                {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            let run = &text[run_start..i];
            spans.clear();
            let mut it = run.char_indices().peekable();
            while let Some((b0, _)) = it.next() {
                let b1 = it.peek().map_or(run.len(), |&(next_b, _)| next_b);
                spans.push((b0, b1));
            }
            while spans.len() > 1 {
                let mut best: Option<(u32, usize, usize)> = None;
                for idx in 0..spans.len() - 1 {
                    let slice = &run[spans[idx].0..spans[idx + 1].1];
                    if let Some(&tid) = self.pieces.get(slice)
                        && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                    {
                        best = Some((tid, idx, 2));
                    }
                }
                if best.is_none() && spans.len() >= 3 {
                    for idx in 0..spans.len() - 2 {
                        let slice = &run[spans[idx].0..spans[idx + 2].1];
                        if let Some(&tid) = self.pieces.get(slice)
                            && best.is_none_or(|(best_tid, _, _)| tid < best_tid)
                        {
                            best = Some((tid, idx, 3));
                        }
                    }
                }
                let Some((_, idx, width)) = best else {
                    break;
                };
                let merged_end = spans[idx + width - 1].1;
                spans[idx].1 = merged_end;
                for _ in 1..width {
                    spans.remove(idx + 1);
                }
            }
            for &(b0, b1) in &spans {
                let tid = self
                    .pieces
                    .get(&run[b0..b1])
                    .copied()
                    .unwrap_or(self.unk_token);
                out.push((tid, run_start + b0, run_start + b1));
            }
        }
        out
    }

    /// Looks up the exact token ID for a single piece (e.g. clause-boundary punctuation).
    #[must_use]
    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.pieces.get(piece).copied()
    }

    /// Returns the BOS token ID (`0` for standard Chime vocabularies).
    #[must_use]
    pub const fn bos_token(&self) -> u32 {
        self.bos_token
    }

    /// Returns the UNK token ID.
    #[must_use]
    pub const fn unk_token(&self) -> u32 {
        self.unk_token
    }

    /// Returns the number of distinct token pieces in this vocabulary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Returns `true` when the vocabulary contains no token pieces.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bpe_prefers_lower_merge_rank() {
        let mut pieces = HashMap::new();
        pieces.insert("非".to_string(), 10);
        pieces.insert("常".to_string(), 11);
        pieces.insert("好".to_string(), 403);
        pieces.insert("了".to_string(), 230);
        pieces.insert("非常".to_string(), 1059);
        pieces.insert("好了".to_string(), 5809);
        pieces.insert("非常好".to_string(), 9487);
        let vocab = CompactVocab {
            pieces,
            bos_token: 0,
            unk_token: 1,
        };
        assert_eq!(vocab.encode("非常好了", false), vec![1059, 5809]);
        assert_eq!(
            vocab
                .encode_with_spans("非常好了")
                .iter()
                .map(|&(id, _, _)| id)
                .collect::<Vec<_>>(),
            vec![1059, 5809]
        );
    }

    #[test]
    fn token_id_and_bos_unk_helpers() {
        let vocab = CompactVocab::from_tokens(&[
            "<bos>".to_string(),
            "<unk>".to_string(),
            "量化".to_string(),
        ]);
        assert_eq!(vocab.token_id("量化"), Some(2));
        assert_eq!(vocab.token_id("missing"), None);
        assert_eq!(vocab.bos_token(), 0);
        assert_eq!(vocab.unk_token(), 1);
        assert!(vocab.len() >= 2);
        assert!(!vocab.is_empty());
    }
}
