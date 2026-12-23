//! Capability-level reranking backend contract shared by Metal and CPU implementations.

use std::fmt;

use crate::ComputeError;

/// Identifies which concrete reranking backend is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RerankBackendKind {
    /// Native Apple Metal 3.1 implementation.
    Metal,
    /// Portable pure-Rust CPU implementation.
    Cpu,
}

impl RerankBackendKind {
    /// Stable lowercase identifier suitable for logs and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Cpu => "cpu",
        }
    }
}

impl fmt::Display for RerankBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A backend-agnostic candidate scoring request over already-tokenized sequences.
#[derive(Debug, Clone, Copy)]
pub struct RerankRequest<'a> {
    /// Tokenized left-context prefix (must be non-empty).
    pub prefix_ids: &'a [u32],
    /// Candidate token sequences scored against `prefix_ids`.
    pub candidate_ids: &'a [Vec<u32>],
    /// Optional right-boundary closure token IDs (for example `。`, `，`, `？`, `！`).
    pub closure_ids: &'a [u32],
    /// Non-negative closure weight (`0.0` disables the closure term).
    pub closure_weight: f32,
}

/// Capability-level contract for a reranker scoring backend.
///
/// Implementations may cache the encoded prefix internally; callers must treat scoring as a
/// mutable operation so backends can reuse KV caches or scratch buffers.
pub trait RerankBackend {
    /// Returns which backend implementation is running.
    fn kind(&self) -> RerankBackendKind;

    /// Scores `request.candidate_ids` conditioned on `request.prefix_ids`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on invalid token sequences or backend runtime failure.
    fn score_candidates_with_closure(
        &mut self,
        request: &RerankRequest<'_>,
    ) -> Result<Vec<f32>, ComputeError>;

    /// Convenience wrapper that scores candidates without punctuation closure.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] on invalid token sequences or backend runtime failure.
    fn score_candidates(
        &mut self,
        prefix_ids: &[u32],
        candidate_ids: &[Vec<u32>],
    ) -> Result<Vec<f32>, ComputeError> {
        let request = RerankRequest {
            prefix_ids,
            candidate_ids,
            closure_ids: &[],
            closure_weight: 0.0,
        };
        self.score_candidates_with_closure(&request)
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::expect_used)]
mod tests {
    use super::*;

    struct EchoBackend;

    impl RerankBackend for EchoBackend {
        fn kind(&self) -> RerankBackendKind {
            RerankBackendKind::Cpu
        }

        fn score_candidates_with_closure(
            &mut self,
            request: &RerankRequest<'_>,
        ) -> Result<Vec<f32>, ComputeError> {
            Ok(vec![
                request.prefix_ids.len() as f32 + request.closure_weight,
                request.candidate_ids.len() as f32,
            ])
        }
    }

    #[test]
    fn backend_kind_identifiers_are_stable() {
        assert_eq!(RerankBackendKind::Metal.as_str(), "metal");
        assert_eq!(RerankBackendKind::Cpu.as_str(), "cpu");
        assert_eq!(RerankBackendKind::Cpu.to_string(), "cpu");
    }

    #[test]
    fn default_score_candidates_disables_closure() {
        let mut backend = EchoBackend;
        assert_eq!(backend.kind(), RerankBackendKind::Cpu);
        let scores = backend
            .score_candidates(&[1, 2], &[vec![3], vec![4, 5]])
            .expect("score");
        assert_eq!(scores, vec![2.0, 2.0]);
    }
}
