//! Backend-agnostic compute traits and shared request/error contracts for Chime inference.

#![forbid(unsafe_code)]

pub mod backend;
pub mod error;

pub use crate::{
    backend::{RerankBackend, RerankBackendKind, RerankRequest},
    error::ComputeError,
};
