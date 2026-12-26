//! Error types for the native Apple Metal inference runtime (`clade:RFC-66`, `clade:DES-509`).

use tensa_core::BackendError;
use thiserror::Error;

/// Result alias for `chime-metal`.
pub type Result<T> = std::result::Result<T, MetalError>;

/// Errors returned by `chime-metal`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MetalError {
    /// No Apple Metal GPU device is available on this host.
    #[error("no Metal GPU device available")]
    NoDevice,
    /// Failed to create a Metal runtime object (queue, command buffer, encoder, etc.).
    #[error("Metal object creation failed: {0}")]
    CreationFailed(String),
    /// Failed to allocate a Metal GPU buffer.
    #[error("Metal buffer allocation failed: {0}")]
    Allocation(String),
    /// Failed to load the embedded AOT `.metallib` or compile a compute pipeline.
    #[error("Metal pipeline `{name}` error: {reason}")]
    Pipeline {
        /// Kernel or library name.
        name: String,
        /// Underlying error string.
        reason: String,
    },
    /// Invalid kernel arguments, shape mismatch, or out-of-bounds buffer slice.
    #[error("invalid Metal args in `{kernel}`: {reason}")]
    InvalidArgs {
        /// Kernel or API entry point.
        kernel: &'static str,
        /// Reason for rejection.
        reason: String,
    },
    /// Metal command buffer execution failed or timed out on GPU.
    #[error("Metal execution error: {0}")]
    Execution(String),
    /// Missing or invalid tensor in `.safetensors` or `config.json`.
    #[error("model weight/config error: {0}")]
    Weights(String),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<BackendError> for MetalError {
    fn from(err: BackendError) -> Self {
        match err {
            BackendError::NoDevice => Self::NoDevice,
            BackendError::Allocation(msg) => Self::Allocation(msg),
            BackendError::Pipeline { name, reason } => Self::Pipeline { name, reason },
            BackendError::InvalidArgs { kernel, reason } => Self::InvalidArgs { kernel, reason },
            BackendError::Execution(msg) => Self::Execution(msg),
            BackendError::Io(io) => Self::Io(io),
            BackendError::CreationFailed(msg) => Self::CreationFailed(msg),
        }
    }
}

impl From<tensa_qwen3::Qwen3Error> for MetalError {
    fn from(err: tensa_qwen3::Qwen3Error) -> Self {
        match err {
            tensa_qwen3::Qwen3Error::Backend(b) => Self::from(b),
            tensa_qwen3::Qwen3Error::Weights(msg) => Self::Weights(msg),
            tensa_qwen3::Qwen3Error::Io(io) => Self::Io(io),
        }
    }
}

impl From<tensa_qwen3_asr::AsrError> for MetalError {
    fn from(err: tensa_qwen3_asr::AsrError) -> Self {
        match err {
            tensa_qwen3_asr::AsrError::Backend(b) => Self::from(b),
            tensa_qwen3_asr::AsrError::Qwen3(q) => Self::from(q),
            tensa_qwen3_asr::AsrError::Weights(msg) => Self::Weights(msg),
            tensa_qwen3_asr::AsrError::Io(io) => Self::Io(io),
        }
    }
}
