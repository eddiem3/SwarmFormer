use thiserror::Error;

#[derive(Debug, Error)]
pub enum SwarmError {
    #[error("Agent not found: {id}")]
    AgentNotFound { id: u32 },

    #[error("Invalid intervention for algorithm {algo}: {reason}")]
    InvalidIntervention { algo: String, reason: String },

    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("Out of bounds: position {pos:?} outside search space")]
    OutOfBounds { pos: Vec<f64> },

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("Mission constraint violated: {0}")]
    ConstraintViolation(String),

    #[error("Algorithm error: {0}")]
    AlgorithmError(String),
}
