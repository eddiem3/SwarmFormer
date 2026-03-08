//! YAML mission loading.
//!
//! Converts a human-authored `MissionSpec` YAML file into a runtime `MissionState`.
//! The YAML format is intentionally minimal — no UUIDs, no runtime fields.
//!
//! # Minimal example
//!
//! ```yaml
//! name: my-search
//! max_steps: 200
//! search_space:
//!   bounds:
//!     - [-5.12, 5.12]
//!     - [-5.12, 5.12]
//!   resolution: 0.5
//! ```
//!
//! # Full example
//!
//! ```yaml
//! name: search-grid-7
//! max_steps: 500
//!
//! search_space:
//!   bounds:
//!     - [-100.0, 100.0]
//!     - [-100.0, 100.0]
//!   resolution: 5.0
//!   known_obstacles:
//!     - center: [20.0, 30.0]
//!       radius: 15.0
//!
//! objectives:
//!   - id: maximize-signal
//!     kind: maximize
//!     weight: 1.0
//!     target_value: 0.0
//!
//! constraints:
//!   max_agents: 50
//!   intervention_cooldown_steps: 10
//!   max_interventions_per_100_steps: 5
//!   parameter_bounds:
//!     inertia_weight:   [0.2, 1.0]
//!     cognitive_weight: [0.0, 3.0]
//!     social_weight:    [0.0, 3.0]
//!   no_fly_zones:
//!     - center: [50.0, 50.0]
//!       radius: 10.0
//! ```

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;
use uuid::Uuid;

use swarm_core::types::{Position, SearchZone};

use crate::mission::{
    MissionConstraints, MissionPhase, MissionState, Objective, ObjectiveKind,
    SearchSpace,
};

// ── Error type ────────────────────────────────────────────────────────────────

#[derive(Debug, Error)]
pub enum MissionLoadError {
    #[error("Failed to read mission file '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("Failed to parse mission YAML: {0}")]
    Parse(#[from] serde_yaml::Error),

    #[error("Validation error: {0}")]
    Validation(String),
}

// ── YAML-friendly spec types ──────────────────────────────────────────────────

/// Top-level mission definition as read from a YAML file.
///
/// All fields are what an engineer controls at design time.
/// Runtime state (UUID, elapsed steps, phase, detected targets) is
/// generated automatically when converting to [`MissionState`].
#[derive(Debug, Clone, Deserialize)]
pub struct MissionSpec {
    /// Human-readable mission name. Used in logs and telemetry.
    pub name: String,

    /// Maximum number of steps before the simulation ends.
    pub max_steps: u64,

    /// Description of the search space.
    pub search_space: SearchSpaceSpec,

    /// Optional list of objectives. Defaults to empty (purely metric-driven).
    #[serde(default)]
    pub objectives: Vec<ObjectiveSpec>,

    /// Optional constraint overrides. Unset fields use safe defaults.
    #[serde(default)]
    pub constraints: ConstraintsSpec,
}

impl MissionSpec {
    /// Parse a `MissionSpec` from a YAML string.
    pub fn from_yaml_str(s: &str) -> Result<Self, MissionLoadError> {
        let spec: MissionSpec = serde_yaml::from_str(s)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Load a `MissionSpec` from a YAML file on disk.
    pub fn from_yaml_file(path: impl AsRef<Path>) -> Result<Self, MissionLoadError> {
        let path = path.as_ref();
        let contents = std::fs::read_to_string(path).map_err(|e| MissionLoadError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        Self::from_yaml_str(&contents)
    }

    /// Convert this spec into a runtime [`MissionState`].
    pub fn into_mission(self) -> Result<MissionState, MissionLoadError> {
        let search_space = self.search_space.into_search_space()?;
        let objectives = self
            .objectives
            .into_iter()
            .map(ObjectiveSpec::into_objective)
            .collect();
        let constraints = self.constraints.into_constraints();

        Ok(MissionState {
            id: Uuid::new_v4(),
            name: self.name,
            search_space,
            objectives,
            constraints,
            phase: MissionPhase::Exploration,
            elapsed_steps: 0,
            max_steps: self.max_steps,
            detected_targets: Vec::new(),
        })
    }

    fn validate(&self) -> Result<(), MissionLoadError> {
        if self.name.trim().is_empty() {
            return Err(MissionLoadError::Validation("name must not be empty".into()));
        }
        if self.max_steps == 0 {
            return Err(MissionLoadError::Validation("max_steps must be > 0".into()));
        }
        if self.search_space.bounds.is_empty() {
            return Err(MissionLoadError::Validation(
                "search_space.bounds must have at least one dimension".into(),
            ));
        }
        for (i, b) in self.search_space.bounds.iter().enumerate() {
            if b[0] >= b[1] {
                return Err(MissionLoadError::Validation(format!(
                    "search_space.bounds[{i}]: min ({}) must be < max ({})",
                    b[0], b[1]
                )));
            }
        }
        if self.search_space.resolution <= 0.0 {
            return Err(MissionLoadError::Validation(
                "search_space.resolution must be > 0".into(),
            ));
        }
        if let Some(max_agents) = self.constraints.max_agents {
            if max_agents == 0 {
                return Err(MissionLoadError::Validation(
                    "constraints.max_agents must be > 0".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Convenience: load a file and convert to `MissionState` in one call.
pub fn load_mission(path: impl AsRef<Path>) -> Result<MissionState, MissionLoadError> {
    MissionSpec::from_yaml_file(path)?.into_mission()
}

// ── SearchSpace spec ──────────────────────────────────────────────────────────

/// Search space definition.
///
/// `bounds` is a list of `[min, max]` pairs — one per dimension.
/// `dimensions` is derived automatically from the length of `bounds`.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchSpaceSpec {
    /// One `[min, max]` entry per dimension.
    ///
    /// ```yaml
    /// bounds:
    ///   - [-5.12, 5.12]   # x
    ///   - [-5.12, 5.12]   # y
    /// ```
    pub bounds: Vec<[f64; 2]>,

    /// Grid cell size used by the coverage tracker. Defaults to 1.0.
    #[serde(default = "default_resolution")]
    pub resolution: f64,

    /// Known static obstacles that agents should avoid.
    #[serde(default)]
    pub known_obstacles: Vec<ZoneSpec>,
}

impl SearchSpaceSpec {
    fn into_search_space(self) -> Result<SearchSpace, MissionLoadError> {
        let bounds: Vec<(f64, f64)> = self.bounds.iter().map(|b| (b[0], b[1])).collect();
        let dimensions = bounds.len() as u32;
        let known_obstacles = self
            .known_obstacles
            .into_iter()
            .map(ZoneSpec::into_search_zone)
            .collect::<Result<Vec<_>, _>>()?;

        Ok(SearchSpace {
            dimensions,
            bounds,
            resolution: self.resolution,
            known_obstacles,
        })
    }
}

fn default_resolution() -> f64 {
    1.0
}

// ── Objective spec ────────────────────────────────────────────────────────────

/// A single optimization objective.
#[derive(Debug, Clone, Deserialize)]
pub struct ObjectiveSpec {
    /// Unique identifier for this objective (used in logs).
    pub id: String,

    /// Whether to `minimize`, `maximize`, or `satisfy` this objective.
    pub kind: ObjectiveKindSpec,

    /// Relative weight when combining multiple objectives. Defaults to 1.0.
    #[serde(default = "default_weight")]
    pub weight: f64,

    /// Known optimal value. When set, enables convergence-step tracking in
    /// [`EvaluationReport`](crate::EvaluationReport).
    pub target_value: Option<f64>,
}

impl ObjectiveSpec {
    fn into_objective(self) -> Objective {
        Objective {
            id: self.id,
            kind: match self.kind {
                ObjectiveKindSpec::Minimize => ObjectiveKind::Minimize,
                ObjectiveKindSpec::Maximize => ObjectiveKind::Maximize,
                ObjectiveKindSpec::Satisfy => ObjectiveKind::Satisfy,
            },
            weight: self.weight,
            target_value: self.target_value,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveKindSpec {
    Minimize,
    Maximize,
    Satisfy,
}

fn default_weight() -> f64 {
    1.0
}

// ── Constraints spec ──────────────────────────────────────────────────────────

/// Constraint overrides. Any unset field inherits the safe default.
///
/// ```yaml
/// constraints:
///   max_agents: 50
///   intervention_cooldown_steps: 10
///   max_interventions_per_100_steps: 5
///   parameter_bounds:
///     inertia_weight:   [0.2, 1.0]
///     cognitive_weight: [0.0, 3.0]
///   no_fly_zones:
///     - center: [50.0, 50.0]
///       radius: 10.0
/// ```
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ConstraintsSpec {
    /// Maximum number of active agents. Default: 100.
    pub max_agents: Option<u32>,

    /// Minimum steps that must elapse between LLM interventions. Default: 10.
    pub intervention_cooldown_steps: Option<u32>,

    /// Maximum LLM interventions allowed per 100-step window. Default: 5.
    pub max_interventions_per_100_steps: Option<u32>,

    /// Per-parameter clamping bounds used by the safety validator.
    /// Keys match algorithm parameter names (e.g. `inertia_weight`).
    /// Unset keys fall back to the built-in defaults.
    #[serde(default)]
    pub parameter_bounds: HashMap<String, [f64; 2]>,

    /// Zones where agents must never be directed via `RedirectToZone`.
    #[serde(default)]
    pub no_fly_zones: Vec<ZoneSpec>,
}

impl ConstraintsSpec {
    fn into_constraints(self) -> MissionConstraints {
        let mut base = MissionConstraints::default();

        if let Some(v) = self.max_agents {
            base.max_agents = v;
        }
        if let Some(v) = self.intervention_cooldown_steps {
            base.intervention_cooldown_steps = v;
        }
        if let Some(v) = self.max_interventions_per_100_steps {
            base.max_interventions_per_100_steps = v;
        }
        // Merge parameter bounds — YAML entries override defaults
        for (k, [lo, hi]) in self.parameter_bounds {
            base.parameter_bounds.insert(k, (lo, hi));
        }
        base.no_fly_zones = self
            .no_fly_zones
            .into_iter()
            .filter_map(|z| z.into_search_zone().ok())
            .collect();

        base
    }
}

// ── Zone spec ─────────────────────────────────────────────────────────────────

/// A spherical zone in N-dimensional space.
///
/// ```yaml
/// center: [10.0, 20.0]
/// radius: 5.0
/// ```
#[derive(Debug, Clone, Deserialize)]
pub struct ZoneSpec {
    /// Center coordinates — one value per dimension.
    pub center: Vec<f64>,
    /// Radius of the zone.
    pub radius: f64,
}

impl ZoneSpec {
    fn into_search_zone(self) -> Result<SearchZone, MissionLoadError> {
        if self.center.is_empty() {
            return Err(MissionLoadError::Validation(
                "zone center must have at least one coordinate".into(),
            ));
        }
        if self.radius <= 0.0 {
            return Err(MissionLoadError::Validation(
                "zone radius must be > 0".into(),
            ));
        }
        Ok(SearchZone {
            center: Position(self.center),
            radius: self.radius,
        })
    }
}

// ── Serialisation back to YAML ────────────────────────────────────────────────

impl MissionState {
    /// Serialize this mission to a YAML string (useful for saving/auditing).
    ///
    /// Note: the output includes the auto-generated `id` and runtime fields
    /// (`elapsed_steps`, `phase`, etc.).  To produce a clean spec file,
    /// use [`MissionSpec`] directly.
    pub fn to_yaml_string(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }

    /// Load a `MissionState` from a YAML file.
    ///
    /// This is a convenience wrapper around [`load_mission`].
    pub fn from_yaml_file(path: impl AsRef<Path>) -> Result<Self, MissionLoadError> {
        load_mission(path)
    }

    /// Parse a `MissionState` from a YAML string.
    pub fn from_yaml_str(s: &str) -> Result<Self, MissionLoadError> {
        MissionSpec::from_yaml_str(s)?.into_mission()
    }
}
