use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use swarm_core::types::{Position, SearchZone};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionState {
    pub id: Uuid,
    pub name: String,
    pub search_space: SearchSpace,
    pub objectives: Vec<Objective>,
    pub constraints: MissionConstraints,
    pub phase: MissionPhase,
    pub elapsed_steps: u64,
    pub max_steps: u64,
    pub detected_targets: Vec<DetectedTarget>,
}

impl MissionState {
    pub fn new(
        name: impl Into<String>,
        search_space: SearchSpace,
        max_steps: u64,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            name: name.into(),
            search_space,
            objectives: Vec::new(),
            constraints: MissionConstraints::default(),
            phase: MissionPhase::Exploration,
            elapsed_steps: 0,
            max_steps,
            detected_targets: Vec::new(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.elapsed_steps >= self.max_steps || self.phase == MissionPhase::Complete
    }

    pub fn tick(&mut self) {
        self.elapsed_steps += 1;
        if self.elapsed_steps >= self.max_steps {
            self.phase = MissionPhase::Complete;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchSpace {
    pub dimensions: u32,
    pub bounds: Vec<(f64, f64)>,
    pub resolution: f64,
    pub known_obstacles: Vec<SearchZone>,
}

impl SearchSpace {
    pub fn new_2d(x_range: (f64, f64), y_range: (f64, f64), resolution: f64) -> Self {
        Self {
            dimensions: 2,
            bounds: vec![x_range, y_range],
            resolution,
            known_obstacles: Vec::new(),
        }
    }

    pub fn new_nd(bounds: Vec<(f64, f64)>, resolution: f64) -> Self {
        let dims = bounds.len() as u32;
        Self {
            dimensions: dims,
            bounds,
            resolution,
            known_obstacles: Vec::new(),
        }
    }

    /// Diagonal length of the search space (used for convergence radius threshold).
    pub fn diagonal(&self) -> f64 {
        self.bounds
            .iter()
            .map(|(lo, hi)| (hi - lo).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Clamp a position to the bounds of this search space.
    pub fn clamp(&self, pos: &mut Position) {
        for (i, (lo, hi)) in self.bounds.iter().enumerate() {
            if i < pos.0.len() {
                pos.0[i] = pos.0[i].clamp(*lo, *hi);
            }
        }
    }

    /// Check whether a position is within bounds.
    pub fn contains(&self, pos: &Position) -> bool {
        self.bounds.iter().enumerate().all(|(i, (lo, hi))| {
            i < pos.0.len() && pos.0[i] >= *lo && pos.0[i] <= *hi
        })
    }

    /// Sample a random position uniformly within bounds.
    pub fn random_position(&self, rng: &mut impl rand::Rng) -> Position {
        let coords: Vec<f64> = self
            .bounds
            .iter()
            .map(|(lo, hi)| rng.gen_range(*lo..=*hi))
            .collect();
        Position(coords)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Objective {
    pub id: String,
    pub kind: ObjectiveKind,
    pub weight: f64,
    pub target_value: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveKind {
    Minimize,
    Maximize,
    Satisfy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionConstraints {
    pub max_agents: u32,
    pub intervention_cooldown_steps: u32,
    pub max_interventions_per_100_steps: u32,
    pub parameter_bounds: HashMap<String, (f64, f64)>,
    pub no_fly_zones: Vec<SearchZone>,
}

impl Default for MissionConstraints {
    fn default() -> Self {
        let mut parameter_bounds = HashMap::new();
        parameter_bounds.insert("inertia_weight".to_string(), (0.2, 1.0));
        parameter_bounds.insert("cognitive_weight".to_string(), (0.0, 3.0));
        parameter_bounds.insert("social_weight".to_string(), (0.0, 3.0));
        parameter_bounds.insert("evaporation_factor".to_string(), (0.1, 0.99));
        parameter_bounds.insert("beta_0".to_string(), (0.0, 2.0));

        Self {
            max_agents: 100,
            intervention_cooldown_steps: 10,
            max_interventions_per_100_steps: 5,
            parameter_bounds,
            no_fly_zones: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum MissionPhase {
    Exploration,
    Exploitation,
    Verification,
    Complete,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedTarget {
    pub id: String,
    pub position: Position,
    pub confidence: f64,
    pub detected_at_step: u64,
}
