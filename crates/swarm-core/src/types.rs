use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type AgentId = u32;
pub type Fitness = f64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Position(pub Vec<f64>);

impl Position {
    pub fn distance(&self, other: &Position) -> f64 {
        self.0
            .iter()
            .zip(&other.0)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    pub fn dims(&self) -> usize {
        self.0.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    pub id: AgentId,
    pub position: Position,
    pub fitness: Fitness,
    pub status: AgentStatus,
    pub metadata: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AgentStatus {
    Active,
    Stagnant,
    Scout,
    Converged,
    Abandoned,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SwarmMetrics {
    pub step: u64,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub diversity: f64,
    pub coverage_fraction: f64,
    pub stagnation_steps: u32,
    pub convergence_radius: f64,
    pub discovery_rate: f64,
    pub active_agents: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchZone {
    pub center: Position,
    pub radius: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepResult {
    pub step: u64,
    pub best_fitness_improved: bool,
    pub events: Vec<SwarmEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmEvent {
    pub step: u64,
    pub event_type: SwarmEventType,
    pub agent_id: Option<AgentId>,
    pub value: Option<f64>,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmEventType {
    NewGlobalBest,
    AgentStagnant,
    AgentAbandoned,
    PheromoneReset,
    InterventionApplied,
    ScoutDeployed,
    SwarmSplit,
    AgentReinitialized,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterventionEffect {
    pub applied: bool,
    pub description: String,
    pub affected_agents: Vec<AgentId>,
    pub parameter_changes: HashMap<String, serde_json::Value>,
}
