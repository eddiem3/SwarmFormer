use serde::{Deserialize, Serialize};
use swarm_core::types::{SwarmEvent, SwarmMetrics};
use super::pathology::Pathology;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSummary {
    pub mission: MissionSummary,
    pub algorithm: AlgorithmSummary,
    pub performance: PerformanceSummary,
    pub pathologies: Vec<Pathology>,
    pub recent_events: Vec<SwarmEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionSummary {
    pub name: String,
    pub phase: String,
    pub elapsed_steps: u64,
    pub max_steps: u64,
    pub progress_fraction: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgorithmSummary {
    pub name: String,
    pub algorithm_type: String,
    pub active_agents: u32,
    pub state_snapshot: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceSummary {
    pub current_metrics: SwarmMetrics,
    pub trend_best_fitness: f64,       // slope over last 10 steps
    pub trend_diversity: f64,          // slope over last 10 steps
    pub avg_discovery_rate: f64,
    pub metrics_history_len: usize,
}
