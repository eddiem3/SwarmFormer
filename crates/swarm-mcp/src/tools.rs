//! MCP tool implementations for the swarm server.
//!
//! These functions expose the swarm state and intervention interface
//! as MCP tools that can be called by an LLM via the MCP protocol.
//! They are designed to work with the SwarmMcpServer state but are
//! kept as free functions here to avoid the rmcp proc-macro complexity.

use swarm_core::intervention::Intervention;
use swarm_mission::CoverageMap;

/// Result type for MCP tool calls (JSON value).
pub type ToolResult = serde_json::Value;

/// Get the full state summary (mission + algorithm + performance + pathologies).
pub async fn get_full_state_summary(
    swarm: &dyn swarm_core::traits::DynSwarmAlgorithm,
    mission: &swarm_mission::MissionState,
    summarizer: &swarm_telemetry::StateSummarizer,
) -> ToolResult {
    let summary = summarizer.summarize(swarm, mission);
    serde_json::to_value(&summary).unwrap_or_else(|e| {
        serde_json::json!({"error": format!("Serialization error: {e}")})
    })
}

/// Get current swarm metrics.
pub fn get_swarm_metrics(
    swarm: &dyn swarm_core::traits::DynSwarmAlgorithm,
) -> ToolResult {
    let metrics = swarm.metrics();
    serde_json::to_value(&metrics).unwrap_or_else(|e| {
        serde_json::json!({"error": format!("Serialization error: {e}")})
    })
}

/// Get algorithm-specific internal state.
pub fn get_algorithm_state(
    swarm: &dyn swarm_core::traits::DynSwarmAlgorithm,
) -> ToolResult {
    serde_json::json!({
        "name": swarm.name(),
        "algorithm_type": format!("{:?}", swarm.algorithm_type()),
        "state": swarm.algo_state_json()
    })
}

/// Get the current 2D coverage map.
pub fn get_coverage_map(
    swarm: &dyn swarm_core::traits::DynSwarmAlgorithm,
    space: &swarm_mission::SearchSpace,
) -> ToolResult {
    let coverage = CoverageMap::build(swarm.agents(), space);
    serde_json::to_value(&coverage).unwrap_or_else(|e| {
        serde_json::json!({"error": format!("Serialization error: {e}")})
    })
}

/// Preview an intervention without applying it.
pub fn apply_intervention_preview(
    intervention_json: &str,
    swarm: &dyn swarm_core::traits::DynSwarmAlgorithm,
    mission: &swarm_mission::MissionState,
    validator: &swarm_safety::SafetyValidator,
    current_step: u64,
) -> ToolResult {
    let intervention: Intervention = match serde_json::from_str(intervention_json) {
        Ok(i) => i,
        Err(e) => return serde_json::json!({"error": format!("Parse error: {e}")}),
    };

    let result = validator.validate(
        &intervention,
        swarm.algorithm_type(),
        swarm.agents(),
        current_step,
        mission,
    );

    serde_json::to_value(&result).unwrap_or_else(|e| {
        serde_json::json!({"error": format!("Serialization error: {e}")})
    })
}

/// List all intervention types valid for the current algorithm.
pub fn list_allowed_interventions(
    algo_type: swarm_core::intervention::AlgorithmType,
) -> ToolResult {
    use swarm_core::intervention::AlgorithmType;
    let universal = vec![
        "reinitialize_agents", "adjust_exploration_pressure",
        "split_swarm", "redirect_to_zone",
    ];
    let algo_specific: Vec<&str> = match algo_type {
        AlgorithmType::Pso => vec![
            "pso_adjust_inertia",
            "pso_adjust_cognitive_social",
            "pso_reset_personal_bests",
        ],
        AlgorithmType::Aco => vec![
            "aco_accelerate_pheromone_decay",
            "aco_assign_contrarian",
            "aco_reset_pheromone_trail",
        ],
        AlgorithmType::Abc => vec![
            "abc_adjust_abandonment_threshold",
            "abc_force_scout_phase",
            "abc_reallocate_onlookers",
        ],
        AlgorithmType::Fa => vec![
            "fa_adjust_attractiveness",
            "fa_force_diversity",
            "fa_limit_attraction_radius",
        ],
    };

    serde_json::json!({
        "algorithm": format!("{:?}", algo_type),
        "universal_interventions": universal,
        "algorithm_specific_interventions": algo_specific
    })
}
