/// Returns the JSON schema for the `issue_swarm_intervention` tool.
pub fn intervention_tool_schema() -> serde_json::Value {
    serde_json::json!({
        "name": "issue_swarm_intervention",
        "description": "Issue a supervisory intervention to improve swarm search performance. Return null intervention if the swarm is healthy.",
        "input_schema": {
            "type": "object",
            "required": ["reasoning", "diagnosis", "confidence", "monitor_metrics"],
            "properties": {
                "reasoning": {
                    "type": "string",
                    "description": "Brief chain-of-thought: what pathology was detected and why this intervention"
                },
                "diagnosis": {
                    "type": "string",
                    "enum": [
                        "healthy",
                        "stagnation",
                        "premature_convergence",
                        "poor_coverage",
                        "looping",
                        "local_trapping",
                        "misleading_reinforcement",
                        "poor_task_allocation"
                    ]
                },
                "intervention": {
                    "description": "Null if no intervention needed.",
                    "type": ["object", "null"]
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0
                },
                "monitor_metrics": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "diversity",
                            "coverage_fraction",
                            "stagnation_steps",
                            "convergence_radius",
                            "discovery_rate",
                            "best_fitness"
                        ]
                    }
                }
            }
        }
    })
}

/// Build the system prompt for the LLM controller.
pub fn build_system_prompt(
    algorithm: &str,
    mission_name: &str,
    phase: &str,
    elapsed: u64,
    max_steps: u64,
) -> String {
    format!(
        "You are a swarm search supervisor. You observe real-time state of a {algorithm} swarm \
and issue bounded interventions to improve search performance. You must not micro-manage \
agents. Only intervene when a clear pathology is detected. When healthy, return null intervention.\n\
Current mission: {mission_name}, phase: {phase}, step {elapsed}/{max_steps}.\n\n\
Pathologies to detect:\n\
- stagnation: no global best improvement for many steps\n\
- premature_convergence: all agents collapsed to one region early in search\n\
- poor_coverage: large unexplored regions after significant search time\n\
- looping: agents cycling through the same positions\n\
- local_trapping: agents stuck in local optima well below global best\n\
- misleading_reinforcement: (ACO) pheromone concentrated in suboptimal region\n\
- poor_task_allocation: (ABC) onlooker bees poorly distributed\n\n\
Issue the minimum effective intervention. Prefer parameter adjustments over reinitializations."
    )
}
