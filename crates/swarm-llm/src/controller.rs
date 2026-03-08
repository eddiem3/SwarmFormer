use serde::{Deserialize, Serialize};
use swarm_core::intervention::Intervention;
use swarm_telemetry::summary::StateSummary;

use super::{
    backend::{LlmBackend, LlmError, LlmPrompt},
    schema::{build_system_prompt, intervention_tool_schema},
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SwarmDiagnosis {
    Healthy,
    Stagnation,
    PrematureConvergence,
    PoorCoverage,
    Looping,
    LocalTrapping,
    MisleadingReinforcement,
    PoorTaskAllocation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmDecision {
    pub reasoning: String,
    pub diagnosis: SwarmDiagnosis,
    pub intervention: Option<Intervention>,
    pub confidence: f64,
    pub monitor_metrics: Vec<String>,
}

pub struct LlmController {
    backend: Box<dyn LlmBackend>,
    tool_schema: serde_json::Value,
}

impl LlmController {
    pub fn new(backend: Box<dyn LlmBackend>) -> Self {
        Self {
            backend,
            tool_schema: intervention_tool_schema(),
        }
    }

    pub async fn decide(&self, summary: &StateSummary) -> Result<LlmDecision, LlmError> {
        let system_prompt = build_system_prompt(
            &summary.algorithm.algorithm_type,
            &summary.mission.name,
            &summary.mission.phase,
            summary.mission.elapsed_steps,
            summary.mission.max_steps,
        );

        let user_message = serde_json::to_string_pretty(summary)
            .unwrap_or_else(|_| "State summary unavailable".to_string());

        let prompt = LlmPrompt {
            system: system_prompt,
            user_message,
            tool_schema: Some(self.tool_schema.clone()),
        };

        let response = self.backend.complete(prompt).await?;

        let tool_input = response.tool_call.ok_or(LlmError::NoToolCall)?;

        let decision = self.parse_decision(&tool_input)?;
        Ok(decision)
    }

    fn parse_decision(&self, tool_input: &serde_json::Value) -> Result<LlmDecision, LlmError> {
        let reasoning = tool_input
            .get("reasoning")
            .and_then(|r| r.as_str())
            .unwrap_or("No reasoning provided")
            .to_string();

        let diagnosis_str = tool_input
            .get("diagnosis")
            .and_then(|d| d.as_str())
            .unwrap_or("healthy");

        let diagnosis = match diagnosis_str {
            "healthy" => SwarmDiagnosis::Healthy,
            "stagnation" => SwarmDiagnosis::Stagnation,
            "premature_convergence" => SwarmDiagnosis::PrematureConvergence,
            "poor_coverage" => SwarmDiagnosis::PoorCoverage,
            "looping" => SwarmDiagnosis::Looping,
            "local_trapping" => SwarmDiagnosis::LocalTrapping,
            "misleading_reinforcement" => SwarmDiagnosis::MisleadingReinforcement,
            "poor_task_allocation" => SwarmDiagnosis::PoorTaskAllocation,
            other => {
                return Err(LlmError::Parse(format!("Unknown diagnosis: {other}")));
            }
        };

        let confidence = tool_input
            .get("confidence")
            .and_then(|c| c.as_f64())
            .unwrap_or(0.5)
            .clamp(0.0, 1.0);

        let monitor_metrics = tool_input
            .get("monitor_metrics")
            .and_then(|m| m.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let intervention = tool_input
            .get("intervention")
            .filter(|v| !v.is_null())
            .and_then(|v| serde_json::from_value::<Intervention>(v.clone()).ok());

        Ok(LlmDecision {
            reasoning,
            diagnosis,
            intervention,
            confidence,
            monitor_metrics,
        })
    }
}
