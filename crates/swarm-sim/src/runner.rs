
use serde::{Deserialize, Serialize};
use swarm_core::{
    intervention::Intervention,
    traits::DynSwarmAlgorithm,
    types::{SwarmEvent, SwarmEventType},
};
use swarm_mission::MissionState;
use swarm_telemetry::StateSummarizer;
use swarm_safety::SafetyValidator;
use swarm_llm::LlmController;

use super::evaluator::{EvaluationReport, Evaluator};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimConfig {
    pub max_steps: u64,
    pub llm_intervention_interval: u64,
    pub log_interval: u64,
    pub use_llm: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            max_steps: 100,
            llm_intervention_interval: 10,
            log_interval: 10,
            use_llm: false,
        }
    }
}

pub struct SimulationRunner {
    config: SimConfig,
    mission: MissionState,
    summarizer: StateSummarizer,
    evaluator: Evaluator,
    validator: SafetyValidator,
    llm_controller: Option<LlmController>,
    manual_interventions: Vec<(u64, Intervention)>,
}

impl SimulationRunner {
    pub fn new(
        config: SimConfig,
        mission: MissionState,
        validator: SafetyValidator,
    ) -> Self {
        let summarizer = StateSummarizer::new(50);
        let evaluator = Evaluator::new();
        Self {
            config,
            mission,
            summarizer,
            evaluator,
            validator,
            llm_controller: None,
            manual_interventions: Vec::new(),
        }
    }

    pub fn with_llm(mut self, controller: LlmController) -> Self {
        self.llm_controller = Some(controller);
        self
    }

    pub fn with_true_optimum(mut self, opt: f64) -> Self {
        self.evaluator = self.evaluator.with_true_optimum(opt);
        self
    }

    /// Schedule a manual intervention at a specific step (for testing without LLM).
    pub fn schedule_intervention(&mut self, step: u64, intervention: Intervention) {
        self.manual_interventions.push((step, intervention));
        self.manual_interventions.sort_by_key(|(s, _)| *s);
    }

    pub async fn run(
        &mut self,
        algo: &mut dyn DynSwarmAlgorithm,
    ) -> EvaluationReport {
        for step in 1..=self.config.max_steps {
            // 1. Step the algorithm
            let step_result = match algo.step() {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!("Algorithm step error at step {step}: {e}");
                    break;
                }
            };

            self.mission.elapsed_steps = step;

            // 2. Update summarizer
            let metrics = algo.metrics();
            self.summarizer.update(metrics.clone(), step_result.events.clone());

            // 3. Record in evaluator
            self.evaluator.record_metrics(step, metrics.clone());
            self.evaluator.record_events(&step_result.events);

            // 4. Log progress
            if step % self.config.log_interval == 0 {
                tracing::info!(
                    step = step,
                    best_fitness = metrics.best_fitness,
                    diversity = metrics.diversity,
                    stagnation = metrics.stagnation_steps,
                    coverage = metrics.coverage_fraction,
                    "Swarm metrics"
                );
            }

            // 5. Apply manual interventions
            let pending: Vec<_> = self
                .manual_interventions
                .iter()
                .filter(|(s, _)| *s == step)
                .map(|(_, i)| i.clone())
                .collect();
            for intervention in pending {
                self.apply_intervention(algo, &intervention, step, &metrics).await;
            }

            // 6. LLM intervention
            if self.config.use_llm
                && step % self.config.llm_intervention_interval == 0
            {
                if let Some(ref controller) = self.llm_controller {
                    let summary = self.summarizer.summarize(algo, &self.mission);
                    match controller.decide(&summary).await {
                        Ok(decision) => {
                            tracing::info!(
                                diagnosis = ?decision.diagnosis,
                                confidence = decision.confidence,
                                "LLM decision"
                            );
                            if let Some(intervention) = decision.intervention {
                                self.apply_intervention(algo, &intervention, step, &metrics).await;
                            }
                        }
                        Err(e) => {
                            tracing::warn!("LLM decision error: {e}");
                        }
                    }
                }
            }

            // 7. Check mission complete
            if self.mission.is_complete() {
                break;
            }
        }

        self.evaluator.evaluate()
    }

    async fn apply_intervention(
        &mut self,
        algo: &mut dyn DynSwarmAlgorithm,
        intervention: &Intervention,
        step: u64,
        pre_metrics: &swarm_core::types::SwarmMetrics,
    ) {
        let validation = self.validator.validate(
            intervention,
            algo.algorithm_type(),
            algo.agents(),
            step,
            &self.mission,
        );

        if !validation.valid {
            tracing::warn!(
                reason = ?validation.rejection_reason,
                "Intervention rejected"
            );
            return;
        }

        // Use corrected intervention if available
        let to_apply = validation
            .corrected_intervention
            .as_ref()
            .unwrap_or(intervention);

        match algo.apply_intervention(to_apply) {
            Ok(effect) => {
                self.validator.record(step, to_apply.clone());
                self.evaluator.record_intervention(
                    step,
                    to_apply.clone(),
                    effect.clone(),
                    pre_metrics.clone(),
                );

                let event = SwarmEvent {
                    step,
                    event_type: SwarmEventType::InterventionApplied,
                    agent_id: None,
                    value: None,
                    description: format!("Intervention applied: {}", effect.description),
                };
                self.summarizer.add_event(event.clone());
                self.evaluator.record_events(&[event]);

                tracing::info!(
                    affected = ?effect.affected_agents,
                    "Intervention applied: {}",
                    effect.description
                );
            }
            Err(e) => {
                tracing::error!("Failed to apply intervention: {e}");
            }
        }
    }
}
