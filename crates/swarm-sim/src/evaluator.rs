use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use swarm_core::{
    intervention::Intervention,
    types::{InterventionEffect, SwarmEvent, SwarmMetrics},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterventionRecord {
    pub step: u64,
    pub intervention: Intervention,
    pub effect: InterventionEffect,
    pub pre_metrics: SwarmMetrics,
    pub post_metrics_5steps: Option<SwarmMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterventionImpact {
    pub intervention_type: String,
    pub step: u64,
    pub delta_fitness_5steps: f64,
    pub delta_diversity_5steps: f64,
    pub net_positive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub total_steps: u64,
    pub final_best_fitness: f64,
    pub coverage_score: f64,
    pub convergence_step: Option<u64>,
    pub diversity_auc: f64,
    pub discovery_count: u32,
    pub intervention_count: u32,
    pub intervention_effectiveness: Vec<InterventionImpact>,
    pub pathology_summary: HashMap<String, u32>,
}

pub struct Evaluator {
    pub metrics_history: Vec<(u64, SwarmMetrics)>,
    pub intervention_log: Vec<InterventionRecord>,
    pub event_log: Vec<SwarmEvent>,
    pub true_optimum: Option<f64>,
}

impl Evaluator {
    pub fn new() -> Self {
        Self {
            metrics_history: Vec::new(),
            intervention_log: Vec::new(),
            event_log: Vec::new(),
            true_optimum: None,
        }
    }

    pub fn with_true_optimum(mut self, optimum: f64) -> Self {
        self.true_optimum = Some(optimum);
        self
    }

    pub fn record_metrics(&mut self, step: u64, metrics: SwarmMetrics) {
        self.metrics_history.push((step, metrics));
    }

    pub fn record_events(&mut self, events: &[SwarmEvent]) {
        self.event_log.extend_from_slice(events);
    }

    pub fn record_intervention(
        &mut self,
        step: u64,
        intervention: Intervention,
        effect: InterventionEffect,
        pre_metrics: SwarmMetrics,
    ) {
        self.intervention_log.push(InterventionRecord {
            step,
            intervention,
            effect,
            pre_metrics,
            post_metrics_5steps: None,
        });
    }

    /// Fill in post-metrics for interventions that occurred 5+ steps ago.
    pub fn update_post_metrics(&mut self) {
        let history = &self.metrics_history;
        for record in &mut self.intervention_log {
            if record.post_metrics_5steps.is_some() {
                continue;
            }
            let target_step = record.step + 5;
            if let Some((_, m)) = history.iter().find(|(s, _)| *s >= target_step) {
                record.post_metrics_5steps = Some(m.clone());
            }
        }
    }

    pub fn evaluate(&mut self) -> EvaluationReport {
        self.update_post_metrics();

        let total_steps = self
            .metrics_history
            .last()
            .map(|(s, _)| *s)
            .unwrap_or(0);

        let final_best_fitness = self
            .metrics_history
            .last()
            .map(|(_, m)| m.best_fitness)
            .unwrap_or(f64::NEG_INFINITY);

        let coverage_score = self
            .metrics_history
            .last()
            .map(|(_, m)| m.coverage_fraction)
            .unwrap_or(0.0);

        // Convergence step: when within 1% of true optimum
        let convergence_step = self.true_optimum.and_then(|opt| {
            self.metrics_history
                .iter()
                .find(|(_, m)| (m.best_fitness - opt).abs() / (opt.abs() + 1e-10) < 0.01)
                .map(|(s, _)| *s)
        });

        // Area under diversity curve (trapezoidal)
        let diversity_auc = if self.metrics_history.len() >= 2 {
            self.metrics_history
                .windows(2)
                .map(|w| {
                    let dt = (w[1].0 - w[0].0) as f64;
                    dt * (w[0].1.diversity + w[1].1.diversity) / 2.0
                })
                .sum()
        } else {
            0.0
        };

        let discovery_count = self
            .event_log
            .iter()
            .filter(|e| {
                matches!(e.event_type, swarm_core::types::SwarmEventType::NewGlobalBest)
            })
            .count() as u32;

        // Compute intervention effectiveness
        let intervention_effectiveness: Vec<InterventionImpact> = self
            .intervention_log
            .iter()
            .map(|record| {
                let delta_fitness = record
                    .post_metrics_5steps
                    .as_ref()
                    .map(|post| post.best_fitness - record.pre_metrics.best_fitness)
                    .unwrap_or(0.0);
                let delta_diversity = record
                    .post_metrics_5steps
                    .as_ref()
                    .map(|post| post.diversity - record.pre_metrics.diversity)
                    .unwrap_or(0.0);
                InterventionImpact {
                    intervention_type: format!("{:?}", std::mem::discriminant(&record.intervention)),
                    step: record.step,
                    delta_fitness_5steps: delta_fitness,
                    delta_diversity_5steps: delta_diversity,
                    net_positive: delta_fitness > 0.0 || delta_diversity > 0.0,
                }
            })
            .collect();

        EvaluationReport {
            total_steps,
            final_best_fitness,
            coverage_score,
            convergence_step,
            diversity_auc,
            discovery_count,
            intervention_count: self.intervention_log.len() as u32,
            intervention_effectiveness,
            pathology_summary: HashMap::new(),
        }
    }
}

impl Default for Evaluator {
    fn default() -> Self {
        Self::new()
    }
}
