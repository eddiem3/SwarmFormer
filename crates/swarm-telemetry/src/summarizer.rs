use std::collections::VecDeque;
use swarm_core::{
    traits::DynSwarmAlgorithm,
    types::{AgentState, SwarmEvent, SwarmMetrics},
};
use swarm_mission::MissionState;
use super::{
    pathology::{detect_pathologies, Pathology},
    summary::{AlgorithmSummary, MissionSummary, PerformanceSummary, StateSummary},
};

pub struct StateSummarizer {
    metrics_history: VecDeque<SwarmMetrics>,
    event_log: VecDeque<SwarmEvent>,
    history_depth: usize,
}

impl StateSummarizer {
    pub fn new(history_depth: usize) -> Self {
        Self {
            metrics_history: VecDeque::with_capacity(history_depth),
            event_log: VecDeque::with_capacity(100),
            history_depth,
        }
    }

    pub fn update(&mut self, metrics: SwarmMetrics, events: Vec<SwarmEvent>) {
        if self.metrics_history.len() >= self.history_depth {
            self.metrics_history.pop_front();
        }
        self.metrics_history.push_back(metrics);

        for event in events {
            if self.event_log.len() >= 100 {
                self.event_log.pop_front();
            }
            self.event_log.push_back(event);
        }
    }

    pub fn add_event(&mut self, event: SwarmEvent) {
        if self.event_log.len() >= 100 {
            self.event_log.pop_front();
        }
        self.event_log.push_back(event);
    }

    pub fn detect_pathologies(
        &self,
        agents: &[AgentState],
        mission: &MissionState,
    ) -> Vec<Pathology> {
        detect_pathologies(&self.metrics_history, agents, mission)
    }

    pub fn summarize(
        &self,
        algo: &dyn DynSwarmAlgorithm,
        mission: &MissionState,
    ) -> StateSummary {
        let current_metrics = self
            .metrics_history
            .back()
            .cloned()
            .unwrap_or_default();

        let pathologies = detect_pathologies(&self.metrics_history, algo.agents(), mission);

        let recent_events: Vec<_> = self.event_log.iter().rev().take(10).cloned().collect();

        let trend_best_fitness = self.compute_trend(|m| m.best_fitness);
        let trend_diversity = self.compute_trend(|m| m.diversity);
        let avg_discovery_rate = self
            .metrics_history
            .iter()
            .map(|m| m.discovery_rate)
            .sum::<f64>()
            / self.metrics_history.len().max(1) as f64;

        StateSummary {
            mission: MissionSummary {
                name: mission.name.clone(),
                phase: format!("{:?}", mission.phase),
                elapsed_steps: mission.elapsed_steps,
                max_steps: mission.max_steps,
                progress_fraction: mission.elapsed_steps as f64 / mission.max_steps as f64,
            },
            algorithm: AlgorithmSummary {
                name: algo.name().to_string(),
                algorithm_type: format!("{:?}", algo.algorithm_type()),
                active_agents: algo.agents().iter().filter(|a| {
                    a.status == swarm_core::types::AgentStatus::Active
                }).count() as u32,
                state_snapshot: algo.algo_state_json(),
            },
            performance: PerformanceSummary {
                current_metrics,
                trend_best_fitness,
                trend_diversity,
                avg_discovery_rate,
                metrics_history_len: self.metrics_history.len(),
            },
            pathologies,
            recent_events,
        }
    }

    fn compute_trend(&self, f: impl Fn(&SwarmMetrics) -> f64) -> f64 {
        let window: Vec<f64> = self.metrics_history.iter().rev().take(10).map(&f).collect();
        if window.len() < 2 {
            return 0.0;
        }
        let n = window.len() as f64;
        let (sx, sy, sxx, sxy) = window.iter().enumerate().fold(
            (0.0f64, 0.0f64, 0.0f64, 0.0f64),
            |(sx, sy, sxx, sxy), (i, &y)| {
                let x = i as f64;
                (sx + x, sy + y, sxx + x * x, sxy + x * y)
            },
        );
        (n * sxy - sx * sy) / (n * sxx - sx * sx + 1e-12)
    }

    pub fn coverage_map(
        &self,
        agents: &[AgentState],
        space: &swarm_mission::SearchSpace,
    ) -> swarm_mission::CoverageMap {
        swarm_mission::CoverageMap::build(agents, space)
    }
}
