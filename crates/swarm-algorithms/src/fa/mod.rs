use std::collections::HashMap;
use std::sync::Arc;

use rand::Rng;
use serde::{Deserialize, Serialize};
use swarm_core::{
    error::SwarmError,
    intervention::{AlgorithmType, Intervention},
    traits::SwarmAlgorithm,
    types::{
        AgentState, AgentStatus, InterventionEffect, Position, SearchZone, StepResult,
        SwarmEvent, SwarmEventType, SwarmMetrics,
    },
};
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaParams {
    pub population_size: u32,
    pub beta_0: f64,
    pub gamma: f64,
    pub alpha: f64,
    pub min_pairwise_distance: Option<f64>,
    pub max_attraction_radius: Option<f64>,
}

impl Default for FaParams {
    fn default() -> Self {
        Self {
            population_size: 25,
            beta_0: 1.0,
            gamma: 1.0,
            alpha: 0.2,
            min_pairwise_distance: None,
            max_attraction_radius: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaState {
    pub params: FaParams,
    pub best_fitness: f64,
    pub step_count: u64,
}

#[derive(Debug, Clone)]
pub struct FireflyData {
    pub light_intensity: f64,
    pub attraction_zone: Option<SearchZone>,
}

pub struct FaSwarm {
    agents: Vec<AgentState>,
    firefly_data: Vec<FireflyData>,
    params: FaParams,
    bounds: Vec<(f64, f64)>,
    step_count: u64,
    best_fitness: f64,
    best_position: Position,
    stagnation_steps: u32,
    state: FaState,
    objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
}

impl FaSwarm {
    pub fn new(
        params: FaParams,
        mission: &swarm_mission::MissionState,
        objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
    ) -> Self {
        let mut rng = rand::thread_rng();
        let n = params.population_size as usize;

        let mut agents = Vec::with_capacity(n);
        let mut firefly_data = Vec::with_capacity(n);

        for id in 0..n as u32 {
            let pos = mission.search_space.random_position(&mut rng);
            let fitness = objective(&pos);
            agents.push(AgentState {
                id,
                position: pos,
                fitness,
                status: AgentStatus::Active,
                metadata: HashMap::new(),
            });
            firefly_data.push(FireflyData {
                light_intensity: fitness,
                attraction_zone: None,
            });
        }

        let best_idx = agents.iter().enumerate()
            .max_by(|(_, a), (_, b)| a.fitness.partial_cmp(&b.fitness).unwrap())
            .map(|(i, _)| i).unwrap_or(0);
        let best_fitness = agents[best_idx].fitness;
        let best_position = agents[best_idx].position.clone();

        let state = FaState {
            params: params.clone(),
            best_fitness,
            step_count: 0,
        };

        FaSwarm {
            agents,
            firefly_data,
            params,
            bounds: mission.search_space.bounds.clone(),
            step_count: 0,
            best_fitness,
            best_position,
            stagnation_steps: 0,
            state,
            objective,
        }
    }

    fn attractiveness(&self, r_sq: f64) -> f64 {
        self.params.beta_0 * (-self.params.gamma * r_sq).exp()
    }

    fn compute_diversity(&self) -> f64 {
        let n = self.agents.len();
        if n < 2 { return 0.0; }
        let mut total = 0.0;
        let mut count = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                total += self.agents[i].position.distance(&self.agents[j].position);
                count += 1;
            }
        }
        if count > 0 { total / count as f64 } else { 0.0 }
    }

    fn sync_state(&mut self) {
        self.state.params = self.params.clone();
        self.state.best_fitness = self.best_fitness;
        self.state.step_count = self.step_count;
    }
}

impl SwarmAlgorithm for FaSwarm {
    type AlgoState = FaState;

    fn name(&self) -> &'static str { "FA" }
    fn algorithm_type(&self) -> AlgorithmType { AlgorithmType::Fa }

    fn step(&mut self) -> Result<StepResult, SwarmError> {
        let mut rng = rand::thread_rng();
        let bounds = &self.bounds;
        let n = self.agents.len();
        self.step_count += 1;
        let mut events = Vec::new();

        let alpha = self.params.alpha;
        let dims = self.agents.first().map(|a| a.position.dims()).unwrap_or(2);

        // Update light intensities from fitness
        for (agent, ff) in self.agents.iter().zip(self.firefly_data.iter_mut()) {
            ff.light_intensity = agent.fitness;
        }

        // Snapshot positions and intensities before updates
        let positions: Vec<Position> = self.agents.iter().map(|a| a.position.clone()).collect();
        let intensities: Vec<f64> = self.firefly_data.iter().map(|ff| ff.light_intensity).collect();
        let attraction_zones: Vec<Option<SearchZone>> = self.firefly_data.iter().map(|ff| ff.attraction_zone.clone()).collect();

        // Move each firefly toward brighter ones
        for i in 0..n {
            for j in 0..n {
                if i == j { continue; }

                // Check attraction radius
                if let Some(max_r) = self.params.max_attraction_radius {
                    if positions[i].distance(&positions[j]) > max_r { continue; }
                }
                if let Some(ref zone) = attraction_zones[i] {
                    if positions[j].distance(&zone.center) > zone.radius { continue; }
                }

                if intensities[j] > intensities[i] {
                    let r_sq: f64 = (0..dims)
                        .map(|d| (positions[j].0[d] - positions[i].0[d]).powi(2))
                        .sum();
                    let beta = self.attractiveness(r_sq);

                    for d in 0..dims {
                        let epsilon: f64 = rng.gen_range(-0.5..0.5);
                        self.agents[i].position.0[d] += beta * (positions[j].0[d] - positions[i].0[d])
                            + alpha * epsilon;
                    }
                }
            }

            // If no brighter firefly, random walk
            let any_brighter = (0..n).any(|j| j != i && intensities[j] > intensities[i]);
            if !any_brighter {
                for d in 0..dims {
                    let epsilon: f64 = rng.gen_range(-0.5..0.5);
                    self.agents[i].position.0[d] += alpha * epsilon;
                }
            }

            // Clamp to bounds
            for (d, (lo, hi)) in bounds.iter().enumerate() {
                if d < self.agents[i].position.0.len() {
                    self.agents[i].position.0[d] = self.agents[i].position.0[d].clamp(*lo, *hi);
                }
            }

            self.agents[i].fitness = (self.objective)(&self.agents[i].position);
        }

        // Enforce minimum pairwise distance if set
        if let Some(min_dist) = self.params.min_pairwise_distance {
            for i in 0..n {
                for j in (i + 1)..n {
                    let dist = self.agents[i].position.distance(&self.agents[j].position);
                    if dist < min_dist && dist > 1e-12 {
                        // Push apart
                        let scale = (min_dist - dist) / (2.0 * dist);
                        for d in 0..dims {
                            let diff = self.agents[j].position.0[d] - self.agents[i].position.0[d];
                            self.agents[i].position.0[d] -= diff * scale;
                            self.agents[j].position.0[d] += diff * scale;
                        }
                        // Clamp again
                        for (d, (lo, hi)) in bounds.iter().enumerate() {
                            if d < self.agents[i].position.0.len() {
                                self.agents[i].position.0[d] = self.agents[i].position.0[d].clamp(*lo, *hi);
                                self.agents[j].position.0[d] = self.agents[j].position.0[d].clamp(*lo, *hi);
                            }
                        }
                    }
                }
            }
        }

        // Update bests
        let prev_best = self.best_fitness;
        for agent in &self.agents {
            if agent.fitness > self.best_fitness {
                self.best_fitness = agent.fitness;
                self.best_position = agent.position.clone();
            }
        }
        let improved = self.best_fitness > prev_best;
        if improved {
            self.stagnation_steps = 0;
            events.push(SwarmEvent {
                step: self.step_count,
                event_type: SwarmEventType::NewGlobalBest,
                agent_id: None,
                value: Some(self.best_fitness),
                description: format!("New global best: {:.6}", self.best_fitness),
            });
        } else {
            self.stagnation_steps += 1;
        }

        self.sync_state();
        Ok(StepResult { step: self.step_count, best_fitness_improved: improved, events })
    }

    fn agents(&self) -> &[AgentState] { &self.agents }

    fn metrics(&self) -> SwarmMetrics {
        let n = self.agents.len() as f64;
        let mean_fitness = if n > 0.0 { self.agents.iter().map(|a| a.fitness).sum::<f64>() / n } else { 0.0 };
        let convergence_radius = {
            let dims = self.agents.first().map(|a| a.position.dims()).unwrap_or(0);
            let mut v = 0.0;
            for d in 0..dims {
                let mean = self.agents.iter().map(|a| a.position.0[d]).sum::<f64>() / n;
                v += self.agents.iter().map(|a| (a.position.0[d] - mean).powi(2)).sum::<f64>() / n;
            }
            v.sqrt()
        };
        SwarmMetrics {
            step: self.step_count,
            best_fitness: self.best_fitness,
            mean_fitness,
            diversity: self.compute_diversity(),
            coverage_fraction: 0.0,
            stagnation_steps: self.stagnation_steps,
            convergence_radius,
            discovery_rate: 0.0,
            active_agents: self.agents.iter().filter(|a| a.status == AgentStatus::Active).count() as u32,
        }
    }

    fn algo_state(&self) -> &FaState { &self.state }

    fn apply_intervention(&mut self, intervention: &Intervention) -> Result<InterventionEffect, SwarmError> {
        let mut affected = Vec::new();
        let mut param_changes = HashMap::new();

        match intervention {
            Intervention::FaAdjustAttractiveness { beta_0 } => {
                let old = self.params.beta_0;
                self.params.beta_0 = beta_0.clamp(0.0, 2.0);
                param_changes.insert("beta_0".to_string(), serde_json::json!({"old": old, "new": self.params.beta_0}));
            }
            Intervention::FaForceDiversity { min_pairwise_distance } => {
                self.params.min_pairwise_distance = Some(*min_pairwise_distance);
                param_changes.insert("min_pairwise_distance".to_string(), serde_json::json!(min_pairwise_distance));
            }
            Intervention::FaLimitAttractionRadius { max_radius } => {
                self.params.max_attraction_radius = Some(*max_radius);
                param_changes.insert("max_attraction_radius".to_string(), serde_json::json!(max_radius));
            }
            Intervention::ReinitializeAgents { agent_ids, .. } => {
                for &id in agent_ids {
                    if self.agents.iter().any(|a| a.id == id) {
                        affected.push(id);
                    }
                }
            }
            other => {
                return Err(SwarmError::InvalidIntervention {
                    algo: "FA".to_string(),
                    reason: format!("Unsupported: {:?}", std::mem::discriminant(other)),
                });
            }
        }

        self.sync_state();
        Ok(InterventionEffect {
            applied: true,
            description: format!("Applied {:?}", std::mem::discriminant(intervention)),
            affected_agents: affected,
            parameter_changes: param_changes,
        })
    }
}
