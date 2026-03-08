use std::collections::HashMap;
use std::sync::Arc;

use rand::Rng;
use serde::{Deserialize, Serialize};
use swarm_core::{
    error::SwarmError,
    intervention::{AlgorithmType, Intervention},
    traits::SwarmAlgorithm,
    types::{
        AgentState, AgentStatus, InterventionEffect, Position, StepResult, SwarmEvent,
        SwarmEventType, SwarmMetrics,
    },
};
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbcParams {
    pub population_size: u32,
    pub abandonment_limit: u32,
    pub num_onlookers: u32,
}

impl Default for AbcParams {
    fn default() -> Self {
        Self {
            population_size: 20,
            abandonment_limit: 20,
            num_onlookers: 20,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbcState {
    pub params: AbcParams,
    pub best_fitness: f64,
    pub step_count: u64,
    pub num_food_sources: usize,
    pub scout_count: u32,
}

#[derive(Debug, Clone)]
pub struct FoodSource {
    pub position: Position,
    pub fitness: f64,
    pub trial_count: u32,
    pub id: u32,
}

pub struct AbcSwarm {
    agents: Vec<AgentState>,
    food_sources: Vec<FoodSource>,
    params: AbcParams,
    bounds: Vec<(f64, f64)>,
    step_count: u64,
    best_fitness: f64,
    best_position: Position,
    stagnation_steps: u32,
    scout_count: u32,
    state: AbcState,
    forced_scouts: Vec<u32>,
    onlooker_weights: Option<Vec<(u32, f64)>>,
    objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
}

impl AbcSwarm {
    pub fn new(
        params: AbcParams,
        mission: &swarm_mission::MissionState,
        objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
    ) -> Self {
        let mut rng = rand::thread_rng();
        let n = params.population_size as usize;

        let food_sources: Vec<FoodSource> = (0..n)
            .map(|i| {
                let pos = mission.search_space.random_position(&mut rng);
                let fitness = objective(&pos);
                FoodSource {
                    position: pos,
                    fitness,
                    trial_count: 0,
                    id: i as u32,
                }
            })
            .collect();

        // Build agents from food sources (employed bees)
        let agents: Vec<AgentState> = food_sources
            .iter()
            .map(|fs| AgentState {
                id: fs.id,
                position: fs.position.clone(),
                fitness: fs.fitness,
                status: AgentStatus::Active,
                metadata: HashMap::new(),
            })
            .collect();

        let best_idx = food_sources.iter().enumerate()
            .max_by(|(_, a), (_, b)| a.fitness.partial_cmp(&b.fitness).unwrap())
            .map(|(i, _)| i).unwrap_or(0);
        let best_fitness = food_sources[best_idx].fitness;
        let best_position = food_sources[best_idx].position.clone();

        let state = AbcState {
            params: params.clone(),
            best_fitness,
            step_count: 0,
            num_food_sources: n,
            scout_count: 0,
        };

        AbcSwarm {
            agents,
            food_sources,
            params,
            bounds: mission.search_space.bounds.clone(),
            step_count: 0,
            best_fitness,
            best_position,
            stagnation_steps: 0,
            scout_count: 0,
            state,
            forced_scouts: Vec::new(),
            onlooker_weights: None,
            objective,
        }
    }

    fn employed_bee_phase(&mut self, bounds: &[(f64, f64)], rng: &mut impl Rng) {
        let n = self.food_sources.len();
        for i in 0..n {
            let dims = self.food_sources[i].position.dims();
            let d = rng.gen_range(0..dims);
            let k = {
                let mut k = rng.gen_range(0..n);
                if k == i { k = (k + 1) % n; }
                k
            };
            let phi: f64 = rng.gen_range(-1.0..1.0);
            let mut new_pos = self.food_sources[i].position.clone();
            new_pos.0[d] += phi * (self.food_sources[i].position.0[d] - self.food_sources[k].position.0[d]);

            // Clamp
            if d < bounds.len() {
                new_pos.0[d] = new_pos.0[d].clamp(bounds[d].0, bounds[d].1);
            }

            let new_fitness = (self.objective)(&new_pos);
            if new_fitness > self.food_sources[i].fitness {
                self.food_sources[i].position = new_pos;
                self.food_sources[i].fitness = new_fitness;
                self.food_sources[i].trial_count = 0;
            } else {
                self.food_sources[i].trial_count += 1;
            }
        }
    }

    fn onlooker_bee_phase(&mut self, bounds: &[(f64, f64)], rng: &mut impl Rng) {
        let n = self.food_sources.len();
        let fitness_sum: f64 = self.food_sources.iter().map(|fs| fs.fitness.max(0.0) + 1e-10).sum();

        for _ in 0..self.params.num_onlookers as usize {
            // Select food source by roulette
            let r: f64 = rng.gen::<f64>() * fitness_sum;
            let mut cumulative = 0.0;
            let mut selected = 0;
            for (i, fs) in self.food_sources.iter().enumerate() {
                cumulative += fs.fitness.max(0.0) + 1e-10;
                if cumulative >= r {
                    selected = i;
                    break;
                }
            }

            let dims = self.food_sources[selected].position.dims();
            let d = rng.gen_range(0..dims);
            let k = {
                let mut k = rng.gen_range(0..n);
                if k == selected { k = (k + 1) % n; }
                k
            };
            let phi: f64 = rng.gen_range(-1.0..1.0);
            let mut new_pos = self.food_sources[selected].position.clone();
            new_pos.0[d] += phi * (self.food_sources[selected].position.0[d] - self.food_sources[k].position.0[d]);

            if d < bounds.len() {
                new_pos.0[d] = new_pos.0[d].clamp(bounds[d].0, bounds[d].1);
            }

            let new_fitness = (self.objective)(&new_pos);
            if new_fitness > self.food_sources[selected].fitness {
                self.food_sources[selected].position = new_pos;
                self.food_sources[selected].fitness = new_fitness;
                self.food_sources[selected].trial_count = 0;
            } else {
                self.food_sources[selected].trial_count += 1;
            }
        }
    }

    fn scout_phase(&mut self, bounds: &[(f64, f64)], rng: &mut impl Rng) -> u32 {
        let limit = self.params.abandonment_limit;
        let mut scout_count = 0;
        for fs in &mut self.food_sources {
            let should_scout = fs.trial_count > limit
                || self.forced_scouts.contains(&fs.id);
            if should_scout {
                let coords: Vec<f64> = bounds.iter().map(|(lo, hi)| rng.gen_range(*lo..=*hi)).collect();
                let new_pos = swarm_core::types::Position(coords);
                let new_fitness = (self.objective)(&new_pos);
                fs.position = new_pos;
                fs.fitness = new_fitness;
                fs.trial_count = 0;
                scout_count += 1;
            }
        }
        self.forced_scouts.clear();
        scout_count
    }

    fn sync_agents(&mut self) {
        for (agent, fs) in self.agents.iter_mut().zip(self.food_sources.iter()) {
            agent.position = fs.position.clone();
            agent.fitness = fs.fitness;
        }
    }

    fn sync_state(&mut self) {
        self.state.params = self.params.clone();
        self.state.best_fitness = self.best_fitness;
        self.state.step_count = self.step_count;
        self.state.num_food_sources = self.food_sources.len();
        self.state.scout_count = self.scout_count;
    }
}

impl SwarmAlgorithm for AbcSwarm {
    type AlgoState = AbcState;

    fn name(&self) -> &'static str { "ABC" }
    fn algorithm_type(&self) -> AlgorithmType { AlgorithmType::Abc }

    fn step(&mut self) -> Result<StepResult, SwarmError> {
        let mut rng = rand::thread_rng();
        let bounds = self.bounds.clone();
        self.step_count += 1;
        let mut events = Vec::new();

        self.employed_bee_phase(&bounds, &mut rng);
        self.onlooker_bee_phase(&bounds, &mut rng);
        let scouts = self.scout_phase(&bounds, &mut rng);
        self.scout_count = scouts;

        // Update best
        let prev_best = self.best_fitness;
        for fs in &self.food_sources {
            if fs.fitness > self.best_fitness {
                self.best_fitness = fs.fitness;
                self.best_position = fs.position.clone();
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

        self.sync_agents();
        self.sync_state();
        Ok(StepResult { step: self.step_count, best_fitness_improved: improved, events })
    }

    fn agents(&self) -> &[AgentState] { &self.agents }

    fn metrics(&self) -> SwarmMetrics {
        let n = self.agents.len() as f64;
        let mean_fitness = if n > 0.0 {
            self.agents.iter().map(|a| a.fitness).sum::<f64>() / n
        } else { 0.0 };
        let convergence_radius = {
            let dims = self.agents.first().map(|a| a.position.dims()).unwrap_or(0);
            let mut v = 0.0;
            for d in 0..dims {
                let mean = self.agents.iter().map(|a| a.position.0[d]).sum::<f64>() / n;
                v += self.agents.iter().map(|a| (a.position.0[d] - mean).powi(2)).sum::<f64>() / n;
            }
            v.sqrt()
        };
        let diversity = {
            let n_usize = self.agents.len();
            if n_usize < 2 { 0.0 } else {
                let mut total = 0.0;
                let mut count = 0;
                for i in 0..n_usize {
                    for j in (i + 1)..n_usize {
                        total += self.agents[i].position.distance(&self.agents[j].position);
                        count += 1;
                    }
                }
                if count > 0 { total / count as f64 } else { 0.0 }
            }
        };
        SwarmMetrics {
            step: self.step_count,
            best_fitness: self.best_fitness,
            mean_fitness,
            diversity,
            coverage_fraction: 0.0,
            stagnation_steps: self.stagnation_steps,
            convergence_radius,
            discovery_rate: 0.0,
            active_agents: self.agents.iter().filter(|a| a.status == AgentStatus::Active).count() as u32,
        }
    }

    fn algo_state(&self) -> &AbcState { &self.state }

    fn apply_intervention(&mut self, intervention: &Intervention) -> Result<InterventionEffect, SwarmError> {
        let mut affected = Vec::new();
        let mut param_changes = HashMap::new();

        match intervention {
            Intervention::AbcAdjustAbandonmentThreshold { new_limit } => {
                let old = self.params.abandonment_limit;
                self.params.abandonment_limit = *new_limit;
                param_changes.insert("abandonment_limit".to_string(), serde_json::json!({"old": old, "new": new_limit}));
            }
            Intervention::AbcForceScoutPhase { agent_ids } => {
                for &id in agent_ids {
                    if self.food_sources.iter().any(|fs| fs.id == id) {
                        self.forced_scouts.push(id);
                        affected.push(id);
                    }
                }
            }
            Intervention::AbcReallocateOnlookers { allocation } => {
                self.onlooker_weights = Some(allocation.clone());
                param_changes.insert("onlooker_weights".to_string(), serde_json::to_value(allocation).unwrap_or_default());
            }
            Intervention::ReinitializeAgents { agent_ids, .. } => {
                for &id in agent_ids {
                    if self.food_sources.iter().any(|fs| fs.id == id) {
                        self.forced_scouts.push(id);
                        affected.push(id);
                    }
                }
            }
            other => {
                return Err(SwarmError::InvalidIntervention {
                    algo: "ABC".to_string(),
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
