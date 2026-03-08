use std::collections::HashMap;
use std::sync::Arc;

use ndarray::Array2;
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
pub struct AcoParams {
    pub evaporation_rate: f64,
    pub pheromone_deposit: f64,
    pub alpha: f64,
    pub beta: f64,
    pub population_size: u32,
    pub step_size: f64,
}

impl Default for AcoParams {
    fn default() -> Self {
        Self {
            evaporation_rate: 0.3,
            pheromone_deposit: 1.0,
            alpha: 1.0,
            beta: 2.0,
            population_size: 20,
            step_size: 0.1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcoState {
    pub params: AcoParams,
    pub best_fitness: f64,
    pub step_count: u64,
    pub pheromone_max: f64,
    pub pheromone_mean: f64,
}

#[derive(Debug, Clone)]
pub struct AntData {
    pub contrarian: bool,
    pub contrarian_target: Option<SearchZone>,
    pub contrarian_steps_remaining: u32,
}

pub struct AcoSwarm {
    agents: Vec<AgentState>,
    ant_data: Vec<AntData>,
    pheromone: Array2<f64>,
    pheromone_rows: usize,
    pheromone_cols: usize,
    pheromone_resolution: f64,
    x_min: f64,
    y_min: f64,
    bounds: Vec<(f64, f64)>,
    params: AcoParams,
    override_evaporation: Option<(f64, u32)>,
    step_count: u64,
    best_fitness: f64,
    best_position: Position,
    stagnation_steps: u32,
    state: AcoState,
    objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
}

impl AcoSwarm {
    pub fn new(
        params: AcoParams,
        mission: &swarm_mission::MissionState,
        objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
    ) -> Self {
        let mut rng = rand::thread_rng();
        let resolution = mission.search_space.resolution;
        let x_range = mission.search_space.bounds.first().copied().unwrap_or((0.0, 1.0));
        let y_range = mission.search_space.bounds.get(1).copied().unwrap_or((0.0, 1.0));
        let cols = ((x_range.1 - x_range.0) / resolution).ceil() as usize + 1;
        let rows = ((y_range.1 - y_range.0) / resolution).ceil() as usize + 1;

        let pheromone = Array2::from_elem((rows, cols), 0.5f64);

        let population_size = params.population_size;
        let mut agents = Vec::new();
        let mut ant_data = Vec::new();

        for id in 0..population_size {
            let pos = mission.search_space.random_position(&mut rng);
            let fitness = objective(&pos);
            agents.push(AgentState {
                id,
                position: pos,
                fitness,
                status: AgentStatus::Active,
                metadata: HashMap::new(),
            });
            ant_data.push(AntData {
                contrarian: false,
                contrarian_target: None,
                contrarian_steps_remaining: 0,
            });
        }

        let best_idx = agents.iter().enumerate()
            .max_by(|(_, a), (_, b)| a.fitness.partial_cmp(&b.fitness).unwrap())
            .map(|(i, _)| i).unwrap_or(0);
        let best_fitness = agents[best_idx].fitness;
        let best_position = agents[best_idx].position.clone();

        let state = AcoState {
            params: params.clone(),
            best_fitness,
            step_count: 0,
            pheromone_max: 1.0,
            pheromone_mean: 0.5,
        };

        AcoSwarm {
            agents,
            ant_data,
            pheromone,
            pheromone_rows: rows,
            pheromone_cols: cols,
            pheromone_resolution: resolution,
            x_min: x_range.0,
            y_min: y_range.0,
            bounds: mission.search_space.bounds.clone(),
            params,
            override_evaporation: None,
            step_count: 0,
            best_fitness,
            best_position,
            stagnation_steps: 0,
            state,
            objective,
        }
    }

    fn pos_to_cell(&self, pos: &Position) -> (usize, usize) {
        let col = ((pos.0[0] - self.x_min) / self.pheromone_resolution) as usize;
        let row = if pos.0.len() > 1 {
            ((pos.0[1] - self.y_min) / self.pheromone_resolution) as usize
        } else {
            0
        };
        (
            row.min(self.pheromone_rows - 1),
            col.min(self.pheromone_cols - 1),
        )
    }

    fn pheromone_at(&self, pos: &Position) -> f64 {
        let (r, c) = self.pos_to_cell(pos);
        self.pheromone[[r, c]]
    }

    fn deposit_pheromone(&mut self, pos: &Position, amount: f64) {
        let (r, c) = self.pos_to_cell(pos);
        self.pheromone[[r, c]] = (self.pheromone[[r, c]] + amount).min(5.0);
    }

    fn evaporate(&mut self, rate: f64) {
        self.pheromone.mapv_inplace(|v| v * (1.0 - rate));
    }

    fn reset_pheromone_zone(&mut self, zone: &SearchZone) {
        for r in 0..self.pheromone_rows {
            for c in 0..self.pheromone_cols {
                let x = self.x_min + c as f64 * self.pheromone_resolution;
                let y = self.y_min + r as f64 * self.pheromone_resolution;
                let pos = Position(vec![x, y]);
                if pos.distance(&zone.center) <= zone.radius {
                    self.pheromone[[r, c]] = 0.0;
                }
            }
        }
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
        let pheromone_max = self.pheromone.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let pheromone_mean = self.pheromone.iter().sum::<f64>() / self.pheromone.len() as f64;
        self.state.params = self.params.clone();
        self.state.best_fitness = self.best_fitness;
        self.state.step_count = self.step_count;
        self.state.pheromone_max = pheromone_max;
        self.state.pheromone_mean = pheromone_mean;
    }
}

impl SwarmAlgorithm for AcoSwarm {
    type AlgoState = AcoState;

    fn name(&self) -> &'static str { "ACO" }
    fn algorithm_type(&self) -> AlgorithmType { AlgorithmType::Aco }

    fn step(&mut self) -> Result<StepResult, SwarmError> {
        let mut rng = rand::thread_rng();
        let bounds = self.bounds.clone();
        let mut events = Vec::new();
        self.step_count += 1;

        let evap_rate = if let Some((rate, ref mut steps)) = self.override_evaporation {
            if *steps > 0 { *steps -= 1; rate } else { self.params.evaporation_rate }
        } else {
            self.params.evaporation_rate
        };

        self.evaporate(evap_rate);

        let step_size = self.params.step_size;
        let alpha = self.params.alpha;

        // Pre-compute pheromone values to avoid borrow conflict inside the mutable loop
        let pheromone_values: Vec<f64> = self.agents.iter()
            .map(|a| self.pheromone_at(&a.position))
            .collect();

        for ((agent, ant), pheromone_here) in self.agents.iter_mut().zip(self.ant_data.iter()).zip(pheromone_values.iter()) {
            let dims = agent.position.dims();
            let mut new_pos = agent.position.clone();

            if ant.contrarian {
                // Move toward contrarian target (away from pheromone)
                if let Some(ref target) = ant.contrarian_target {
                    for d in 0..dims.min(target.center.0.len()) {
                        let dir = target.center.0[d] - agent.position.0[d];
                        let len = (dir * dir).sqrt().max(1e-10);
                        new_pos.0[d] += (dir / len) * step_size;
                    }
                } else {
                    // Random walk
                    for d in 0..dims {
                        new_pos.0[d] += rng.gen_range(-step_size..step_size);
                    }
                }
            } else {
                // Standard ACO: biased random walk toward high pheromone
                for d in 0..dims {
                    let rand_step: f64 = rng.gen_range(-step_size..step_size);
                    // Bias toward pheromone gradient (simplified)
                    let pheromone_bias = (pheromone_here * alpha - 0.5) * step_size * 0.5;
                    new_pos.0[d] += rand_step + pheromone_bias * rng.gen_range(-1.0..1.0);
                }
            }

            // Clamp to bounds
            for (d, (lo, hi)) in bounds.iter().enumerate() {
                if d < new_pos.0.len() {
                    new_pos.0[d] = new_pos.0[d].clamp(*lo, *hi);
                }
            }

            agent.position = new_pos;
            agent.fitness = (self.objective)(&agent.position);
            agent.status = AgentStatus::Active;
        }

        // Deposit pheromone based on fitness
        let positions_and_fitness: Vec<(Position, f64)> = self.agents
            .iter()
            .map(|a| (a.position.clone(), a.fitness))
            .collect();
        for (pos, fitness) in &positions_and_fitness {
            let deposit = self.params.pheromone_deposit * fitness.max(0.0);
            self.deposit_pheromone(pos, deposit);
        }

        // Update best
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

        // Decrement contrarian counters
        for ant in &mut self.ant_data {
            if ant.contrarian_steps_remaining > 0 {
                ant.contrarian_steps_remaining -= 1;
                if ant.contrarian_steps_remaining == 0 {
                    ant.contrarian = false;
                }
            }
        }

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

    fn algo_state(&self) -> &AcoState { &self.state }

    fn apply_intervention(&mut self, intervention: &Intervention) -> Result<InterventionEffect, SwarmError> {
        let mut affected = Vec::new();
        let mut param_changes = HashMap::new();

        match intervention {
            Intervention::AcoAcceleratePheromoneDecay { evaporation_factor } => {
                let old = self.params.evaporation_rate;
                self.override_evaporation = Some((*evaporation_factor, 20));
                param_changes.insert("evaporation_factor".to_string(), serde_json::json!({"old": old, "new": evaporation_factor}));
            }
            Intervention::AcoAssignContrarian { agent_ids, target_zone } => {
                for &id in agent_ids {
                    if let Some(idx) = self.agents.iter().position(|a| a.id == id) {
                        self.ant_data[idx].contrarian = true;
                        self.ant_data[idx].contrarian_target = Some(target_zone.clone());
                        self.ant_data[idx].contrarian_steps_remaining = 20;
                        affected.push(id);
                    }
                }
            }
            Intervention::AcoResetPheromoneTrail { zone } => {
                self.reset_pheromone_zone(zone);
                param_changes.insert("reset_zone".to_string(), serde_json::to_value(zone).unwrap_or_default());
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
                    algo: "ACO".to_string(),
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
