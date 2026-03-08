use std::collections::HashMap;
use std::sync::Arc;

use rand::Rng;
use serde::{Deserialize, Serialize};
use swarm_core::{
    error::SwarmError,
    intervention::{AlgorithmType, ExploreDirection, Intervention},
    traits::SwarmAlgorithm,
    types::{
        AgentState, AgentStatus, InterventionEffect, Position, StepResult, SwarmEvent,
        SwarmEventType, SwarmMetrics,
    },
};
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsoParams {
    pub inertia_weight: f64,
    pub cognitive_weight: f64,
    pub social_weight: f64,
    pub max_velocity: f64,
    pub population_size: u32,
}

impl Default for PsoParams {
    fn default() -> Self {
        Self {
            inertia_weight: 0.7,
            cognitive_weight: 1.5,
            social_weight: 1.5,
            max_velocity: 0.2,
            population_size: 30,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsoState {
    pub params: PsoParams,
    pub global_best_fitness: f64,
    pub global_best_position: Position,
    pub step_count: u64,
}

#[derive(Debug, Clone)]
pub struct PsoParticle {
    pub velocity: Vec<f64>,
    pub personal_best_pos: Position,
    pub personal_best_fitness: f64,
}

pub struct PsoSwarm {
    agents: Vec<AgentState>,
    particles: Vec<PsoParticle>,
    global_best_pos: Position,
    global_best_fitness: f64,
    params: PsoParams,
    bounds: Vec<(f64, f64)>,
    step_count: u64,
    stagnation_steps: u32,
    state: PsoState,
    objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
}

impl PsoSwarm {
    pub fn new(
        population_size: u32,
        params: PsoParams,
        mission: &swarm_mission::MissionState,
        objective: Arc<dyn Fn(&Position) -> f64 + Send + Sync>,
    ) -> Self {
        let mut rng = rand::thread_rng();
        let bounds = &mission.search_space.bounds;

        let mut agents = Vec::new();
        let mut particles = Vec::new();

        for id in 0..population_size {
            let position = mission.search_space.random_position(&mut rng);
            let velocity: Vec<f64> = bounds
                .iter()
                .map(|(lo, hi)| rng.gen_range(-(hi - lo) * 0.1..=(hi - lo) * 0.1))
                .collect();
            let fitness = objective(&position);

            agents.push(AgentState {
                id,
                position: position.clone(),
                fitness,
                status: AgentStatus::Active,
                metadata: HashMap::new(),
            });
            particles.push(PsoParticle {
                personal_best_pos: position,
                personal_best_fitness: fitness,
                velocity,
            });
        }

        let best_idx = agents
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.fitness.partial_cmp(&b.fitness).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);

        let global_best_pos = agents[best_idx].position.clone();
        let global_best_fitness = agents[best_idx].fitness;

        let state = PsoState {
            params: params.clone(),
            global_best_fitness,
            global_best_position: global_best_pos.clone(),
            step_count: 0,
        };

        PsoSwarm {
            agents,
            particles,
            global_best_pos,
            global_best_fitness,
            params,
            bounds: mission.search_space.bounds.clone(),
            step_count: 0,
            stagnation_steps: 0,
            state,
            objective,
        }
    }

    fn update_global_best(&mut self) -> bool {
        let mut improved = false;
        for (_agent, particle) in self.agents.iter().zip(self.particles.iter()) {
            if particle.personal_best_fitness > self.global_best_fitness {
                self.global_best_fitness = particle.personal_best_fitness;
                self.global_best_pos = particle.personal_best_pos.clone();
                improved = true;
            }
        }
        improved
    }

    fn compute_diversity(&self) -> f64 {
        let n = self.agents.len();
        if n < 2 {
            return 0.0;
        }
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

    fn compute_convergence_radius(&self) -> f64 {
        let n = self.agents.len() as f64;
        if n < 2.0 {
            return 0.0;
        }
        let dims = self.agents.first().map(|a| a.position.dims()).unwrap_or(0);
        let mut variance = 0.0;
        for d in 0..dims {
            let mean = self.agents.iter().map(|a| a.position.0[d]).sum::<f64>() / n;
            let var = self
                .agents
                .iter()
                .map(|a| (a.position.0[d] - mean).powi(2))
                .sum::<f64>()
                / n;
            variance += var;
        }
        variance.sqrt()
    }

    fn sync_state(&mut self) {
        self.state.params = self.params.clone();
        self.state.global_best_fitness = self.global_best_fitness;
        self.state.global_best_position = self.global_best_pos.clone();
        self.state.step_count = self.step_count;
    }
}

impl SwarmAlgorithm for PsoSwarm {
    type AlgoState = PsoState;

    fn name(&self) -> &'static str { "PSO" }

    fn algorithm_type(&self) -> AlgorithmType { AlgorithmType::Pso }

    fn step(&mut self) -> Result<StepResult, SwarmError> {
        let mut rng = rand::thread_rng();
        let bounds = &self.bounds;
        let mut events = Vec::new();
        self.step_count += 1;

        let gbest = self.global_best_pos.clone();
        let w = self.params.inertia_weight;
        let c1 = self.params.cognitive_weight;
        let c2 = self.params.social_weight;
        let v_max = self.params.max_velocity;

        for (agent, particle) in self.agents.iter_mut().zip(self.particles.iter_mut()) {
            let dims = agent.position.dims();
            for d in 0..dims {
                let r1: f64 = rng.gen();
                let r2: f64 = rng.gen();
                let cognitive = c1 * r1 * (particle.personal_best_pos.0[d] - agent.position.0[d]);
                let social = c2 * r2 * (gbest.0[d] - agent.position.0[d]);
                particle.velocity[d] = (w * particle.velocity[d] + cognitive + social)
                    .clamp(-v_max, v_max);
                agent.position.0[d] += particle.velocity[d];
            }

            // Clamp to bounds
            for (d, (lo, hi)) in bounds.iter().enumerate() {
                if d < agent.position.0.len() {
                    if agent.position.0[d] < *lo || agent.position.0[d] > *hi {
                        particle.velocity[d] *= -0.5; // bounce
                        agent.position.0[d] = agent.position.0[d].clamp(*lo, *hi);
                    }
                }
            }

            agent.fitness = (self.objective)(&agent.position);

            if agent.fitness > particle.personal_best_fitness {
                particle.personal_best_fitness = agent.fitness;
                particle.personal_best_pos = agent.position.clone();
            }

            let speed: f64 = particle.velocity.iter().map(|v| v.powi(2)).sum::<f64>().sqrt();
            agent.status = if speed < 1e-6 {
                AgentStatus::Stagnant
            } else {
                AgentStatus::Active
            };
        }

        let improved = self.update_global_best();
        if improved {
            self.stagnation_steps = 0;
            events.push(SwarmEvent {
                step: self.step_count,
                event_type: SwarmEventType::NewGlobalBest,
                agent_id: None,
                value: Some(self.global_best_fitness),
                description: format!(
                    "New global best: {:.6} at step {}",
                    self.global_best_fitness, self.step_count
                ),
            });
        } else {
            self.stagnation_steps += 1;
        }

        self.sync_state();
        Ok(StepResult {
            step: self.step_count,
            best_fitness_improved: improved,
            events,
        })
    }

    fn agents(&self) -> &[AgentState] { &self.agents }

    fn metrics(&self) -> SwarmMetrics {
        let n = self.agents.len() as f64;
        let mean_fitness = if n > 0.0 {
            self.agents.iter().map(|a| a.fitness).sum::<f64>() / n
        } else {
            0.0
        };
        SwarmMetrics {
            step: self.step_count,
            best_fitness: self.global_best_fitness,
            mean_fitness,
            diversity: self.compute_diversity(),
            coverage_fraction: 0.0,
            stagnation_steps: self.stagnation_steps,
            convergence_radius: self.compute_convergence_radius(),
            discovery_rate: 0.0,
            active_agents: self.agents.iter().filter(|a| a.status == AgentStatus::Active).count() as u32,
        }
    }

    fn algo_state(&self) -> &PsoState { &self.state }

    fn apply_intervention(
        &mut self,
        intervention: &Intervention,
    ) -> Result<InterventionEffect, SwarmError> {
        let mut affected = Vec::new();
        let mut param_changes = HashMap::new();
        let mut rng = rand::thread_rng();

        match intervention {
            Intervention::PsoAdjustInertia { new_weight } => {
                let old = self.params.inertia_weight;
                self.params.inertia_weight = new_weight.clamp(0.2, 1.0);
                param_changes.insert("inertia_weight".to_string(), serde_json::json!({"old": old, "new": self.params.inertia_weight}));
            }
            Intervention::PsoAdjustCognitiveSocial { cognitive_weight, social_weight } => {
                let old_c = self.params.cognitive_weight;
                let old_s = self.params.social_weight;
                self.params.cognitive_weight = cognitive_weight.clamp(0.0, 3.0);
                self.params.social_weight = social_weight.clamp(0.0, 3.0);
                param_changes.insert("cognitive_weight".to_string(), serde_json::json!({"old": old_c, "new": self.params.cognitive_weight}));
                param_changes.insert("social_weight".to_string(), serde_json::json!({"old": old_s, "new": self.params.social_weight}));
            }
            Intervention::PsoResetPersonalBests { agent_ids } => {
                for &id in agent_ids {
                    if let Some(idx) = self.agents.iter().position(|a| a.id == id) {
                        self.particles[idx].personal_best_pos = self.agents[idx].position.clone();
                        self.particles[idx].personal_best_fitness = self.agents[idx].fitness;
                        affected.push(id);
                    }
                }
            }
            Intervention::ReinitializeAgents { agent_ids, .. } => {
                for &id in agent_ids {
                    if let Some(idx) = self.agents.iter().position(|a| a.id == id) {
                        let new_vel: Vec<f64> = self.particles[idx]
                            .velocity
                            .iter()
                            .map(|_| rng.gen_range(-0.2..0.2))
                            .collect();
                        self.particles[idx].velocity = new_vel;
                        // Reset personal best
                        self.particles[idx].personal_best_fitness = self.agents[idx].fitness;
                        self.particles[idx].personal_best_pos = self.agents[idx].position.clone();
                        affected.push(id);
                    }
                }
            }
            Intervention::AdjustExplorationPressure { delta, direction } => {
                let signed = match direction {
                    ExploreDirection::IncreaseExploration => *delta,
                    ExploreDirection::ReduceExploration => -delta,
                };
                let old = self.params.inertia_weight;
                self.params.inertia_weight = (old + signed).clamp(0.2, 1.0);
                param_changes.insert("inertia_weight".to_string(), serde_json::json!({"old": old, "new": self.params.inertia_weight}));
            }
            Intervention::RedirectToZone { agent_ids, zone } => {
                for &id in agent_ids {
                    if let Some(idx) = self.agents.iter().position(|a| a.id == id) {
                        for (d, &target) in zone.center.0.iter().enumerate() {
                            if d < self.particles[idx].velocity.len() {
                                let nudge = (target - self.agents[idx].position.0[d]) * 0.1;
                                self.particles[idx].velocity[d] += nudge;
                            }
                        }
                        affected.push(id);
                    }
                }
            }
            other => {
                return Err(SwarmError::InvalidIntervention {
                    algo: "PSO".to_string(),
                    reason: format!("Unsupported intervention for PSO: {:?}", std::mem::discriminant(other)),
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
