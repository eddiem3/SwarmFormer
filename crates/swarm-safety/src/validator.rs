use std::collections::VecDeque;
use swarm_core::{
    intervention::{AlgorithmType, Intervention},
    types::{AgentId, AgentState, AgentStatus, SearchZone},
};
use swarm_mission::{MissionConstraints, MissionState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationResult {
    pub valid: bool,
    pub rejection_reason: Option<String>,
    pub warnings: Vec<String>,
    pub corrected_intervention: Option<Intervention>,
}

impl ValidationResult {
    fn ok() -> Self {
        Self {
            valid: true,
            rejection_reason: None,
            warnings: Vec::new(),
            corrected_intervention: None,
        }
    }

    fn reject(reason: impl Into<String>) -> Self {
        Self {
            valid: false,
            rejection_reason: Some(reason.into()),
            warnings: Vec::new(),
            corrected_intervention: None,
        }
    }
}

pub struct SafetyValidator {
    constraints: MissionConstraints,
    last_intervention_step: u64,
    intervention_count_window: VecDeque<u64>,
}

impl SafetyValidator {
    pub fn new(constraints: MissionConstraints) -> Self {
        Self {
            constraints,
            last_intervention_step: 0,
            intervention_count_window: VecDeque::new(),
        }
    }

    pub fn validate(
        &self,
        intervention: &Intervention,
        algo_type: AlgorithmType,
        agents: &[AgentState],
        current_step: u64,
        mission: &MissionState,
    ) -> ValidationResult {
        let mut result = ValidationResult::ok();

        // 1. Algorithm compatibility
        if let Some(reason) = check_algo_compat(intervention, algo_type) {
            return ValidationResult::reject(reason);
        }

        // 2. Cooldown
        if current_step > 0
            && current_step - self.last_intervention_step
                < self.constraints.intervention_cooldown_steps as u64
        {
            return ValidationResult::reject(format!(
                "Cooldown not elapsed: {} steps since last intervention, need {}",
                current_step - self.last_intervention_step,
                self.constraints.intervention_cooldown_steps
            ));
        }

        // 3. Rate limit
        let recent = self
            .intervention_count_window
            .iter()
            .filter(|&&s| current_step.saturating_sub(100) <= s)
            .count() as u32;
        if recent >= self.constraints.max_interventions_per_100_steps {
            return ValidationResult::reject(format!(
                "Rate limit exceeded: {} interventions in last 100 steps (max {})",
                recent, self.constraints.max_interventions_per_100_steps
            ));
        }

        // 4. Agent existence checks
        if let Some(ids) = extract_agent_ids(intervention) {
            if ids.len() > agents.len() || ids.len() > self.constraints.max_agents as usize {
                return ValidationResult::reject(
                    "agent_ids count exceeds total agents or max_agents limit",
                );
            }
            for &id in &ids {
                match agents.iter().find(|a| a.id == id) {
                    None => {
                        return ValidationResult::reject(format!("Agent {id} not found"));
                    }
                    Some(a) if a.status == AgentStatus::Abandoned => {
                        return ValidationResult::reject(format!(
                            "Agent {id} is Abandoned and cannot be targeted"
                        ));
                    }
                    _ => {}
                }
            }
        }

        // 5 & 6. Zone bounds + parameter clamping (sets corrected_intervention if needed)
        let mut corrected = intervention.clone();
        let mut any_clamped = false;

        // Check zones
        if let Some(zone) = extract_zone(intervention) {
            if let Some(_warn) = check_zone_bounds(zone, mission, &mut result) {
                if !result.valid {
                    return result;
                }
            }
        }

        // Clamp numeric params
        let (clamped, warnings) = clamp_params(corrected.clone(), &self.constraints);
        if !warnings.is_empty() {
            result.warnings.extend(warnings);
            corrected = clamped;
            any_clamped = true;
        }

        // 8. No-fly zones for RedirectToZone
        if let Intervention::RedirectToZone { zone, .. } = intervention {
            for nfz in &mission.constraints.no_fly_zones {
                if zones_overlap(zone, nfz) {
                    return ValidationResult::reject(
                        "RedirectToZone target overlaps a no-fly zone",
                    );
                }
            }
        }

        if any_clamped {
            result.corrected_intervention = Some(corrected);
        }

        result
    }

    pub fn record(&mut self, step: u64, _intervention: Intervention) {
        self.last_intervention_step = step;
        // Keep only last 100-step window
        self.intervention_count_window.push_back(step);
        while self
            .intervention_count_window
            .front()
            .map_or(false, |&s| step.saturating_sub(100) > s)
        {
            self.intervention_count_window.pop_front();
        }
    }
}

fn check_algo_compat(intervention: &Intervention, algo: AlgorithmType) -> Option<String> {
    let mismatch = match intervention {
        Intervention::PsoAdjustInertia { .. }
        | Intervention::PsoAdjustCognitiveSocial { .. }
        | Intervention::PsoResetPersonalBests { .. } => algo != AlgorithmType::Pso,

        Intervention::AcoAcceleratePheromoneDecay { .. }
        | Intervention::AcoAssignContrarian { .. }
        | Intervention::AcoResetPheromoneTrail { .. } => algo != AlgorithmType::Aco,

        Intervention::AbcAdjustAbandonmentThreshold { .. }
        | Intervention::AbcForceScoutPhase { .. }
        | Intervention::AbcReallocateOnlookers { .. } => algo != AlgorithmType::Abc,

        Intervention::FaAdjustAttractiveness { .. }
        | Intervention::FaForceDiversity { .. }
        | Intervention::FaLimitAttractionRadius { .. } => algo != AlgorithmType::Fa,

        _ => false, // Universal interventions always compatible
    };

    if mismatch {
        Some(format!(
            "Intervention {:?} is not compatible with algorithm {:?}",
            std::mem::discriminant(intervention),
            algo
        ))
    } else {
        None
    }
}

fn extract_agent_ids(intervention: &Intervention) -> Option<Vec<AgentId>> {
    match intervention {
        Intervention::ReinitializeAgents { agent_ids, .. }
        | Intervention::RedirectToZone { agent_ids, .. }
        | Intervention::PsoResetPersonalBests { agent_ids }
        | Intervention::AcoAssignContrarian { agent_ids, .. }
        | Intervention::AbcForceScoutPhase { agent_ids }
        | Intervention::SplitSwarm { group_a_ids: agent_ids, .. } => {
            Some(agent_ids.clone())
        }
        Intervention::AbcReallocateOnlookers { allocation } => {
            Some(allocation.iter().map(|(id, _)| *id).collect())
        }
        _ => None,
    }
}

fn extract_zone(intervention: &Intervention) -> Option<&SearchZone> {
    match intervention {
        Intervention::RedirectToZone { zone, .. }
        | Intervention::AcoResetPheromoneTrail { zone }
        | Intervention::SplitSwarm { group_b_focus: zone, .. } => Some(zone),
        Intervention::AcoAssignContrarian { target_zone, .. } => Some(target_zone),
        _ => None,
    }
}

fn check_zone_bounds(
    zone: &SearchZone,
    mission: &MissionState,
    result: &mut ValidationResult,
) -> Option<()> {
    let space = &mission.search_space;
    for (i, (lo, hi)) in space.bounds.iter().enumerate() {
        if i >= zone.center.0.len() {
            break;
        }
        let c = zone.center.0[i];
        if c + zone.radius < *lo || c - zone.radius > *hi {
            result.valid = false;
            result.rejection_reason = Some(format!(
                "Zone is fully outside search space bounds in dimension {i}"
            ));
            return Some(());
        }
        if c - zone.radius < *lo || c + zone.radius > *hi {
            result.warnings.push(format!(
                "Zone partially outside bounds in dimension {i}"
            ));
        }
    }
    None
}

fn clamp_params(
    mut intervention: Intervention,
    constraints: &MissionConstraints,
) -> (Intervention, Vec<String>) {
    let mut warnings = Vec::new();

    let clamp_f64 = |val: f64, key: &str, warnings: &mut Vec<String>| -> f64 {
        if let Some(&(lo, hi)) = constraints.parameter_bounds.get(key) {
            if val < lo || val > hi {
                warnings.push(format!(
                    "Parameter '{key}' clamped from {val:.4} to [{lo:.4}, {hi:.4}]"
                ));
                return val.clamp(lo, hi);
            }
        }
        val
    };

    match &mut intervention {
        Intervention::PsoAdjustInertia { new_weight } => {
            *new_weight = clamp_f64(*new_weight, "inertia_weight", &mut warnings);
        }
        Intervention::PsoAdjustCognitiveSocial {
            cognitive_weight,
            social_weight,
        } => {
            *cognitive_weight = clamp_f64(*cognitive_weight, "cognitive_weight", &mut warnings);
            *social_weight = clamp_f64(*social_weight, "social_weight", &mut warnings);
        }
        Intervention::AcoAcceleratePheromoneDecay { evaporation_factor } => {
            *evaporation_factor =
                clamp_f64(*evaporation_factor, "evaporation_factor", &mut warnings);
        }
        Intervention::FaAdjustAttractiveness { beta_0 } => {
            *beta_0 = clamp_f64(*beta_0, "beta_0", &mut warnings);
        }
        _ => {}
    }

    (intervention, warnings)
}

fn zones_overlap(a: &SearchZone, b: &SearchZone) -> bool {
    let dist = a.center.distance(&b.center);
    dist < a.radius + b.radius
}
