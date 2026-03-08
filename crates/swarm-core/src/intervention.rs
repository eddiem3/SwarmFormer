use crate::types::{AgentId, SearchZone};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AlgorithmType {
    Pso,
    Aco,
    Abc,
    Fa,
}

impl std::fmt::Display for AlgorithmType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AlgorithmType::Pso => write!(f, "PSO"),
            AlgorithmType::Aco => write!(f, "ACO"),
            AlgorithmType::Abc => write!(f, "ABC"),
            AlgorithmType::Fa => write!(f, "FA"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "params", rename_all = "snake_case")]
pub enum Intervention {
    // Universal
    ReinitializeAgents {
        agent_ids: Vec<AgentId>,
        strategy: ReinitStrategy,
    },
    AdjustExplorationPressure {
        delta: f64,
        direction: ExploreDirection,
    },
    SplitSwarm {
        group_a_ids: Vec<AgentId>,
        group_b_focus: SearchZone,
    },
    RedirectToZone {
        agent_ids: Vec<AgentId>,
        zone: SearchZone,
    },
    // PSO
    PsoAdjustInertia {
        new_weight: f64,
    },
    PsoAdjustCognitiveSocial {
        cognitive_weight: f64,
        social_weight: f64,
    },
    PsoResetPersonalBests {
        agent_ids: Vec<AgentId>,
    },
    // ACO
    AcoAcceleratePheromoneDecay {
        evaporation_factor: f64,
    },
    AcoAssignContrarian {
        agent_ids: Vec<AgentId>,
        target_zone: SearchZone,
    },
    AcoResetPheromoneTrail {
        zone: SearchZone,
    },
    // ABC
    AbcAdjustAbandonmentThreshold {
        new_limit: u32,
    },
    AbcForceScoutPhase {
        agent_ids: Vec<AgentId>,
    },
    AbcReallocateOnlookers {
        allocation: Vec<(AgentId, f64)>,
    },
    // FA
    FaAdjustAttractiveness {
        beta_0: f64,
    },
    FaForceDiversity {
        min_pairwise_distance: f64,
    },
    FaLimitAttractionRadius {
        max_radius: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReinitStrategy {
    Random,
    BoundaryBias,
    UncoveredZone,
    Antipodal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExploreDirection {
    IncreaseExploration,
    ReduceExploration,
}
