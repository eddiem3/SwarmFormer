use crate::{
    error::SwarmError,
    intervention::{AlgorithmType, Intervention},
    types::{AgentState, InterventionEffect, StepResult, SwarmMetrics},
};
use serde::{de::DeserializeOwned, Serialize};

/// Typed swarm algorithm trait. Prefer this for concrete algorithm impls.
pub trait SwarmAlgorithm: Send + Sync {
    type AlgoState: Serialize + DeserializeOwned + Send + Sync;

    fn name(&self) -> &'static str;
    fn algorithm_type(&self) -> AlgorithmType;

    fn step(&mut self) -> Result<StepResult, SwarmError>;
    fn agents(&self) -> &[AgentState];
    fn metrics(&self) -> SwarmMetrics;
    fn algo_state(&self) -> &Self::AlgoState;
    fn apply_intervention(
        &mut self,
        intervention: &Intervention,
    ) -> Result<InterventionEffect, SwarmError>;
}

/// Object-safe, type-erased version for runtime polymorphism.
pub trait DynSwarmAlgorithm: Send + Sync {
    fn name(&self) -> &'static str;
    fn algorithm_type(&self) -> AlgorithmType;
    fn step(&mut self) -> Result<StepResult, SwarmError>;
    fn agents(&self) -> &[AgentState];
    fn metrics(&self) -> SwarmMetrics;
    fn algo_state_json(&self) -> serde_json::Value;
    fn apply_intervention(
        &mut self,
        intervention: &Intervention,
    ) -> Result<InterventionEffect, SwarmError>;
}

/// Blanket impl: any SwarmAlgorithm auto-implements DynSwarmAlgorithm.
impl<T> DynSwarmAlgorithm for T
where
    T: SwarmAlgorithm,
{
    fn name(&self) -> &'static str {
        SwarmAlgorithm::name(self)
    }
    fn algorithm_type(&self) -> AlgorithmType {
        SwarmAlgorithm::algorithm_type(self)
    }
    fn step(&mut self) -> Result<StepResult, SwarmError> {
        SwarmAlgorithm::step(self)
    }
    fn agents(&self) -> &[AgentState] {
        SwarmAlgorithm::agents(self)
    }
    fn metrics(&self) -> SwarmMetrics {
        SwarmAlgorithm::metrics(self)
    }
    fn algo_state_json(&self) -> serde_json::Value {
        serde_json::to_value(SwarmAlgorithm::algo_state(self)).unwrap_or_default()
    }
    fn apply_intervention(
        &mut self,
        intervention: &Intervention,
    ) -> Result<InterventionEffect, SwarmError> {
        SwarmAlgorithm::apply_intervention(self, intervention)
    }
}
