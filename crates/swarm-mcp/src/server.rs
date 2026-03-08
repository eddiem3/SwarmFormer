use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};
use swarm_core::traits::DynSwarmAlgorithm;
use swarm_mission::MissionState;
use swarm_telemetry::StateSummarizer;
use swarm_safety::SafetyValidator;

/// Shared server state for the MCP server.
/// The actual MCP tool handlers are in tools.rs.
pub struct SwarmMcpServer {
    pub swarm: Arc<Mutex<Box<dyn DynSwarmAlgorithm>>>,
    pub mission: Arc<RwLock<MissionState>>,
    pub summarizer: Arc<Mutex<StateSummarizer>>,
    pub validator: Arc<Mutex<SafetyValidator>>,
}

impl SwarmMcpServer {
    pub fn new(
        swarm: Box<dyn DynSwarmAlgorithm>,
        mission: MissionState,
        summarizer: StateSummarizer,
        validator: SafetyValidator,
    ) -> Self {
        Self {
            swarm: Arc::new(Mutex::new(swarm)),
            mission: Arc::new(RwLock::new(mission)),
            summarizer: Arc::new(Mutex::new(summarizer)),
            validator: Arc::new(Mutex::new(validator)),
        }
    }
}
