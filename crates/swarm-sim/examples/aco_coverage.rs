//! ACO 2D coverage example — no LLM.

use std::sync::Arc;
use swarm_algorithms::aco::{AcoParams, AcoSwarm};
use swarm_core::traits::DynSwarmAlgorithm;
use swarm_mission::{MissionConstraints, MissionState, SearchSpace};
use swarm_safety::SafetyValidator;
use swarm_sim::{objectives::sphere, runner::SimConfig, SimulationRunner};
use tracing::info;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .init();

    let search_space = SearchSpace::new_2d((-5.0, 5.0), (-5.0, 5.0), 0.5);
    let mission = MissionState::new("Coverage-2D", search_space, 80);

    let constraints = MissionConstraints::default();
    let validator = SafetyValidator::new(constraints);

    let params = AcoParams {
        evaporation_rate: 0.2,
        pheromone_deposit: 0.5,
        alpha: 1.0,
        beta: 2.0,
        population_size: 15,
        step_size: 0.3,
    };

    let mut aco = AcoSwarm::new(
        params,
        &mission,
        Arc::new(|pos| sphere(pos)),
    );

    let config = SimConfig {
        max_steps: 80,
        log_interval: 10,
        use_llm: false,
        ..Default::default()
    };

    let mut runner = SimulationRunner::new(config, mission, validator);

    info!("Starting ACO coverage (2D)...");
    let report = runner.run(&mut aco).await;

    println!("\n=== ACO Coverage Report ===");
    println!("Total steps:       {}", report.total_steps);
    println!("Final best fitness:{:.6}", report.final_best_fitness);
    println!("Coverage score:    {:.3}", report.coverage_score);
    println!("Discovery count:   {}", report.discovery_count);
}
