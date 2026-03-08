//! PSO on Rastrigin function — no LLM, manual intervention at step 15.

use std::sync::Arc;
use swarm_algorithms::pso::{PsoParams, PsoSwarm};
use swarm_core::{
    intervention::{Intervention, ReinitStrategy},
    traits::DynSwarmAlgorithm,
};
use swarm_mission::{MissionConstraints, MissionState, SearchSpace};
use swarm_safety::SafetyValidator;
use swarm_sim::{objectives::rastrigin, runner::SimConfig, SimulationRunner};
use tracing::info;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .init();

    let bounds: Vec<(f64, f64)> = vec![(-5.12, 5.12); 2];
    let search_space = SearchSpace::new_nd(bounds, 0.5);
    let mission = MissionState::new("Rastrigin-2D", search_space, 50);

    let constraints = MissionConstraints::default();
    let validator = SafetyValidator::new(constraints.clone());

    let params = PsoParams {
        inertia_weight: 0.5,
        cognitive_weight: 1.5,
        social_weight: 1.5,
        max_velocity: 0.5,
        population_size: 20,
    };

    let mut pso = PsoSwarm::new(
        20,
        params,
        &mission,
        Arc::new(|pos| rastrigin(pos)),
    );

    let mut config = SimConfig::default();
    config.max_steps = 50;
    config.log_interval = 5;
    config.use_llm = false;

    let mut runner = SimulationRunner::new(config, mission, validator);

    // Schedule manual intervention at step 15: reset inertia to boost exploration
    runner.schedule_intervention(
        15,
        Intervention::PsoAdjustInertia { new_weight: 0.9 },
    );

    // Schedule another at step 30: reinitialize worst agents
    runner.schedule_intervention(
        30,
        Intervention::ReinitializeAgents {
            agent_ids: vec![0, 1, 2, 3, 4],
            strategy: ReinitStrategy::Random,
        },
    );

    info!("Starting PSO on Rastrigin (2D)...");
    let report = runner.run(&mut pso).await;

    println!("\n=== Evaluation Report ===");
    println!("Total steps:       {}", report.total_steps);
    println!("Final best fitness:{:.6}", report.final_best_fitness);
    println!("Coverage score:    {:.3}", report.coverage_score);
    println!("Discovery count:   {}", report.discovery_count);
    println!("Interventions:     {}", report.intervention_count);
    println!("Diversity AUC:     {:.4}", report.diversity_auc);

    if !report.intervention_effectiveness.is_empty() {
        println!("\n=== Intervention Effectiveness ===");
        for impact in &report.intervention_effectiveness {
            println!(
                "  Step {:3}: delta_fitness={:+.6}, delta_diversity={:+.4}, net_positive={}",
                impact.step,
                impact.delta_fitness_5steps,
                impact.delta_diversity_5steps,
                impact.net_positive
            );
        }
    }
}
