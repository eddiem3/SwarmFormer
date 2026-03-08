//! Full LLM-supervised PSO loop using Anthropic API.
//!
//! Requires ANTHROPIC_API_KEY environment variable.
//! Run: cargo run --example full_llm_loop

use std::sync::Arc;
use swarm_algorithms::pso::{PsoParams, PsoSwarm};
use swarm_core::traits::DynSwarmAlgorithm;
use swarm_llm::{AnthropicBackend, LlmController};
use swarm_mission::{MissionConstraints, MissionState, SearchSpace};
use swarm_safety::SafetyValidator;
use swarm_sim::{objectives::rastrigin, runner::SimConfig, SimulationRunner};
use tracing::info;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .init();

    let api_key = std::env::var("ANTHROPIC_API_KEY")
        .expect("ANTHROPIC_API_KEY must be set");

    // Setup search space and mission
    let bounds: Vec<(f64, f64)> = vec![(-5.12, 5.12); 2];
    let search_space = SearchSpace::new_nd(bounds, 0.5);
    let mission = MissionState::new("LLM-PSO-Rastrigin", search_space, 100);

    let constraints = MissionConstraints::default();
    let validator = SafetyValidator::new(constraints);

    // Build PSO swarm
    let params = PsoParams {
        inertia_weight: 0.4,  // low inertia to trigger stagnation faster for demo
        cognitive_weight: 1.5,
        social_weight: 2.0,
        max_velocity: 0.3,
        population_size: 25,
    };

    let mut pso = PsoSwarm::new(
        25,
        params,
        &mission,
        Arc::new(|pos| rastrigin(pos)),
    );

    // Build LLM controller
    let backend = AnthropicBackend::new(api_key)
        .with_model("claude-sonnet-4-6")
        .with_max_tokens(1024);
    let controller = LlmController::new(Box::new(backend));

    let config = SimConfig {
        max_steps: 100,
        llm_intervention_interval: 20,
        log_interval: 10,
        use_llm: true,
    };

    let mut runner = SimulationRunner::new(config, mission, validator)
        .with_llm(controller)
        .with_true_optimum(0.0); // Rastrigin global min is 0

    info!("Starting LLM-supervised PSO on Rastrigin (2D)...");
    let report = runner.run(&mut pso).await;

    println!("\n=== LLM-Supervised Evaluation Report ===");
    println!("Total steps:        {}", report.total_steps);
    println!("Final best fitness: {:.6}", report.final_best_fitness);
    println!("Coverage score:     {:.3}", report.coverage_score);
    println!("Discovery count:    {}", report.discovery_count);
    println!("Interventions:      {}", report.intervention_count);
    println!("Convergence step:   {:?}", report.convergence_step);
    println!("Diversity AUC:      {:.4}", report.diversity_auc);

    if !report.intervention_effectiveness.is_empty() {
        println!("\n=== Intervention Effectiveness ===");
        for impact in &report.intervention_effectiveness {
            let sign = if impact.net_positive { "+" } else { "-" };
            println!(
                "  [{sign}] Step {:3}: delta_fitness={:+.6}, delta_diversity={:+.4}",
                impact.step, impact.delta_fitness_5steps, impact.delta_diversity_5steps
            );
        }
    }
}
