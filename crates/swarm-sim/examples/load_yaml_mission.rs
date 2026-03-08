//! Load a mission from a YAML file and run PSO on it.
//!
//! Usage:
//!   cargo run --example load_yaml_mission --package swarm-sim -- <path-to-mission.yaml>
//!
//! Examples:
//!   cargo run --example load_yaml_mission --package swarm-sim -- missions/rastrigin_2d.yaml
//!   cargo run --example load_yaml_mission --package swarm-sim -- missions/ackley_5d.yaml
//!   cargo run --example load_yaml_mission --package swarm-sim -- missions/rosenbrock_minimal.yaml

use std::sync::Arc;

use swarm_algorithms::pso::{PsoParams, PsoSwarm};
use swarm_mission::load_mission;
use swarm_safety::SafetyValidator;
use swarm_sim::{
    objectives::{ackley, rastrigin, rosenbrock, sphere},
    runner::SimConfig,
    SimulationRunner,
};
use tracing::info;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().with_env_filter("info").init();

    // ── 1. Parse CLI argument ──────────────────────────────────────────────
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("Usage: load_yaml_mission <mission.yaml>");
        eprintln!("Example: load_yaml_mission missions/rastrigin_2d.yaml");
        std::process::exit(1);
    });

    // ── 2. Load mission from YAML ──────────────────────────────────────────
    let mission = load_mission(&path).unwrap_or_else(|e| {
        eprintln!("Error loading '{}': {}", path, e);
        std::process::exit(1);
    });

    info!(
        name = %mission.name,
        dimensions = mission.search_space.dimensions,
        max_steps = mission.max_steps,
        "Mission loaded"
    );

    // ── 3. Pick objective function based on mission name ───────────────────
    //
    // In a real system you would declare the objective function in code or
    // look it up from a registry by the objective id in the YAML.
    let objective_name = mission
        .objectives
        .first()
        .map(|o| o.id.as_str())
        .unwrap_or("sphere");

    let objective: Arc<dyn Fn(&swarm_core::types::Position) -> f64 + Send + Sync> =
        match objective_name {
            id if id.contains("rastrigin") => Arc::new(|pos| rastrigin(pos)),
            id if id.contains("ackley") => Arc::new(|pos| ackley(pos)),
            id if id.contains("rosenbrock") => Arc::new(|pos| rosenbrock(pos)),
            _ => Arc::new(|pos| sphere(pos)),
        };

    info!(objective = objective_name, "Using objective function");

    // ── 4. Build swarm ─────────────────────────────────────────────────────
    let population_size = mission.constraints.max_agents.min(40);
    let params = PsoParams {
        population_size,
        ..PsoParams::default()
    };

    let mut pso = PsoSwarm::new(population_size, params, &mission, objective);

    // ── 5. Build runner ────────────────────────────────────────────────────
    let constraints = mission.constraints.clone();
    let validator = SafetyValidator::new(constraints);

    let config = SimConfig {
        max_steps: mission.max_steps,
        log_interval: (mission.max_steps / 10).max(1),
        use_llm: false,
        ..SimConfig::default()
    };

    // Pass the known target value (if any) for convergence tracking
    let true_optimum = mission.objectives.first().and_then(|o| o.target_value);
    let mut runner = SimulationRunner::new(config, mission, validator);
    if let Some(opt) = true_optimum {
        runner = runner.with_true_optimum(opt);
    }

    // ── 6. Run ─────────────────────────────────────────────────────────────
    info!("Starting simulation...");
    let report = runner.run(&mut pso).await;

    // ── 7. Print report ────────────────────────────────────────────────────
    println!("\n=== Evaluation Report: {} ===", path);
    println!("Total steps:        {}", report.total_steps);
    println!("Final best fitness: {:.6}", report.final_best_fitness);
    println!("Coverage score:     {:.3}", report.coverage_score);
    println!("Discovery count:    {}", report.discovery_count);
    println!("Diversity AUC:      {:.4}", report.diversity_auc);

    if let Some(step) = report.convergence_step {
        println!("Convergence step:   {step}  (within 1% of known optimum)");
    }
}
