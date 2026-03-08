use serde::{Deserialize, Serialize};
use swarm_core::types::{AgentState, SearchZone};
use swarm_mission::MissionState;
use swarm_core::types::SwarmMetrics;
use std::collections::VecDeque;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Pathology {
    Stagnation {
        severity: f64,
        steps_without_improvement: u32,
    },
    PrematureConvergence {
        convergence_radius: f64,
        population_fraction_trapped: f64,
    },
    PoorCoverage {
        covered_fraction: f64,
        uncovered_fraction: f64,
    },
    Looping {
        estimated_cycle_length: u32,
        affected_agent_count: u32,
    },
    LocalTrapping {
        trapped_agent_count: u32,
        trap_zone: SearchZone,
    },
    UnbalancedAllocation {
        oversampled_zone: SearchZone,
        oversampled_fraction: f64,
    },
}

pub fn detect_pathologies(
    metrics_history: &VecDeque<SwarmMetrics>,
    agents: &[AgentState],
    mission: &MissionState,
) -> Vec<Pathology> {
    let mut pathologies = Vec::new();

    let Some(latest) = metrics_history.back() else {
        return pathologies;
    };

    // Stagnation: stagnation_steps > 20
    if latest.stagnation_steps > 20 {
        let severity = (latest.stagnation_steps as f64 / 100.0).min(1.0);
        pathologies.push(Pathology::Stagnation {
            severity,
            steps_without_improvement: latest.stagnation_steps,
        });
    }

    // Premature convergence: convergence_radius < 5% of diagonal AND early in search
    let diagonal = mission.search_space.diagonal();
    let convergence_threshold = 0.05 * diagonal;
    let early_phase_threshold = 0.3 * mission.max_steps as f64;
    if latest.convergence_radius < convergence_threshold
        && latest.step < early_phase_threshold as u64
        && latest.step > 10
    {
        let n = agents.len() as f64;
        let trapped = if n > 0.0 {
            agents
                .iter()
                .filter(|a| a.position.distance(&agents[0].position) < convergence_threshold)
                .count() as f64
                / n
        } else {
            0.0
        };
        pathologies.push(Pathology::PrematureConvergence {
            convergence_radius: latest.convergence_radius,
            population_fraction_trapped: trapped,
        });
    }

    // Poor coverage: coverage_fraction < 0.3 after 20% of steps
    let coverage_check_step = 0.2 * mission.max_steps as f64;
    if latest.step > coverage_check_step as u64 && latest.coverage_fraction < 0.3 {
        pathologies.push(Pathology::PoorCoverage {
            covered_fraction: latest.coverage_fraction,
            uncovered_fraction: 1.0 - latest.coverage_fraction,
        });
    }

    // Local trapping: cluster detection — find tight groups well below best fitness
    detect_local_trapping(agents, latest, &mut pathologies);

    pathologies
}

fn detect_local_trapping(
    agents: &[AgentState],
    metrics: &SwarmMetrics,
    pathologies: &mut Vec<Pathology>,
) {
    if agents.len() < 4 {
        return;
    }

    let cluster_radius = metrics.convergence_radius * 0.3;
    if cluster_radius < 1e-10 {
        return;
    }

    let mut visited = vec![false; agents.len()];
    let mut trapped_count = 0u32;
    let mut trap_center_sum: Option<Vec<f64>> = None;

    for i in 0..agents.len() {
        if visited[i] {
            continue;
        }
        let mut cluster = vec![i];
        for j in (i + 1)..agents.len() {
            if !visited[j]
                && agents[i]
                    .position
                    .distance(&agents[j].position)
                    < cluster_radius
            {
                cluster.push(j);
            }
        }
        if cluster.len() >= 3 {
            // Check if cluster fitness is significantly below best
            let cluster_best = cluster
                .iter()
                .map(|&k| agents[k].fitness)
                .fold(f64::NEG_INFINITY, f64::max);
            if cluster_best < metrics.best_fitness * 0.9 {
                for &idx in &cluster {
                    visited[idx] = true;
                }
                trapped_count += cluster.len() as u32;
                // Compute cluster center
                let center_coords: Vec<f64> = (0..agents[cluster[0]].position.dims())
                    .map(|d| {
                        cluster
                            .iter()
                            .map(|&k| agents[k].position.0[d])
                            .sum::<f64>()
                            / cluster.len() as f64
                    })
                    .collect();
                trap_center_sum = Some(center_coords);
            }
        }
    }

    if trapped_count >= 3 {
        if let Some(center) = trap_center_sum {
            pathologies.push(Pathology::LocalTrapping {
                trapped_agent_count: trapped_count,
                trap_zone: swarm_core::types::SearchZone {
                    center: swarm_core::types::Position(center),
                    radius: cluster_radius,
                },
            });
        }
    }
}
