use swarm_core::types::Position;
use std::f64::consts::PI;

/// Rastrigin function (minimization; negate for maximization).
/// Global minimum: f(0,...,0) = 0
pub fn rastrigin(pos: &Position) -> f64 {
    let n = pos.0.len() as f64;
    let sum: f64 = pos.0.iter().map(|&x| x * x - 10.0 * (2.0 * PI * x).cos()).sum();
    -(10.0 * n + sum) // negated for maximization
}

/// Ackley function (minimization; negate for maximization).
/// Global minimum: f(0,...,0) = 0
pub fn ackley(pos: &Position) -> f64 {
    let n = pos.0.len() as f64;
    let sum_sq: f64 = pos.0.iter().map(|&x| x * x).sum::<f64>() / n;
    let sum_cos: f64 = pos.0.iter().map(|&x| (2.0 * PI * x).cos()).sum::<f64>() / n;
    let val = -20.0 * (-0.2 * sum_sq.sqrt()).exp() - sum_cos.exp() + 20.0 + std::f64::consts::E;
    -val // negated for maximization
}

/// Rosenbrock function (minimization; negate for maximization).
/// Global minimum: f(1,...,1) = 0
pub fn rosenbrock(pos: &Position) -> f64 {
    let val: f64 = pos
        .0
        .windows(2)
        .map(|w| {
            let (x, y) = (w[0], w[1]);
            100.0 * (y - x * x).powi(2) + (1.0 - x).powi(2)
        })
        .sum();
    -val // negated for maximization
}

/// Simple sphere function (minimization; negate for maximization).
/// Global minimum: f(0,...,0) = 0
pub fn sphere(pos: &Position) -> f64 {
    let val: f64 = pos.0.iter().map(|&x| x * x).sum();
    -val // negated for maximization
}

/// Multi-modal Schwefel function (maximization-friendly version).
/// Global maximum at x_i = 418.9829
pub fn schwefel(pos: &Position) -> f64 {
    let n = pos.0.len() as f64;
    let val: f64 = pos.0.iter().map(|&x| x * x.abs().sqrt().sin()).sum();
    418.9829 * n - val
}
