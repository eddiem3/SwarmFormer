# llm-swarm-search

A Rust framework for **LLM-supervised swarm intelligence search**. An LLM acts as a meta-controller that observes swarm health in real time, diagnoses pathologies (stagnation, premature convergence, poor coverage, local trapping), and issues bounded, safety-validated interventions — without ever flying agents directly.

```
┌─────────────────────────────────────────────────────────────┐
│                        LLM Supervisor                        │
│   Observes metrics → Diagnoses pathologies → Issues commands │
└───────────────────────────┬─────────────────────────────────┘
                            │  Typed, schema-constrained
                            │  Intervention enum
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     Safety Validator                         │
│  Cooldown · Rate limit · Agent existence · Param clamping   │
└───────────────────────────┬─────────────────────────────────┘
                            │  Validated intervention
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Swarm Algorithm                           │
│              PSO  │  ACO  │  ABC  │  FA                     │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **YAML mission files** — define search spaces, objectives, and constraints without recompiling; load with one call
- **4 swarm algorithms** — Particle Swarm Optimization, Ant Colony Optimization, Artificial Bee Colony, Firefly Algorithm
- **18 typed interventions** — universal (reinitialize, redirect, exploration pressure) and algorithm-specific variants
- **8-stage safety validator** — algorithm compatibility, cooldown, rate limiting, agent existence, zone bounds, parameter auto-clamping, count limits, no-fly zone enforcement
- **Pathology detection** — stagnation, premature convergence, poor coverage, local trapping
- **LLM integration** — Anthropic API with forced `tool_use` for schema-guaranteed structured output
- **MCP server** — expose swarm state and interventions to any MCP-compatible LLM client
- **Evaluation framework** — per-step metrics, intervention impact scoring, diversity AUC

---

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [PSO without LLM](#pso-without-llm)
  - [YAML mission file](#yaml-mission-file)
  - [Full LLM Loop](#full-llm-loop)
- [Workspace Structure](#workspace-structure)
- [Usage Guide](#usage-guide)
  - [YAML Mission Files](#yaml-mission-files)
  - [Defining a Mission in Code](#defining-a-mission-in-code)
  - [Choosing an Algorithm](#choosing-an-algorithm)
  - [Running a Simulation](#running-a-simulation)
  - [Manual Interventions](#manual-interventions)
  - [LLM-Supervised Mode](#llm-supervised-mode)
  - [Reading Evaluation Reports](#reading-evaluation-reports)
  - [Custom Objective Functions](#custom-objective-functions)
- [Intervention Reference](#intervention-reference)
- [Safety Validator](#safety-validator)
- [Pathology Detection](#pathology-detection)
- [API Reference](#api-reference)
- [Contributing](#contributing)

---

## Requirements

- **Rust 1.85+** (edition 2024 required by `rmcp`)
- **Cargo** (comes with Rust)
- **Anthropic API key** (only for LLM-supervised mode)

Install Rust via [rustup](https://rustup.rs/):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup update stable
```

---

## Installation

Clone the repository and build the workspace:

```bash
git clone <repo-url> llm-swarm-search
cd llm-swarm-search
cargo build --workspace
```

Run the test suite:

```bash
cargo test --workspace
```

---

## Quick Start

### YAML mission file

Point at any mission YAML and run immediately — no recompile needed:

```bash
cargo run --example load_yaml_mission --package swarm-sim -- missions/rastrigin_2d.yaml
```

```
INFO Mission loaded name=rastrigin-2d dimensions=2 max_steps=200
INFO Using objective function objective="minimize-rastrigin"
INFO Starting simulation...
...
=== Evaluation Report: missions/rastrigin_2d.yaml ===
Total steps:        200
Final best fitness: -0.000000
Discovery count:    40
Convergence step:   119  (within 1% of known optimum)
```

Sample missions are in the `missions/` directory. See [YAML Mission Files](#yaml-mission-files) for the full schema.

---

### PSO without LLM

Run a 50-step PSO on the 2D Rastrigin function with two scheduled manual interventions:

```bash
cargo run --example pso_rastrigin --package swarm-sim
```

Expected output:

```
INFO swarm_sim::runner: Swarm metrics step=5  best_fitness=-1.004 diversity=2.031 stagnation=1
INFO swarm_sim::runner: Swarm metrics step=10 best_fitness=-1.004 diversity=0.721 stagnation=6
INFO swarm_sim::runner: Intervention applied: PsoAdjustInertia
INFO swarm_sim::runner: Swarm metrics step=20 best_fitness=-0.009 diversity=0.519 stagnation=4
...

=== Evaluation Report ===
Total steps:        50
Final best fitness: -0.002655
Interventions:      2

=== Intervention Effectiveness ===
  Step  15: delta_fitness=+0.985732, net_positive=true
  Step  30: delta_fitness=+0.006639, net_positive=true
```

### Full LLM Loop

Run a 100-step PSO supervised by Claude, which diagnoses pathologies and intervenes every 20 steps:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
cargo run --example full_llm_loop --package swarm-sim
```

---

## Workspace Structure

```
llm-swarm-search/
├── Cargo.toml                    # workspace root
├── missions/                     # YAML mission files (no recompile needed)
│   ├── rastrigin_2d.yaml
│   ├── ackley_5d.yaml
│   ├── coverage_with_obstacles.yaml
│   └── rosenbrock_minimal.yaml
└── crates/
    ├── swarm-core/               # types, traits, Intervention enum — no inter-crate deps
    ├── swarm-mission/            # MissionState, SearchSpace, loader.rs (YAML)
    ├── swarm-algorithms/         # PSO, ACO, ABC, FA implementations
    ├── swarm-telemetry/          # StateSummarizer, pathology detection
    ├── swarm-safety/             # SafetyValidator, ValidationResult
    ├── swarm-mcp/                # MCP server tools (rmcp 0.1)
    ├── swarm-llm/                # LlmBackend trait, AnthropicBackend, LlmController
    └── swarm-sim/                # SimulationRunner, Evaluator, objective functions
        └── examples/
            ├── pso_rastrigin.rs
            ├── aco_coverage.rs
            ├── full_llm_loop.rs
            └── load_yaml_mission.rs
```

**Dependency graph** (arrows = "depends on"):

```
swarm-core
    ↑
swarm-mission
    ↑
swarm-algorithms   swarm-telemetry   swarm-safety
         ↑               ↑               ↑
         └───────────────┴───────────────┘
                         ↑
                      swarm-sim  ←  swarm-llm  ←  swarm-mcp
```

---

## Usage Guide

### YAML Mission Files

Missions can be fully described in YAML and loaded at runtime — no recompile required. This is the recommended workflow for system engineers who need to iterate on search parameters quickly.

#### Loading a mission

```rust
use swarm_mission::load_mission;

let mission = load_mission("missions/rastrigin_2d.yaml")?;
// mission is a fully populated MissionState, ready to pass to any algorithm
```

Or from a string:

```rust
use swarm_mission::MissionState;

let yaml = std::fs::read_to_string("mission.yaml")?;
let mission = MissionState::from_yaml_str(&yaml)?;
```

#### Minimal mission file

Only `name`, `max_steps`, and `search_space.bounds` are required:

```yaml
name: my-search
max_steps: 200

search_space:
  bounds:
    - [-5.12, 5.12]   # x
    - [-5.12, 5.12]   # y
```

#### Full schema

```yaml
# ── Required ────────────────────────────────────────────────────────────────
name: search-grid-7          # human-readable label used in logs
max_steps: 500               # simulation ends after this many steps

# ── Search space ─────────────────────────────────────────────────────────────
search_space:
  bounds:
    - [-100.0, 100.0]        # dimension 0: x  (one entry per dimension)
    - [-100.0, 100.0]        # dimension 1: y
  resolution: 5.0            # grid cell size for coverage tracking (default: 1.0)
  known_obstacles:           # optional static obstacles agents treat as impassable
    - center: [20.0, 30.0]
      radius: 15.0

# ── Objectives ───────────────────────────────────────────────────────────────
# Optional. When present, the objective id is used to select the objective
# function in your runner code, and target_value enables convergence tracking.
objectives:
  - id: maximize-signal      # matched by your runner to an Arc<dyn Fn> closure
    kind: maximize           # minimize | maximize | satisfy
    weight: 1.0              # relative weight (default: 1.0)
    target_value: 0.0        # known optimum — enables convergence_step in report

# ── Constraints ──────────────────────────────────────────────────────────────
# All fields are optional. Unset fields use safe built-in defaults.
constraints:
  max_agents: 50                          # default: 100
  intervention_cooldown_steps: 10         # default: 10
  max_interventions_per_100_steps: 5      # default: 5

  # Per-parameter safety bounds used by the validator's auto-clamp stage.
  # Keys must match algorithm parameter names exactly.
  parameter_bounds:
    inertia_weight:   [0.2, 1.0]         # PSO
    cognitive_weight: [0.0, 3.0]         # PSO
    social_weight:    [0.0, 3.0]         # PSO
    evaporation_factor: [0.1, 0.99]      # ACO
    beta_0: [0.0, 2.0]                   # FA

  # Zones where RedirectToZone interventions are hard-rejected.
  no_fly_zones:
    - center: [50.0, 50.0]
      radius: 10.0
```

#### Error messages

Invalid YAML produces clear, actionable errors:

```
Error loading 'missions/bad.yaml': Validation error: search_space.bounds[0]: min (5) must be < max (1)
Error loading 'missions/bad.yaml': Validation error: max_steps must be > 0
Error loading 'missions/bad.yaml': Failed to parse mission YAML: missing field `name`
```

#### Bundled sample missions

| File | Description |
|------|-------------|
| `missions/rastrigin_2d.yaml` | 2D Rastrigin, 200 steps, known optimum at 0 |
| `missions/ackley_5d.yaml` | 5D Ackley, 500 steps, tighter intervention rate |
| `missions/coverage_with_obstacles.yaml` | 200×200m area coverage with obstacles and no-fly zones |
| `missions/rosenbrock_minimal.yaml` | Minimal spec — only required fields |

---

### Defining a Mission in Code

A `MissionState` can also be built directly in code when you need programmatic control:

```rust
use swarm_mission::{MissionConstraints, MissionState, SearchSpace};

// 2D search space, x ∈ [-5.12, 5.12], y ∈ [-5.12, 5.12]
let search_space = SearchSpace::new_nd(vec![(-5.12, 5.12), (-5.12, 5.12)], 0.5);

// Name, search space, max steps
let mission = MissionState::new("my-mission", search_space, 200);
```

For a 2D space specifically:

```rust
let search_space = SearchSpace::new_2d((-10.0, 10.0), (-10.0, 10.0), 1.0);
```

For higher dimensions:

```rust
// 10D Rastrigin
let bounds = vec![(-5.12, 5.12); 10];
let search_space = SearchSpace::new_nd(bounds, 1.0);
```

Customize constraints (cooldown, rate limits, parameter bounds, no-fly zones):

```rust
use std::collections::HashMap;
use swarm_mission::MissionConstraints;
use swarm_core::types::{Position, SearchZone};

let mut constraints = MissionConstraints::default();
constraints.intervention_cooldown_steps = 5;        // minimum steps between interventions
constraints.max_interventions_per_100_steps = 8;    // rate cap
constraints.no_fly_zones = vec![
    SearchZone {
        center: Position(vec![0.0, 0.0]),
        radius: 1.0,
    },
];
```

---

### Choosing an Algorithm

All algorithms take a `MissionState` for initialization (to read bounds) and an objective function `Arc<dyn Fn(&Position) -> f64 + Send + Sync>`. **Objectives should be negated for minimization problems** — the framework maximizes by convention.

#### Particle Swarm Optimization

```rust
use std::sync::Arc;
use swarm_algorithms::pso::{PsoParams, PsoSwarm};
use swarm_sim::objectives::rastrigin;

let params = PsoParams {
    inertia_weight: 0.7,    // w  — velocity persistence [0.2, 1.0]
    cognitive_weight: 1.5,  // c1 — pull toward personal best [0.0, 3.0]
    social_weight: 1.5,     // c2 — pull toward global best [0.0, 3.0]
    max_velocity: 0.2,      // velocity clamp (fraction of search space)
    population_size: 30,
};

let mut pso = PsoSwarm::new(30, params, &mission, Arc::new(|pos| rastrigin(pos)));
```

#### Ant Colony Optimization

```rust
use swarm_algorithms::aco::{AcoParams, AcoSwarm};

let params = AcoParams {
    evaporation_rate: 0.3,   // pheromone decay rate per step [0.0, 1.0]
    pheromone_deposit: 1.0,  // deposit amount per agent per step
    alpha: 1.0,              // pheromone influence weight
    beta: 2.0,               // heuristic influence weight
    population_size: 20,
    step_size: 0.1,          // agent movement per step
};

let mut aco = AcoSwarm::new(params, &mission, Arc::new(|pos| sphere(pos)));
```

#### Artificial Bee Colony

```rust
use swarm_algorithms::abc::{AbcParams, AbcSwarm};

let params = AbcParams {
    population_size: 20,     // number of food sources (= employed bees)
    abandonment_limit: 20,   // trial count before a food source is scouted
    num_onlookers: 20,       // onlooker bees per step
};

let mut abc = AbcSwarm::new(params, &mission, Arc::new(|pos| ackley(pos)));
```

#### Firefly Algorithm

```rust
use swarm_algorithms::fa::{FaParams, FaSwarm};

let params = FaParams {
    population_size: 25,
    beta_0: 1.0,                        // base attractiveness [0.0, 2.0]
    gamma: 1.0,                         // light absorption coefficient
    alpha: 0.2,                         // randomization step size
    min_pairwise_distance: None,        // set Some(d) to enforce diversity
    max_attraction_radius: None,        // set Some(r) to limit attraction range
};

let mut fa = FaSwarm::new(params, &mission, Arc::new(|pos| rosenbrock(pos)));
```

---

### Running a Simulation

```rust
use swarm_safety::SafetyValidator;
use swarm_sim::runner::{SimConfig, SimulationRunner};

let constraints = MissionConstraints::default();
let validator = SafetyValidator::new(constraints);

let config = SimConfig {
    max_steps: 100,
    llm_intervention_interval: 10,  // only used when use_llm = true
    log_interval: 10,               // log metrics every N steps
    use_llm: false,
};

let mut runner = SimulationRunner::new(config, mission, validator);
let report = runner.run(&mut pso).await;

println!("Best fitness: {:.6}", report.final_best_fitness);
println!("Discoveries:  {}", report.discovery_count);
```

---

### Manual Interventions

Schedule interventions at specific steps for testing or tuning without an LLM:

```rust
use swarm_core::intervention::{Intervention, ReinitStrategy};

// Boost exploration at step 20 by increasing inertia weight
runner.schedule_intervention(
    20,
    Intervention::PsoAdjustInertia { new_weight: 0.9 },
);

// Reinitialize stagnant agents at step 40
runner.schedule_intervention(
    40,
    Intervention::ReinitializeAgents {
        agent_ids: vec![0, 1, 2, 3, 4],
        strategy: ReinitStrategy::BoundaryBias,
    },
);

// Redirect agents toward an unexplored region
runner.schedule_intervention(
    60,
    Intervention::RedirectToZone {
        agent_ids: vec![5, 6, 7],
        zone: SearchZone {
            center: Position(vec![4.0, 4.0]),
            radius: 1.0,
        },
    },
);
```

All scheduled interventions pass through the `SafetyValidator` before being applied. Rejected interventions are logged but do not stop the simulation.

---

### LLM-Supervised Mode

```rust
use swarm_llm::{AnthropicBackend, LlmController};

let api_key = std::env::var("ANTHROPIC_API_KEY").expect("ANTHROPIC_API_KEY not set");

let backend = AnthropicBackend::new(api_key)
    .with_model("claude-opus-4-6")  // or claude-sonnet-4-6
    .with_max_tokens(1024);

let controller = LlmController::new(Box::new(backend));

let config = SimConfig {
    max_steps: 200,
    llm_intervention_interval: 20,  // call LLM every 20 steps
    log_interval: 10,
    use_llm: true,
};

let report = SimulationRunner::new(config, mission, validator)
    .with_llm(controller)
    .with_true_optimum(0.0)         // enables convergence_step tracking
    .run(&mut pso)
    .await;
```

The LLM receives a compact JSON summary of the swarm state (metrics, pathologies, recent events) and responds with a structured `LlmDecision` via Anthropic's `tool_use` API. If no pathology is detected the LLM returns a null intervention and the swarm runs unmodified.

The decision structure:

```json
{
  "reasoning": "Stagnation detected for 28 steps with convergence_radius=0.02",
  "diagnosis": "stagnation",
  "intervention": {
    "type": "pso_adjust_inertia",
    "params": { "new_weight": 0.85 }
  },
  "confidence": 0.91,
  "monitor_metrics": ["diversity", "stagnation_steps"]
}
```

#### Custom LLM Backend

Implement `LlmBackend` to use any provider:

```rust
use async_trait::async_trait;
use swarm_llm::{LlmBackend, LlmError, LlmPrompt, LlmResponse, TokenUsage};

struct MyBackend;

#[async_trait]
impl LlmBackend for MyBackend {
    async fn complete(&self, prompt: LlmPrompt) -> Result<LlmResponse, LlmError> {
        // Call your LLM API here
        // Return LlmResponse with tool_call set to the parsed JSON
        todo!()
    }
}

let controller = LlmController::new(Box::new(MyBackend));
```

---

### Reading Evaluation Reports

`SimulationRunner::run()` returns an `EvaluationReport`:

```rust
pub struct EvaluationReport {
    pub total_steps: u64,
    pub final_best_fitness: f64,
    pub coverage_score: f64,           // fraction of grid cells visited
    pub convergence_step: Option<u64>, // step when within 1% of true optimum
    pub diversity_auc: f64,            // area under diversity curve
    pub discovery_count: u32,          // total global best improvements
    pub intervention_count: u32,
    pub intervention_effectiveness: Vec<InterventionImpact>,
    pub pathology_summary: HashMap<String, u32>,
}

pub struct InterventionImpact {
    pub intervention_type: String,
    pub step: u64,
    pub delta_fitness_5steps: f64,     // best_fitness change over 5 steps after
    pub delta_diversity_5steps: f64,
    pub net_positive: bool,
}
```

---

### Custom Objective Functions

Objectives are `Arc<dyn Fn(&Position) -> f64 + Send + Sync>`. The framework **maximizes**, so negate minimization objectives.

Built-in objectives (all in `swarm_sim::objectives`):

| Function | Bounds | Global optimum |
|----------|--------|----------------|
| `rastrigin(pos)` | `[-5.12, 5.12]ⁿ` | `0.0` at origin |
| `ackley(pos)` | `[-32, 32]ⁿ` | `0.0` at origin |
| `rosenbrock(pos)` | `[-2, 2]ⁿ` | `0.0` at `(1,...,1)` |
| `sphere(pos)` | any | `0.0` at origin |
| `schwefel(pos)` | `[-500, 500]ⁿ` | max at `≈418.98` |

Custom example:

```rust
use swarm_core::types::Position;

fn my_objective(pos: &Position) -> f64 {
    // Example: negative sum of squares (sphere, maximized)
    -pos.0.iter().map(|x| x * x).sum::<f64>()
}

let mut pso = PsoSwarm::new(30, params, &mission, Arc::new(my_objective));
```

---

## Intervention Reference

All interventions are variants of the `Intervention` enum in `swarm-core`. They are serialized as JSON with a `"type"` discriminant field.

### Universal (all algorithms)

| Variant | Params | Effect |
|---------|--------|--------|
| `ReinitializeAgents` | `agent_ids`, `strategy` | Scatter selected agents. Strategies: `Random`, `BoundaryBias`, `UncoveredZone`, `Antipodal` |
| `AdjustExplorationPressure` | `delta` ∈ [0,1], `direction` | Increase or reduce exploration globally via inertia/step parameters |
| `SplitSwarm` | `group_a_ids`, `group_b_focus: SearchZone` | Divide swarm, redirect group B toward an unexplored zone |
| `RedirectToZone` | `agent_ids`, `zone: SearchZone` | Nudge selected agents' velocities toward a target zone |

### PSO-specific

| Variant | Params | Valid range | Effect |
|---------|--------|-------------|--------|
| `PsoAdjustInertia` | `new_weight` | [0.2, 1.0] | Set inertia weight `w`; higher = more velocity persistence (exploration) |
| `PsoAdjustCognitiveSocial` | `cognitive_weight`, `social_weight` | [0.0, 3.0] each | Tune balance between individual memory and swarm consensus |
| `PsoResetPersonalBests` | `agent_ids` | — | Reset personal best to current position, freeing particles from stale attractors |

### ACO-specific

| Variant | Params | Valid range | Effect |
|---------|--------|-------------|--------|
| `AcoAcceleratePheromoneDecay` | `evaporation_factor` | [0.1, 0.99] | Override evaporation rate for 20 steps to flush stale trails |
| `AcoAssignContrarian` | `agent_ids`, `target_zone` | — | Flag ants to anti-follow pheromone and move toward a target zone for 20 steps |
| `AcoResetPheromoneTrail` | `zone: SearchZone` | — | Zero out all pheromone within a zone to eliminate misleading trails |

### ABC-specific

| Variant | Params | Effect |
|---------|--------|--------|
| `AbcAdjustAbandonmentThreshold` | `new_limit: u32` | Lower limit → faster scout turnover, higher diversity |
| `AbcForceScoutPhase` | `agent_ids` | Immediately trigger scout phase for selected food sources |
| `AbcReallocateOnlookers` | `allocation: Vec<(AgentId, f64)>` | Set per-food-source onlooker weights |

### FA-specific

| Variant | Params | Valid range | Effect |
|---------|--------|-------------|--------|
| `FaAdjustAttractiveness` | `beta_0` | [0.0, 2.0] | Reduce to weaken clustering (add diversity), increase to strengthen convergence |
| `FaForceDiversity` | `min_pairwise_distance` | — | Enforce minimum separation between all firefly pairs |
| `FaLimitAttractionRadius` | `max_radius` | — | Cap the distance over which fireflies attract each other |

---

## Safety Validator

Every intervention is validated before being applied. The validator runs 8 checks in order:

1. **Algorithm compatibility** — PSO interventions on ACO swarms are hard-rejected.
2. **Cooldown** — Rejects if fewer than `intervention_cooldown_steps` have elapsed since the last intervention.
3. **Rate limit** — Rejects if interventions in the last 100 steps exceed `max_interventions_per_100_steps`.
4. **Agent existence** — All `agent_ids` must exist and not be `Abandoned`.
5. **Zone bounds** — Zone must overlap the search space (hard reject if fully outside; warning if partially outside).
6. **Parameter clamping** — Numeric parameters are auto-clamped to `parameter_bounds`. A `corrected_intervention` is returned with the clamped values and a warning.
7. **Count bounds** — `agent_ids.len()` must not exceed agent count or `max_agents`.
8. **No-fly zones** — `RedirectToZone` target must not overlap any `no_fly_zones`.

`ValidationResult`:

```rust
pub struct ValidationResult {
    pub valid: bool,
    pub rejection_reason: Option<String>,    // set on hard reject
    pub warnings: Vec<String>,               // set on clamping/partial overlap
    pub corrected_intervention: Option<Intervention>, // auto-clamped version
}
```

When `corrected_intervention` is `Some`, the runner applies the corrected version automatically.

---

## Pathology Detection

`StateSummarizer::detect_pathologies()` runs on every LLM decision cycle. Detection rules:

| Pathology | Trigger condition |
|-----------|------------------|
| `Stagnation` | `stagnation_steps > 20`; severity = steps / 100 |
| `PrematureConvergence` | `convergence_radius < 5% of diagonal` AND `step < 30% of max_steps` |
| `PoorCoverage` | `coverage_fraction < 0.30` AND `step > 20% of max_steps` |
| `LocalTrapping` | 3+ agents within tight cluster AND cluster best < 90% of global best |

Detected pathologies are included in the `StateSummary` sent to the LLM and in the `EvaluationReport`.

---

## API Reference

### `swarm-core`

| Type | Description |
|------|-------------|
| `Position(Vec<f64>)` | N-dimensional point with `distance()` and `dims()` |
| `AgentState` | Agent snapshot: id, position, fitness, status, metadata |
| `SwarmMetrics` | Step-level metrics: diversity, coverage, stagnation, convergence radius |
| `Intervention` | Discriminated union of all 18 intervention types |
| `SwarmAlgorithm` | Typed trait for algorithm implementations |
| `DynSwarmAlgorithm` | Object-safe trait for `Box<dyn>` usage |

### `swarm-mission`

| Type | Description |
|------|-------------|
| `MissionState` | Full mission context: search space, constraints, phase, step counter |
| `SearchSpace` | Bounds, resolution, obstacles, `random_position()`, `clamp()`, `diagonal()` |
| `MissionConstraints` | Cooldown, rate limit, parameter bounds, no-fly zones |
| `CoverageMap` | 2D visit-count grid with hot-spot analysis |

### `swarm-algorithms`

| Type | Description |
|------|-------------|
| `PsoSwarm` / `PsoParams` | Particle Swarm with velocity-update physics |
| `AcoSwarm` / `AcoParams` | Ant Colony with ndarray pheromone grid |
| `AbcSwarm` / `AbcParams` | Bee Colony with employed/onlooker/scout phases |
| `FaSwarm` / `FaParams` | Firefly with O(n²) attraction and diversity enforcement |

### `swarm-sim`

| Type | Description |
|------|-------------|
| `SimulationRunner` | Orchestrates step loop, telemetry, safety, LLM calls |
| `SimConfig` | `max_steps`, `llm_intervention_interval`, `log_interval`, `use_llm` |
| `Evaluator` | Records metrics and intervention effects; produces `EvaluationReport` |
| `EvaluationReport` | Final run summary with intervention effectiveness scores |

### `swarm-llm`

| Type | Description |
|------|-------------|
| `LlmBackend` | Async trait: `complete(LlmPrompt) -> LlmResponse` |
| `AnthropicBackend` | Anthropic Messages API, forced `tool_use` for structured output |
| `LlmController` | Wraps backend + schema; calls `decide(&StateSummary) -> LlmDecision` |
| `LlmDecision` | `reasoning`, `diagnosis`, `intervention`, `confidence`, `monitor_metrics` |

### `swarm-safety`

| Type | Description |
|------|-------------|
| `SafetyValidator` | 8-stage validation pipeline |
| `ValidationResult` | `valid`, `rejection_reason`, `warnings`, `corrected_intervention` |

### `swarm-mcp`

| Function | Description |
|----------|-------------|
| `get_full_state_summary()` | Mission + algorithm + performance + pathologies as JSON |
| `get_swarm_metrics()` | Current `SwarmMetrics` as JSON |
| `get_algorithm_state()` | Algorithm-specific internal state as JSON |
| `get_coverage_map()` | 2D visit-count grid |
| `apply_intervention_preview()` | Validate an intervention without applying it |
| `list_allowed_interventions()` | List valid interventions for the current algorithm |

---

## Contributing

### Getting Started

1. **Fork and clone:**

   ```bash
   git clone https://github.com/<your-username>/llm-swarm-search
   cd llm-swarm-search
   ```

2. **Ensure Rust 1.85+ is installed:**

   ```bash
   rustup update stable
   rustc --version  # should be ≥ 1.85.0
   ```

3. **Build the workspace:**

   ```bash
   cargo build --workspace
   ```

4. **Run the tests:**

   ```bash
   cargo test --workspace
   ```

5. **Run an example to confirm everything works:**

   ```bash
   cargo run --example pso_rastrigin --package swarm-sim
   ```

### Project Conventions

**Crate responsibilities are strict.** Before adding a dependency, check the graph:

- `swarm-core` — zero inter-crate dependencies. Only `serde`, `serde_json`, `thiserror`, `uuid`.
- `swarm-mission` — depends only on `swarm-core`.
- `swarm-algorithms` — depends on `swarm-core` and `swarm-mission`.
- Do not introduce cycles.

**`SwarmAlgorithm::step()` takes no `MissionState`.** Algorithms store their search bounds at construction time. This is intentional to avoid a circular dependency between `swarm-core` and `swarm-mission`.

**The framework maximizes.** All built-in objectives return higher values for better solutions. If your objective is a minimization function, negate it: `Arc::new(|pos| -my_cost(pos))`.

**All interventions round-trip through JSON.** The `Intervention` enum uses `#[serde(tag = "type", content = "params")]`. When adding a new variant, verify it serializes and deserializes correctly:

```rust
let iv = Intervention::PsoAdjustInertia { new_weight: 0.8 };
let json = serde_json::to_string(&iv).unwrap();
let back: Intervention = serde_json::from_str(&json).unwrap();
```

### Adding a New Algorithm

1. Create `crates/swarm-algorithms/src/<name>/mod.rs`.
2. Define `<Name>Params`, `<Name>State`, and `<Name>Swarm`.
3. Implement `SwarmAlgorithm` for `<Name>Swarm`:
   - `step()` — store bounds in the struct; don't take `MissionState`.
   - `algo_state()` — return `&<Name>State`; keep it synchronized via a `sync_state()` helper.
   - `apply_intervention()` — handle universal interventions (`ReinitializeAgents`, `AdjustExplorationPressure`, `RedirectToZone`) and return `Err(SwarmError::InvalidIntervention)` for other algorithms' interventions.
4. Add the new algorithm type to `AlgorithmType` in `swarm-core/src/intervention.rs`.
5. Add algorithm-specific `Intervention` variants if needed.
6. Update `SafetyValidator::check_algo_compat()` in `swarm-safety/src/validator.rs`.
7. Expose the module from `swarm-algorithms/src/lib.rs`.
8. Add an example in `crates/swarm-sim/examples/`.

### Adding a New Intervention

1. Add the variant to `Intervention` in `swarm-core/src/intervention.rs`.
2. Handle it in the appropriate algorithm's `apply_intervention()`.
3. Add parameter bounds to `MissionConstraints::default()` if the intervention has numeric params that should be clamped.
4. Add clamping logic in `SafetyValidator::clamp_params()` in `swarm-safety/src/validator.rs`.
5. Update `list_allowed_interventions()` in `swarm-mcp/src/tools.rs`.

### Adding a New Pathology

1. Add a variant to `Pathology` in `swarm-telemetry/src/pathology.rs`.
2. Add detection logic in `detect_pathologies()` — keep it deterministic and based only on `metrics_history` and `agents`.
3. Add the diagnosis string to the `diagnosis` enum in `swarm-llm/src/schema.rs`.
4. Update the system prompt template in `swarm-llm/src/schema.rs` to describe when the LLM should diagnose it.

### Code Style

- **No `unwrap()` in library code.** Use `?`, `map_err`, or return a `SwarmError`.
- **No `println!` in library code.** Use `tracing::info!` / `tracing::warn!`.
- **Prefer `Arc<dyn Fn(...)>` for objective functions** rather than generics, to keep `DynSwarmAlgorithm` object-safe.
- Run `cargo clippy --workspace` before submitting; fix all warnings.
- Run `cargo fmt --all` to format code.

### Running Specific Tests

```bash
# Test a single crate
cargo test --package swarm-safety

# Test with output visible
cargo test --package swarm-core -- --nocapture

# Test a single test function
cargo test --package swarm-telemetry pathology_stagnation
```

### Debugging with Tracing

All log output uses the `tracing` crate. Control verbosity with `RUST_LOG`:

```bash
RUST_LOG=debug cargo run --example pso_rastrigin --package swarm-sim
RUST_LOG=swarm_sim=trace cargo run --example full_llm_loop --package swarm-sim
```

### Development Roadmap

The following phases are planned but not yet implemented:

- **Phase 4** — Benchmark suite: Rastrigin/Ackley/Rosenbrock/Schwefel in 2D/5D/10D; LLM-supervised vs unsupervised comparison runs; structured JSONL logging.
- **Phase 5** — Multi-swarm coordination; adaptive intervention schema; real-robot adapter trait; mission-level retasking; LLM conversation memory.

Good first issues for new contributors:

- Write integration tests for ACO, ABC, and FA (analogous to PSO)
- Add a JSONL structured logging sink to `Evaluator`
- Implement looping detection in `swarm-telemetry/src/pathology.rs` (recurring position clusters in trajectory buffer)
- Add a `schwefel` objective example
- Expose `SwarmMcpServer` as a fully working MCP stdio server using `rmcp`
- Extend `MissionSpec` to include algorithm selection and params so a single YAML file fully specifies a run
- Add a `missions/` JSON Schema file so editors can validate and autocomplete YAML mission files

---

## License

MIT
