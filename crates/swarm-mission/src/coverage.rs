use serde::{Deserialize, Serialize};
use swarm_core::types::{AgentState, Position};
use super::mission::SearchSpace;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageGrid {
    pub cells: Vec<Vec<u32>>,
    pub rows: usize,
    pub cols: usize,
    pub resolution: f64,
    pub x_min: f64,
    pub y_min: f64,
}

impl CoverageGrid {
    pub fn new(space: &SearchSpace) -> Self {
        let x_range = space.bounds.first().copied().unwrap_or((0.0, 1.0));
        let y_range = space.bounds.get(1).copied().unwrap_or((0.0, 1.0));
        let cols = ((x_range.1 - x_range.0) / space.resolution).ceil() as usize + 1;
        let rows = ((y_range.1 - y_range.0) / space.resolution).ceil() as usize + 1;
        Self {
            cells: vec![vec![0u32; cols]; rows],
            rows,
            cols,
            resolution: space.resolution,
            x_min: x_range.0,
            y_min: y_range.0,
        }
    }

    pub fn record_visit(&mut self, pos: &Position) {
        let col = ((pos.0[0] - self.x_min) / self.resolution) as usize;
        let row = if pos.0.len() > 1 {
            ((pos.0[1] - self.y_min) / self.resolution) as usize
        } else {
            0
        };
        if row < self.rows && col < self.cols {
            self.cells[row][col] = self.cells[row][col].saturating_add(1);
        }
    }

    pub fn coverage_fraction(&self) -> f64 {
        let total = (self.rows * self.cols) as f64;
        let visited = self
            .cells
            .iter()
            .flat_map(|row| row.iter())
            .filter(|&&c| c > 0)
            .count() as f64;
        visited / total
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageMap {
    pub grid: CoverageGrid,
    pub coverage_fraction: f64,
    pub total_visits: u64,
    pub hot_spots: Vec<(usize, usize, u32)>,
}

impl CoverageMap {
    pub fn build(agents: &[AgentState], space: &SearchSpace) -> Self {
        let mut grid = CoverageGrid::new(space);
        let mut total_visits = 0u64;
        for agent in agents {
            grid.record_visit(&agent.position);
            total_visits += 1;
        }
        let coverage_fraction = grid.coverage_fraction();

        // Find top hot spots (cells with highest visit counts)
        let mut cells_with_pos: Vec<(usize, usize, u32)> = grid
            .cells
            .iter()
            .enumerate()
            .flat_map(|(r, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, &c)| c > 0)
                    .map(move |(c, &count)| (r, c, count))
            })
            .collect();
        cells_with_pos.sort_by(|a, b| b.2.cmp(&a.2));
        let hot_spots = cells_with_pos.into_iter().take(10).collect();

        Self {
            grid,
            coverage_fraction,
            total_visits,
            hot_spots,
        }
    }
}
