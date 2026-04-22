pub mod app;
pub mod boundary;
pub mod compute;
pub mod config;
pub mod embedding;
pub mod gpu;
pub mod gpu_render;
pub mod hexgraph;
pub mod render;

pub type Vec2 = [f32; 2];

pub use boundary::{BoundaryShape, BoundaryShapeOptions, HexGraphBoundary};
pub use compute::{ComputeBackend, ComputeEngine, evolve_cpu_parallel, evolve_cpu_sync};
pub use embedding::HexGraphEmbedding;
pub use hexgraph::{
    HexGraph, alternating_row_widths, capped_alternating_row_widths, validate_row_widths,
    validate_width_nodes,
};
