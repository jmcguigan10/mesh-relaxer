use std::env;
use std::time::Instant;

use anyhow::Result;

use plot_dec_rust::{
    BoundaryShape, BoundaryShapeOptions, ComputeBackend, ComputeEngine, HexGraph,
    HexGraphEmbedding, capped_alternating_row_widths,
};

fn main() -> Result<()> {
    let backend = env::args()
        .skip_while(|arg| arg != "--backend")
        .nth(1)
        .as_deref()
        .unwrap_or("cpu-sync")
        .parse::<ComputeBackend>()?;

    let w0 = 41usize;
    let h0 = w0;
    let row_widths = capped_alternating_row_widths(w0, h0)
        .ok_or_else(|| anyhow::anyhow!("invalid width/height"))?;
    let graph = HexGraph::from_row_widths(row_widths)?;
    let mut embedding = HexGraphEmbedding::new(
        graph,
        5.0,
        [0.0, 0.0],
        Some(67),
        BoundaryShape::Ellipse,
        BoundaryShapeOptions {
            aspect: 0.2,
            ..Default::default()
        },
    )?;

    let mut engine = ComputeEngine::new(backend, &embedding)?;
    let start = Instant::now();
    engine.evolve(&mut embedding, 200, 0.3)?;
    let elapsed = start.elapsed();

    println!(
        "backend={:?} nodes={} interior={} elapsed_ms={:.3}",
        backend,
        embedding.graph.num_nodes,
        embedding.interior_nodes.len(),
        elapsed.as_secs_f64() * 1000.0
    );

    Ok(())
}
