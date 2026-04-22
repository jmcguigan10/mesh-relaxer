use std::time::Instant;

use anyhow::Result;

use plot_dec_rust::{
    BoundaryShape, BoundaryShapeOptions, ComputeBackend, ComputeEngine, HexGraph,
    HexGraphEmbedding, capped_alternating_row_widths,
};

fn main() -> Result<()> {
    let seeds: Vec<u64> = (0..10).collect();

    let w0 = 41usize;
    let h0 = w0;
    let row_widths = capped_alternating_row_widths(w0, h0)
        .ok_or_else(|| anyhow::anyhow!("invalid width/height"))?;
    let graph = HexGraph::from_row_widths(row_widths)?;

    for backend in [ComputeBackend::CpuParallel, ComputeBackend::Gpu] {
        let template = HexGraphEmbedding::new(
            graph.clone(),
            5.0,
            [0.0, 0.0],
            Some(0),
            BoundaryShape::Ellipse,
            BoundaryShapeOptions {
                aspect: 0.2,
                ..Default::default()
            },
        )?;
        let mut engine = ComputeEngine::new(backend, &template)?;

        let mut runs_ms = Vec::with_capacity(seeds.len());
        for seed in &seeds {
            let mut embedding = HexGraphEmbedding::new(
                graph.clone(),
                5.0,
                [0.0, 0.0],
                Some(*seed),
                BoundaryShape::Ellipse,
                BoundaryShapeOptions {
                    aspect: 0.2,
                    ..Default::default()
                },
            )?;

            let start = Instant::now();
            engine.evolve(&mut embedding, 200, 0.3)?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            runs_ms.push(elapsed_ms);
        }

        let mean_ms = runs_ms.iter().sum::<f64>() / runs_ms.len() as f64;
        let min_ms = runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let max_ms = runs_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        println!(
            "backend={backend:?} seeds={:?} mean_ms={mean_ms:.3} min_ms={min_ms:.3} max_ms={max_ms:.3} runs_ms={runs_ms:?}",
            seeds
        );
    }

    Ok(())
}
