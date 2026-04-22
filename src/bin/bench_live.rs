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
    for backend in [
        ComputeBackend::CpuSync,
        ComputeBackend::CpuParallel,
        ComputeBackend::Gpu,
    ] {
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

        let mut runs_ms = Vec::new();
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

            let start = std::time::Instant::now();
            for _ in 0..200 {
                engine.evolve(&mut embedding, 1, 0.3)?;
                let _snapshot = embedding.export_render_snapshot();
            }
            runs_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        let mean_ms = runs_ms.iter().sum::<f64>() / runs_ms.len() as f64;
        let min_ms = runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let max_ms = runs_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "backend={backend:?} mean_ms={mean_ms:.3} min_ms={min_ms:.3} max_ms={max_ms:.3} runs_ms={runs_ms:?}"
        );

        if backend == ComputeBackend::Gpu {
            let mut resident_runs_ms = Vec::new();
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
                let mut resident_engine = ComputeEngine::new(backend, &embedding)?;
                let start = std::time::Instant::now();
                for _ in 0..200 {
                    resident_engine.evolve_resident(&mut embedding, 1, 0.3)?;
                }
                resident_runs_ms.push(start.elapsed().as_secs_f64() * 1000.0);
            }

            let mean_ms = resident_runs_ms.iter().sum::<f64>() / resident_runs_ms.len() as f64;
            let min_ms = resident_runs_ms
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let max_ms = resident_runs_ms
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            println!(
                "backend=GpuResident mean_ms={mean_ms:.3} min_ms={min_ms:.3} max_ms={max_ms:.3} runs_ms={resident_runs_ms:?}"
            );
        }
    }

    Ok(())
}
