use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::Vec2;
use crate::embedding::HexGraphEmbedding;
use crate::gpu::{GpuCompute, SharedGpuContext};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeBackend {
    CpuSync,
    CpuParallel,
    Gpu,
}

impl std::str::FromStr for ComputeBackend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "cpu-sync" => Ok(Self::CpuSync),
            "cpu-parallel" => Ok(Self::CpuParallel),
            "gpu" => Ok(Self::Gpu),
            _ => bail!("backend must be one of: cpu-sync, cpu-parallel, gpu"),
        }
    }
}

pub fn evolve_cpu_sync(embedding: &mut HexGraphEmbedding, steps: usize, alpha: f32) {
    for _ in 0..steps {
        let mut new_positions = embedding.positions.clone();
        for &n in &embedding.interior_nodes {
            let nbrs = embedding.graph.neighbors(n);
            if nbrs.is_empty() {
                continue;
            }

            let len = nbrs.len() as f32;
            let mut sum = [0.0f32, 0.0f32];
            for &m in &nbrs {
                sum[0] += embedding.positions[m][0];
                sum[1] += embedding.positions[m][1];
            }

            let avg = [sum[0] / len, sum[1] / len];
            let old = embedding.positions[n];
            new_positions[n] = [
                (1.0 - alpha) * old[0] + alpha * avg[0],
                (1.0 - alpha) * old[1] + alpha * avg[1],
            ];
        }
        embedding.positions = new_positions;
    }
}

pub fn evolve_cpu_parallel(embedding: &mut HexGraphEmbedding, steps: usize, alpha: f32) {
    for _ in 0..steps {
        let old_positions = embedding.positions.clone();
        let updates: Vec<(usize, Vec2)> = embedding
            .interior_nodes
            .par_iter()
            .map(|&n| {
                let nbrs = embedding.graph.neighbors(n);
                if nbrs.is_empty() {
                    return (n, old_positions[n]);
                }

                let len = nbrs.len() as f32;
                let mut sum = [0.0f32, 0.0f32];
                for &m in &nbrs {
                    sum[0] += old_positions[m][0];
                    sum[1] += old_positions[m][1];
                }

                let avg = [sum[0] / len, sum[1] / len];
                let old = old_positions[n];
                (
                    n,
                    [
                        (1.0 - alpha) * old[0] + alpha * avg[0],
                        (1.0 - alpha) * old[1] + alpha * avg[1],
                    ],
                )
            })
            .collect();

        let mut new_positions = old_positions;
        for (n, xy) in updates {
            new_positions[n] = xy;
        }
        embedding.positions = new_positions;
    }
}

pub struct ComputeEngine {
    backend: ComputeBackend,
    gpu: Option<GpuCompute>,
}

impl ComputeEngine {
    pub fn new(backend: ComputeBackend, embedding: &HexGraphEmbedding) -> Result<Self> {
        Self::new_with_shared_gpu(backend, embedding, None)
    }

    pub fn new_with_shared_gpu(
        backend: ComputeBackend,
        embedding: &HexGraphEmbedding,
        shared_gpu: Option<&SharedGpuContext>,
    ) -> Result<Self> {
        let gpu = match backend {
            ComputeBackend::Gpu => Some(match shared_gpu {
                Some(context) => {
                    GpuCompute::from_shared_context(&embedding.graph, &embedding.boundary, context)?
                }
                None => GpuCompute::new(&embedding.graph, &embedding.boundary)?,
            }),
            _ => None,
        };
        Ok(Self { backend, gpu })
    }

    pub fn backend(&self) -> ComputeBackend {
        self.backend
    }

    pub fn evolve(
        &mut self,
        embedding: &mut HexGraphEmbedding,
        steps: usize,
        alpha: f32,
    ) -> Result<()> {
        match self.backend {
            ComputeBackend::CpuSync => {
                evolve_cpu_sync(embedding, steps, alpha);
                Ok(())
            }
            ComputeBackend::CpuParallel => {
                evolve_cpu_parallel(embedding, steps, alpha);
                Ok(())
            }
            ComputeBackend::Gpu => self
                .gpu
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("GPU backend not initialized"))?
                .evolve_positions(&mut embedding.positions, steps, alpha),
        }
    }

    pub fn evolve_resident(
        &mut self,
        embedding: &mut HexGraphEmbedding,
        steps: usize,
        alpha: f32,
    ) -> Result<()> {
        match self.backend {
            ComputeBackend::Gpu => {
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("GPU backend not initialized"))?;
                gpu.ensure_uploaded_positions(&embedding.positions)?;
                gpu.evolve_resident(steps, alpha)
            }
            _ => self.evolve(embedding, steps, alpha),
        }
    }

    pub fn ensure_gpu_positions_uploaded(&mut self, embedding: &HexGraphEmbedding) -> Result<()> {
        if self.backend != ComputeBackend::Gpu {
            return Ok(());
        }
        self.gpu
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("GPU backend not initialized"))?
            .ensure_uploaded_positions(&embedding.positions)
    }

    pub fn sync_positions_from_gpu(&mut self, embedding: &mut HexGraphEmbedding) -> Result<()> {
        if self.backend != ComputeBackend::Gpu {
            return Ok(());
        }
        self.gpu
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("GPU backend not initialized"))?
            .sync_positions_to_cpu(&mut embedding.positions)
    }

    pub fn gpu_positions_buffer(&self) -> Option<wgpu::Buffer> {
        self.gpu
            .as_ref()
            .map(|gpu| gpu.current_positions_buffer().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryShape, BoundaryShapeOptions};
    use crate::embedding::HexGraphEmbedding;
    use crate::hexgraph::HexGraph;

    fn sample_embedding() -> HexGraphEmbedding {
        let graph = HexGraph::from_row_widths(vec![4, 5, 6, 5, 6, 5, 4]).unwrap();
        HexGraphEmbedding::new(
            graph,
            1.0,
            [0.0, 0.0],
            Some(7),
            BoundaryShape::Circle,
            BoundaryShapeOptions::default(),
        )
        .unwrap()
    }

    #[test]
    fn sync_and_parallel_match() {
        let mut a = sample_embedding();
        let mut b = sample_embedding();
        evolve_cpu_sync(&mut a, 5, 0.3);
        evolve_cpu_parallel(&mut b, 5, 0.3);
        for (xa, xb) in a.positions.iter().zip(b.positions.iter()) {
            assert!((xa[0] - xb[0]).abs() < 1e-6);
            assert!((xa[1] - xb[1]).abs() < 1e-6);
        }
    }
}
