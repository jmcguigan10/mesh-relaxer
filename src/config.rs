use anyhow::{Result, bail};

use crate::Vec2;
use crate::boundary::{BoundaryShape, BoundaryShapeOptions};
use crate::compute::ComputeBackend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Live,
    Panel,
}

impl ViewMode {
    pub const ALL: [Self; 2] = [Self::Live, Self::Panel];

    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "Live",
            Self::Panel => "Panel",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderBackend {
    CpuPainter,
    GpuRender,
}

impl RenderBackend {
    pub const ALL: [Self; 2] = [Self::CpuPainter, Self::GpuRender];

    pub fn label(self) -> &'static str {
        match self {
            Self::CpuPainter => "CPU Painter",
            Self::GpuRender => "GPU Render",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SimulationConfig {
    pub width: usize,
    pub height: usize,
    pub radius: f32,
    pub center: Vec2,
    pub alpha: f32,
    pub seed: u64,
    pub compute_backend: ComputeBackend,
    pub render_backend: RenderBackend,
    pub show_nodes: bool,
    pub boundary_shape: BoundaryShape,
    pub boundary_shape_options: BoundaryShapeOptions,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiveConfig {
    pub start_step: usize,
    pub end_step: usize,
    pub ds: usize,
    pub dt: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PanelConfig {
    pub step_counts: Vec<usize>,
    pub ncols: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ViewerConfig {
    pub view_mode: ViewMode,
    pub simulation: SimulationConfig,
    pub live: LiveConfig,
    pub panel: PanelConfig,
}

impl Default for ViewerConfig {
    fn default() -> Self {
        Self {
            view_mode: ViewMode::Live,
            simulation: SimulationConfig {
                width: 41,
                height: 41,
                radius: 5.0,
                center: [0.0, 0.0],
                alpha: 0.3,
                seed: 67,
                compute_backend: ComputeBackend::CpuParallel,
                render_backend: RenderBackend::CpuPainter,
                show_nodes: true,
                boundary_shape: BoundaryShape::Ellipse,
                boundary_shape_options: BoundaryShapeOptions {
                    aspect: 0.2,
                    ..Default::default()
                },
            },
            live: LiveConfig {
                start_step: 0,
                end_step: 1000,
                ds: 1,
                dt: 0.01,
            },
            panel: PanelConfig {
                step_counts: vec![0, 1, 3, 8, 14, 30, 60, 100, 250],
                ncols: 3,
            },
        }
    }
}

pub fn format_usize_list(values: &[usize]) -> String {
    values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

pub fn parse_usize_list(text: &str) -> Result<Vec<usize>> {
    let values: Result<Vec<_>, _> = text
        .split(',')
        .map(str::trim)
        .filter(|piece| !piece.is_empty())
        .map(str::parse::<usize>)
        .collect();

    let values = values?;
    if values.is_empty() {
        bail!("list must contain at least one integer");
    }
    Ok(values)
}
