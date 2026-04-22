use std::sync::{Arc, Mutex};

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use eframe::egui::{self, Color32, Rect};
use eframe::egui_wgpu::{self, CallbackTrait};
use eframe::wgpu;
use wgpu::util::DeviceExt;

use crate::Vec2;
use crate::boundary::BoundaryShape;
use crate::gpu::SharedGpuContext;
use crate::render::{GraphRenderCache, MeshSnapshot, WorldBounds, initial_world_bounds};

const INTERIOR_RADIUS: f32 = 2.3;
const BOUNDARY_RADIUS: f32 = 2.5;
const INTERIOR_STROKE_WIDTH: f32 = 0.35;
const BOUNDARY_STROKE_WIDTH: f32 = 0.55;
const EDGE_VERTEX_COUNT: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RenderUniform {
    world_bounds: [f32; 4],
    viewport: [f32; 4],
    screen: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NodeStyleUniform {
    fill: [f32; 4],
    stroke: [f32; 4],
    params: [f32; 4],
}

#[derive(Clone)]
enum PositionsSource {
    CpuUploaded,
    External(wgpu::Buffer),
}

pub struct GpuMeshRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    edge_pipeline: wgpu::RenderPipeline,
    node_pipeline: wgpu::RenderPipeline,
    edge_bind_group_layout: wgpu::BindGroupLayout,
    node_bind_group_layout: wgpu::BindGroupLayout,
    render_uniform_buffer: wgpu::Buffer,
    interior_style_buffer: wgpu::Buffer,
    boundary_style_buffer: wgpu::Buffer,
    edge_pairs_buffer: wgpu::Buffer,
    edge_colors_buffer: wgpu::Buffer,
    interior_nodes_buffer: wgpu::Buffer,
    boundary_nodes_buffer: wgpu::Buffer,
    cpu_positions_buffer: wgpu::Buffer,
    source: PositionsSource,
    edge_bind_group: Option<wgpu::BindGroup>,
    interior_bind_group: Option<wgpu::BindGroup>,
    boundary_bind_group: Option<wgpu::BindGroup>,
    edge_count: u32,
    interior_count: u32,
    boundary_count: u32,
    world_bounds: WorldBounds,
}

impl GpuMeshRenderer {
    pub fn new(
        context: &SharedGpuContext,
        render_cache: &GraphRenderCache,
        snapshot: &MeshSnapshot,
        boundary_shape: BoundaryShape,
        radius: f32,
        center: Vec2,
    ) -> Result<Self> {
        let device = context.device.clone();
        let queue = context.queue.clone();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh-render-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_render.wgsl").into()),
        });

        let render_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-render-uniforms"),
            contents: bytemuck::bytes_of(&RenderUniform {
                world_bounds: [0.0; 4],
                viewport: [0.0; 4],
                screen: [0.0; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let interior_style_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("interior-node-style"),
            contents: bytemuck::bytes_of(&NodeStyleUniform {
                fill: Color32::from_rgb(152, 160, 172)
                    .gamma_multiply(0.8)
                    .to_normalized_gamma_f32(),
                stroke: Color32::from_rgb(6, 8, 12).to_normalized_gamma_f32(),
                params: [INTERIOR_RADIUS, INTERIOR_STROKE_WIDTH, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let boundary_style_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("boundary-node-style"),
            contents: bytemuck::bytes_of(&NodeStyleUniform {
                fill: Color32::from_rgb(217, 176, 140)
                    .gamma_multiply(0.82)
                    .to_normalized_gamma_f32(),
                stroke: Color32::from_rgb(13, 19, 40).to_normalized_gamma_f32(),
                params: [BOUNDARY_RADIUS, BOUNDARY_STROKE_WIDTH, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let edge_pairs: Vec<[u32; 2]> = render_cache
            .edge_pairs
            .iter()
            .map(|&(a, b)| [a as u32, b as u32])
            .collect();
        let edge_colors: Vec<[f32; 4]> = render_cache
            .edge_colors
            .iter()
            .map(|color| color.to_normalized_gamma_f32())
            .collect();
        let interior_nodes: Vec<u32> = snapshot.interior_nodes.iter().map(|&n| n as u32).collect();
        let boundary_nodes: Vec<u32> = snapshot
            .ordered_boundary
            .iter()
            .map(|&n| n as u32)
            .collect();
        let positions_size = (snapshot.positions.len() * std::mem::size_of::<Vec2>()) as u64;

        let edge_pairs_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-edge-pairs"),
            contents: bytemuck::cast_slice(&edge_pairs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let edge_colors_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-edge-colors"),
            contents: bytemuck::cast_slice(&edge_colors),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let interior_nodes_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-interior-indices"),
            contents: bytemuck::cast_slice(&interior_nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let boundary_nodes_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-boundary-indices"),
            contents: bytemuck::cast_slice(&boundary_nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cpu_positions_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh-cpu-positions"),
            size: positions_size.max(8),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let edge_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh-edge-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let node_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh-node-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let edge_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-edge-pipeline-layout"),
            bind_group_layouts: &[&edge_bind_group_layout],
            push_constant_ranges: &[],
        });
        let edge_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-edge-pipeline"),
            layout: Some(&edge_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_edge"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_edge"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: context.target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let node_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-node-pipeline-layout"),
            bind_group_layouts: &[&node_bind_group_layout],
            push_constant_ranges: &[],
        });
        let node_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-node-pipeline"),
            layout: Some(&node_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_node"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_node"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: context.target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let world_bounds =
            initial_world_bounds(boundary_shape, radius, center, &snapshot.positions);

        Ok(Self {
            device,
            queue,
            edge_pipeline,
            node_pipeline,
            edge_bind_group_layout,
            node_bind_group_layout,
            render_uniform_buffer,
            interior_style_buffer,
            boundary_style_buffer,
            edge_pairs_buffer,
            edge_colors_buffer,
            interior_nodes_buffer,
            boundary_nodes_buffer,
            cpu_positions_buffer,
            source: PositionsSource::CpuUploaded,
            edge_bind_group: None,
            interior_bind_group: None,
            boundary_bind_group: None,
            edge_count: render_cache.edge_pairs.len() as u32,
            interior_count: snapshot.interior_nodes.len() as u32,
            boundary_count: snapshot.ordered_boundary.len() as u32,
            world_bounds,
        })
    }

    pub fn upload_cpu_positions(&mut self, positions: &[Vec2]) {
        self.queue.write_buffer(
            &self.cpu_positions_buffer,
            0,
            bytemuck::cast_slice(positions),
        );
        self.source = PositionsSource::CpuUploaded;
    }

    pub fn use_external_positions(&mut self, positions: wgpu::Buffer) {
        self.source = PositionsSource::External(positions);
    }

    pub fn set_world_bounds(&mut self, world_bounds: WorldBounds) {
        self.world_bounds = world_bounds;
    }

    fn prepare_bind_groups(&mut self, info: egui::PaintCallbackInfo) {
        let uniform = RenderUniform {
            world_bounds: [
                self.world_bounds.x_bounds[0],
                self.world_bounds.x_bounds[1],
                self.world_bounds.y_bounds[0],
                self.world_bounds.y_bounds[1],
            ],
            viewport: [
                info.viewport.min.x,
                info.viewport.min.y,
                info.viewport.width(),
                info.viewport.height(),
            ],
            screen: [
                info.screen_size_px[0] as f32,
                info.screen_size_px[1] as f32,
                info.pixels_per_point,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.render_uniform_buffer, 0, bytemuck::bytes_of(&uniform));

        let positions = match &self.source {
            PositionsSource::CpuUploaded => &self.cpu_positions_buffer,
            PositionsSource::External(buffer) => buffer,
        };

        self.edge_bind_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh-edge-bind-group"),
            layout: &self.edge_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.render_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.edge_pairs_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.edge_colors_buffer.as_entire_binding(),
                },
            ],
        }));

        self.interior_bind_group =
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mesh-interior-bind-group"),
                layout: &self.node_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.render_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: positions.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.interior_nodes_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.interior_style_buffer.as_entire_binding(),
                    },
                ],
            }));

        self.boundary_bind_group =
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mesh-boundary-bind-group"),
                layout: &self.node_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.render_uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: positions.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.boundary_nodes_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.boundary_style_buffer.as_entire_binding(),
                    },
                ],
            }));
    }
}

pub fn live_mesh_callback(
    rect: Rect,
    shared: Arc<Mutex<GpuMeshRenderer>>,
    show_nodes: bool,
) -> egui::PaintCallback {
    egui_wgpu::Callback::new_paint_callback(rect, GpuMeshCallback { shared, show_nodes })
}

struct GpuMeshCallback {
    shared: Arc<Mutex<GpuMeshRenderer>>,
    show_nodes: bool,
}

impl CallbackTrait for GpuMeshCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        _callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let mut renderer = self.shared.lock().unwrap();
        renderer.prepare_bind_groups(info);

        if let Some(bind_group) = renderer.edge_bind_group.as_ref() {
            render_pass.set_pipeline(&renderer.edge_pipeline);
            render_pass.set_bind_group(0, bind_group, &[]);
            render_pass.draw(0..EDGE_VERTEX_COUNT, 0..renderer.edge_count);
        }

        if self.show_nodes {
            if let Some(bind_group) = renderer.interior_bind_group.as_ref() {
                render_pass.set_pipeline(&renderer.node_pipeline);
                render_pass.set_bind_group(0, bind_group, &[]);
                render_pass.draw(0..6, 0..renderer.interior_count);
            }

            if let Some(bind_group) = renderer.boundary_bind_group.as_ref() {
                render_pass.set_pipeline(&renderer.node_pipeline);
                render_pass.set_bind_group(0, bind_group, &[]);
                render_pass.draw(0..6, 0..renderer.boundary_count);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::initial_world_bounds;

    #[test]
    fn circle_world_bounds_stay_square_and_centered() {
        let center = [1.5, -2.0];
        let radius = 5.0;
        let bounds = initial_world_bounds(BoundaryShape::Circle, radius, center, &[]);
        let x_bounds = bounds.x_bounds;
        let y_bounds = bounds.y_bounds;

        let x_span = x_bounds[1] - x_bounds[0];
        let y_span = y_bounds[1] - y_bounds[0];
        let expected_extent = radius + 0.08 * (2.0 * radius);

        assert!((x_span - y_span).abs() < 1e-6);
        assert!(((x_bounds[0] + x_bounds[1]) * 0.5 - center[0]).abs() < 1e-6);
        assert!(((y_bounds[0] + y_bounds[1]) * 0.5 - center[1]).abs() < 1e-6);
        assert!((x_bounds[1] - center[0] - expected_extent).abs() < 1e-6);
        assert!((y_bounds[1] - center[1] - expected_extent).abs() < 1e-6);
    }
}
