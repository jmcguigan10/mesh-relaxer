use std::num::NonZeroU64;
use std::sync::mpsc;

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::Vec2;
use crate::boundary::HexGraphBoundary;
use crate::hexgraph::HexGraph;

const WORKGROUP_SIZE: u32 = 64;

#[derive(Clone)]
pub struct SharedGpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub target_format: wgpu::TextureFormat,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    num_nodes: u32,
    num_rows: u32,
    alpha: f32,
    _pad: f32,
}

pub struct GpuCompute {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    row_starts_buffer: wgpu::Buffer,
    row_widths_buffer: wgpu::Buffer,
    boundary_mask_buffer: wgpu::Buffer,
    positions_a: wgpu::Buffer,
    positions_b: wgpu::Buffer,
    readback: wgpu::Buffer,
    current_is_a: bool,
    resident_uploaded: bool,
    num_nodes: u32,
    num_rows: u32,
}

impl GpuCompute {
    pub fn new(graph: &HexGraph, boundary: &HexGraphBoundary) -> Result<Self> {
        let context = request_standalone_context()?;
        Self::from_shared_context(graph, boundary, &context)
    }

    pub fn from_shared_context(
        graph: &HexGraph,
        boundary: &HexGraphBoundary,
        context: &SharedGpuContext,
    ) -> Result<Self> {
        let device = context.device.clone();
        let queue = context.queue.clone();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jacobi-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jacobi-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jacobi-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("jacobi-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let params = Params {
            num_nodes: graph.num_nodes as u32,
            num_rows: graph.height as u32,
            alpha: 1.0,
            _pad: 0.0,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params-buffer"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let row_starts_u32: Vec<u32> = graph.row_starts.iter().map(|&x| x as u32).collect();
        let row_widths_u32: Vec<u32> = graph.row_widths.iter().map(|&x| x as u32).collect();
        let row_starts_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("row-starts-buffer"),
            contents: bytemuck::cast_slice(&row_starts_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let row_widths_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("row-widths-buffer"),
            contents: bytemuck::cast_slice(&row_widths_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let boundary_mask_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("boundary-mask-buffer"),
            contents: bytemuck::cast_slice(&boundary.boundary_mask_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let positions_size = (graph.num_nodes * std::mem::size_of::<Vec2>()) as u64;
        let positions_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("positions-a"),
            size: positions_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let positions_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("positions-b"),
            size: positions_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: positions_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            params_buffer,
            row_starts_buffer,
            row_widths_buffer,
            boundary_mask_buffer,
            positions_a,
            positions_b,
            readback,
            current_is_a: true,
            resident_uploaded: false,
            num_nodes: graph.num_nodes as u32,
            num_rows: graph.height as u32,
        })
    }

    fn bind_group(&self, read: &wgpu::Buffer, write: &wgpu::Buffer) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jacobi-bind-group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.row_starts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.row_widths_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.boundary_mask_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: read.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: write.as_entire_binding(),
                },
            ],
        })
    }

    pub fn ensure_uploaded_positions(&mut self, positions: &[Vec2]) -> Result<()> {
        if positions.len() as u32 != self.num_nodes {
            bail!("position buffer length does not match GPU graph");
        }
        if self.resident_uploaded {
            return Ok(());
        }

        self.queue
            .write_buffer(&self.positions_a, 0, bytemuck::cast_slice(positions));
        self.queue
            .write_buffer(&self.positions_b, 0, bytemuck::cast_slice(positions));
        self.current_is_a = true;
        self.resident_uploaded = true;
        Ok(())
    }

    pub fn overwrite_uploaded_positions(&mut self, positions: &[Vec2]) -> Result<()> {
        if positions.len() as u32 != self.num_nodes {
            bail!("position buffer length does not match GPU graph");
        }

        self.queue
            .write_buffer(&self.positions_a, 0, bytemuck::cast_slice(positions));
        self.queue
            .write_buffer(&self.positions_b, 0, bytemuck::cast_slice(positions));
        self.current_is_a = true;
        self.resident_uploaded = true;
        Ok(())
    }

    pub fn evolve_resident(&mut self, steps: usize, alpha: f32) -> Result<()> {
        if !self.resident_uploaded {
            bail!("GPU positions have not been uploaded");
        }

        let params = Params {
            num_nodes: self.num_nodes,
            num_rows: self.num_rows,
            alpha,
            _pad: 0.0,
        };
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));

        for _ in 0..steps {
            let (read, write) = if self.current_is_a {
                (&self.positions_a, &self.positions_b)
            } else {
                (&self.positions_b, &self.positions_a)
            };
            let bind_group = self.bind_group(read, write);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("jacobi-encoder"),
                });

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("jacobi-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                let workgroups = self.num_nodes.div_ceil(WORKGROUP_SIZE);
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }

            self.queue.submit(Some(encoder.finish()));
            self.current_is_a = !self.current_is_a;
        }

        Ok(())
    }

    pub fn sync_positions_to_cpu(&mut self, positions: &mut Vec<Vec2>) -> Result<()> {
        if !self.resident_uploaded {
            bail!("GPU positions have not been uploaded");
        }

        let current = self.current_positions_buffer();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(current, 0, &self.readback, 0, self.readback.size());
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::wait()).panic_on_timeout();
        rx.recv().context("failed waiting for GPU map")??;

        let data = slice.get_mapped_range();
        let out: &[Vec2] = bytemuck::cast_slice(&data);
        positions.clear();
        positions.extend_from_slice(out);
        drop(data);
        self.readback.unmap();

        Ok(())
    }

    pub fn evolve_positions(
        &mut self,
        positions: &mut Vec<Vec2>,
        steps: usize,
        alpha: f32,
    ) -> Result<()> {
        self.overwrite_uploaded_positions(positions)?;
        self.evolve_resident(steps, alpha)?;
        self.sync_positions_to_cpu(positions)
    }

    pub fn current_positions_buffer(&self) -> &wgpu::Buffer {
        if self.current_is_a {
            &self.positions_a
        } else {
            &self.positions_b
        }
    }
}

fn request_standalone_context() -> Result<SharedGpuContext> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .context("no compatible GPU adapter found")?;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("plot-dec-rust-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))?;

    Ok(SharedGpuContext {
        device,
        queue,
        target_format: wgpu::TextureFormat::Bgra8UnormSrgb,
    })
}
