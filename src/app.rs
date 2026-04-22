use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use eframe::egui;

use crate::boundary::BoundaryShape;
use crate::compute::{ComputeBackend, ComputeEngine};
use crate::config::{RenderBackend, ViewMode, ViewerConfig, format_usize_list, parse_usize_list};
use crate::embedding::HexGraphEmbedding;
use crate::gpu::SharedGpuContext;
use crate::gpu_render::{GpuMeshRenderer, live_mesh_callback};
use crate::hexgraph::{HexGraph, capped_alternating_row_widths};
use crate::render::{
    GraphRenderCache, MeshSnapshot, WorldBounds, draw_snapshot, initial_world_bounds,
    paint_snapshot, plot_draw_rect, screen_to_world, world_scale,
};

#[derive(Clone, Debug)]
struct PanelSnapshot {
    step: usize,
    snapshot: MeshSnapshot,
}

#[derive(Clone, Debug)]
struct PanelCache {
    render_cache: GraphRenderCache,
    panels: Vec<PanelSnapshot>,
}

struct SimulationState {
    embedding: HexGraphEmbedding,
    engine: ComputeEngine,
    render_cache: GraphRenderCache,
    gpu_renderer: Option<Arc<Mutex<GpuMeshRenderer>>>,
    base_world_bounds: WorldBounds,
    view_bounds: WorldBounds,
    current_step: usize,
    running: bool,
    last_tick: Instant,
    run_started_at: Option<Instant>,
    elapsed_runtime: Duration,
}

impl SimulationState {
    fn snapshot(&self) -> MeshSnapshot {
        MeshSnapshot::from_embedding(&self.embedding)
    }

    fn reset_view(&mut self) {
        self.view_bounds = self.base_world_bounds;
    }

    fn pan_view(&mut self, draw_rect: egui::Rect, delta_points: egui::Vec2) {
        let scale = world_scale(draw_rect, self.view_bounds);
        let dx = -delta_points.x / scale;
        let dy = delta_points.y / scale;
        self.view_bounds.x_bounds[0] += dx;
        self.view_bounds.x_bounds[1] += dx;
        self.view_bounds.y_bounds[0] += dy;
        self.view_bounds.y_bounds[1] += dy;
    }

    fn zoom_view(&mut self, draw_rect: egui::Rect, cursor: egui::Pos2, factor: f32) {
        let old_width = self.view_bounds.x_bounds[1] - self.view_bounds.x_bounds[0];
        let old_height = self.view_bounds.y_bounds[1] - self.view_bounds.y_bounds[0];
        let base_width = self.base_world_bounds.x_bounds[1] - self.base_world_bounds.x_bounds[0];
        let min_width = (base_width * 0.02).max(1e-4);
        let max_width = (base_width * 64.0).max(min_width);
        let new_width = (old_width * factor).clamp(min_width, max_width);
        let actual_factor = new_width / old_width.max(1e-6);
        let focus = screen_to_world(draw_rect, self.view_bounds, cursor);
        let left = focus[0] - self.view_bounds.x_bounds[0];
        let right = self.view_bounds.x_bounds[1] - focus[0];
        let bottom = focus[1] - self.view_bounds.y_bounds[0];
        let top = self.view_bounds.y_bounds[1] - focus[1];

        self.view_bounds.x_bounds = [
            focus[0] - left * actual_factor,
            focus[0] + right * actual_factor,
        ];
        self.view_bounds.y_bounds = [
            focus[1] - bottom * actual_factor,
            focus[1] + top * actual_factor,
        ];

        let new_height = self.view_bounds.y_bounds[1] - self.view_bounds.y_bounds[0];
        if !(new_height.is_finite() && old_height.is_finite()) {
            self.reset_view();
        }
    }

    fn elapsed_runtime(&self) -> Duration {
        match self.run_started_at {
            Some(started_at) => self.elapsed_runtime + started_at.elapsed(),
            None => self.elapsed_runtime,
        }
    }

    fn begin_run(&mut self) {
        if self.run_started_at.is_none() {
            self.run_started_at = Some(Instant::now());
        }
        self.running = true;
        self.last_tick = Instant::now();
    }

    fn pause_run(&mut self) {
        if let Some(started_at) = self.run_started_at.take() {
            self.elapsed_runtime += started_at.elapsed();
        }
        self.running = false;
    }
}

#[derive(Clone)]
struct EditorState {
    step_counts_text: String,
}

impl EditorState {
    fn from_config(config: &ViewerConfig) -> Self {
        Self {
            step_counts_text: format_usize_list(&config.panel.step_counts),
        }
    }
}

pub struct ViewerApp {
    config: ViewerConfig,
    editor: EditorState,
    shared_gpu_context: Option<SharedGpuContext>,
    live_state: Option<SimulationState>,
    panel_cache: Option<PanelCache>,
    dirty: bool,
    last_error: Option<String>,
}

impl Default for ViewerApp {
    fn default() -> Self {
        Self::from_shared_gpu_context(None)
    }
}

impl ViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let shared_gpu_context = cc.wgpu_render_state.as_ref().map(|state| SharedGpuContext {
            device: state.device.clone(),
            queue: state.queue.clone(),
            target_format: state.target_format,
        });
        Self::from_shared_gpu_context(shared_gpu_context)
    }

    fn from_shared_gpu_context(shared_gpu_context: Option<SharedGpuContext>) -> Self {
        let config = ViewerConfig::default();
        let editor = EditorState::from_config(&config);
        let (live_state, last_error) = match build_live_state(&config, shared_gpu_context.as_ref())
        {
            Ok(state) => (Some(state), None),
            Err(err) => (None, Some(err.to_string())),
        };

        Self {
            config,
            editor,
            shared_gpu_context,
            live_state,
            panel_cache: None,
            dirty: false,
            last_error,
        }
    }

    fn apply_config(&mut self) {
        match parse_and_validate_config(&self.config, &self.editor) {
            Ok(config) => {
                self.config = config;
                self.panel_cache = None;
                self.last_error = None;
                match build_live_state(&self.config, self.shared_gpu_context.as_ref()) {
                    Ok(state) => {
                        self.live_state = Some(state);
                        self.dirty = false;
                    }
                    Err(err) => {
                        self.live_state = None;
                        self.last_error = Some(err.to_string());
                    }
                }
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
            }
        }
    }

    fn rebuild_panel_cache(&mut self) {
        match build_panel_cache(&self.config) {
            Ok(cache) => {
                self.panel_cache = Some(cache);
                self.last_error = None;
            }
            Err(err) => {
                self.panel_cache = None;
                self.last_error = Some(err.to_string());
            }
        }
    }

    fn restart_live(&mut self) {
        match build_live_state(&self.config, self.shared_gpu_context.as_ref()) {
            Ok(state) => {
                self.live_state = Some(state);
                self.last_error = None;
            }
            Err(err) => {
                self.live_state = None;
                self.last_error = Some(err.to_string());
            }
        }
    }

    fn step_live_once(&mut self) {
        if let Some(state) = &mut self.live_state {
            let delta = self
                .config
                .live
                .ds
                .min(self.config.live.end_step.saturating_sub(state.current_step));
            if delta == 0 {
                state.pause_run();
                return;
            }
            let evolve_result = if self.config.simulation.compute_backend == ComputeBackend::Gpu
                && self.config.simulation.render_backend == RenderBackend::GpuRender
                && state.gpu_renderer.is_some()
            {
                state.engine.evolve_resident(
                    &mut state.embedding,
                    delta,
                    self.config.simulation.alpha,
                )
            } else {
                state
                    .engine
                    .evolve(&mut state.embedding, delta, self.config.simulation.alpha)
            };
            if let Err(err) = evolve_result {
                state.pause_run();
                self.last_error = Some(err.to_string());
                return;
            }
            state.current_step += delta;
            state.last_tick = Instant::now();
            if state.current_step >= self.config.live.end_step {
                state.pause_run();
            }
        }
    }

    fn live_title(&self, current_step: usize, running: bool, elapsed_runtime: Duration) -> String {
        let status = if running { "running" } else { "paused" };
        format!(
            "{:?} | {:?} | {:?} | step {} | t={:.2}s [{status}]",
            self.config.simulation.boundary_shape,
            self.config.simulation.compute_backend,
            self.config.simulation.render_backend,
            current_step,
            elapsed_runtime.as_secs_f32()
        )
    }

    fn ui_controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Plot DEC Rust Viewer");
        ui.horizontal(|ui| {
            ui.label("Mode");
            egui::ComboBox::from_id_salt("view_mode")
                .selected_text(self.config.view_mode.label())
                .show_ui(ui, |ui| {
                    for mode in ViewMode::ALL {
                        if ui
                            .selectable_value(&mut self.config.view_mode, mode, mode.label())
                            .changed()
                        {
                            self.dirty = true;
                        }
                    }
                });

            ui.label("Compute");
            egui::ComboBox::from_id_salt("compute_backend")
                .selected_text(match self.config.simulation.compute_backend {
                    ComputeBackend::CpuSync => "CPU Sync",
                    ComputeBackend::CpuParallel => "CPU Parallel",
                    ComputeBackend::Gpu => "GPU",
                })
                .show_ui(ui, |ui| {
                    for (backend, label) in [
                        (ComputeBackend::CpuSync, "CPU Sync"),
                        (ComputeBackend::CpuParallel, "CPU Parallel"),
                        (ComputeBackend::Gpu, "GPU"),
                    ] {
                        if ui
                            .selectable_value(
                                &mut self.config.simulation.compute_backend,
                                backend,
                                label,
                            )
                            .changed()
                        {
                            self.dirty = true;
                        }
                    }
                });

            ui.label("Render");
            egui::ComboBox::from_id_salt("render_backend")
                .selected_text(self.config.simulation.render_backend.label())
                .show_ui(ui, |ui| {
                    for backend in RenderBackend::ALL {
                        if ui
                            .selectable_value(
                                &mut self.config.simulation.render_backend,
                                backend,
                                backend.label(),
                            )
                            .changed()
                        {
                            self.dirty = true;
                        }
                    }
                });
        });

        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Width");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.simulation.width).range(2..=usize::MAX))
                .changed();
            ui.label("Height");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.simulation.height).range(3..=usize::MAX))
                .changed();
        });

        ui.horizontal(|ui| {
            ui.label("Alpha");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.simulation.alpha).speed(0.01))
                .changed();
            ui.label("Seed");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.simulation.seed))
                .changed();
            ui.label("Radius");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.simulation.radius).speed(0.1))
                .changed();
            self.dirty |= ui
                .checkbox(&mut self.config.simulation.show_nodes, "Show Nodes")
                .changed();
        });

        ui.horizontal(|ui| {
            ui.label("Shape");
            egui::ComboBox::from_id_salt("boundary_shape")
                .selected_text(format!("{:?}", self.config.simulation.boundary_shape))
                .show_ui(ui, |ui| {
                    for shape in [
                        BoundaryShape::Circle,
                        BoundaryShape::Ellipse,
                        BoundaryShape::Triangle,
                        BoundaryShape::Square,
                        BoundaryShape::Diamond,
                        BoundaryShape::Hexagon,
                    ] {
                        if ui
                            .selectable_value(
                                &mut self.config.simulation.boundary_shape,
                                shape,
                                format!("{shape:?}"),
                            )
                            .changed()
                        {
                            self.dirty = true;
                        }
                    }
                });
            ui.label("Aspect");
            self.dirty |= ui
                .add(
                    egui::DragValue::new(&mut self.config.simulation.boundary_shape_options.aspect)
                        .speed(0.01),
                )
                .changed();
            ui.label("Rotation");
            self.dirty |= ui
                .add(
                    egui::DragValue::new(
                        &mut self.config.simulation.boundary_shape_options.rotation,
                    )
                    .speed(0.01),
                )
                .changed();
        });

        ui.separator();

        match self.config.view_mode {
            ViewMode::Live => self.ui_live_controls(ui),
            ViewMode::Panel => self.ui_panel_controls(ui),
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Apply Config").clicked() {
                self.apply_config();
            }
            if ui.button("Reset View").clicked() {
                let config = ViewerConfig::default();
                self.editor = EditorState::from_config(&config);
                self.config = config;
                self.panel_cache = None;
                self.apply_config();
            }
            if self.dirty {
                ui.colored_label(egui::Color32::YELLOW, "config changed; apply to rebuild");
            }
        });

        if let Some(error) = &self.last_error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        }
        if self.config.view_mode == ViewMode::Panel
            && self.config.simulation.render_backend == RenderBackend::GpuRender
        {
            ui.colored_label(
                egui::Color32::LIGHT_BLUE,
                "Panel mode currently uses the CPU painter; GPU render is live-mode only.",
            );
        }
    }

    fn ui_live_controls(&mut self, ui: &mut egui::Ui) {
        ui.label("Live Controls");
        ui.horizontal(|ui| {
            ui.label("Start");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.live.start_step))
                .changed();
            ui.label("End");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.live.end_step))
                .changed();
            ui.label("ds");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.live.ds).range(1..=usize::MAX))
                .changed();
            ui.label("dt (s)");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.live.dt).speed(0.001))
                .changed();
        });

        ui.horizontal(|ui| {
            let running = self
                .live_state
                .as_ref()
                .map(|state| state.running)
                .unwrap_or(false);
            let label = if running { "Pause" } else { "Play" };
            if ui.button(label).clicked() {
                if self.live_state.is_none() {
                    self.restart_live();
                }
                if let Some(state) = &mut self.live_state {
                    if state.current_step < self.config.live.end_step {
                        if state.running {
                            state.pause_run();
                        } else {
                            state.begin_run();
                        }
                    }
                }
            }
            if ui.button("Restart").clicked() {
                self.restart_live();
            }
            if ui.button("Step").clicked() {
                self.step_live_once();
            }
        });
        if let Some(state) = &self.live_state {
            ui.label(format!(
                "Elapsed: {:.2} s",
                state.elapsed_runtime().as_secs_f32()
            ));
        }
        ui.label("Scroll to zoom. Drag to pan. Double-click the plot to reset the camera.");
    }

    fn ui_panel_controls(&mut self, ui: &mut egui::Ui) {
        ui.label("Panel Controls");
        ui.horizontal(|ui| {
            ui.label("Step Counts");
            if ui
                .text_edit_singleline(&mut self.editor.step_counts_text)
                .changed()
            {
                self.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Columns");
            self.dirty |= ui
                .add(egui::DragValue::new(&mut self.config.panel.ncols).range(1..=16))
                .changed();
            if ui.button("Recompute Panels").clicked() {
                self.apply_config();
                self.rebuild_panel_cache();
            }
        });
    }

    fn update_live(&mut self, ctx: &egui::Context) {
        let Some(state) = &mut self.live_state else {
            return;
        };
        if !state.running {
            return;
        }

        let dt = self.config.live.dt.max(0.001);
        if state.last_tick.elapsed() >= Duration::from_secs_f32(dt) {
            let delta = self
                .config
                .live
                .ds
                .min(self.config.live.end_step.saturating_sub(state.current_step));
            if delta == 0 {
                state.pause_run();
            } else {
                let evolve_result = if self.config.simulation.compute_backend == ComputeBackend::Gpu
                    && self.config.simulation.render_backend == RenderBackend::GpuRender
                    && state.gpu_renderer.is_some()
                {
                    state.engine.evolve_resident(
                        &mut state.embedding,
                        delta,
                        self.config.simulation.alpha,
                    )
                } else {
                    state
                        .engine
                        .evolve(&mut state.embedding, delta, self.config.simulation.alpha)
                };
                if let Err(err) = evolve_result {
                    state.pause_run();
                    self.last_error = Some(err.to_string());
                } else {
                    state.current_step += delta;
                    state.last_tick = Instant::now();
                    if state.current_step >= self.config.live.end_step {
                        state.pause_run();
                    }
                }
            }
        }
        if state.running {
            ctx.request_repaint_after(Duration::from_secs_f32(dt));
        }
    }

    fn ensure_panel_cache(&mut self) {
        if self.panel_cache.is_none() {
            self.rebuild_panel_cache();
        }
    }

    fn interact_live_view(
        &mut self,
        ctx: &egui::Context,
        response: &egui::Response,
        draw_rect: egui::Rect,
    ) {
        let Some(state) = &mut self.live_state else {
            return;
        };

        if response.double_clicked() {
            state.reset_view();
            ctx.request_repaint();
        }

        if response.dragged() {
            let delta = ctx.input(|i| i.pointer.delta());
            if delta != egui::Vec2::ZERO {
                state.pan_view(draw_rect, delta);
                ctx.request_repaint();
            }
        }

        if response.hovered() {
            let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > f32::EPSILON {
                if let Some(pointer_pos) = ctx.pointer_hover_pos() {
                    if draw_rect.contains(pointer_pos) {
                        let zoom_factor = (-scroll_y * 0.0015).exp();
                        state.zoom_view(draw_rect, pointer_pos, zoom_factor);
                        ctx.request_repaint();
                    }
                }
            }
        }
    }

    fn ui_live_view(&mut self, ui: &mut egui::Ui) {
        if self.live_state.is_none() {
            ui.label("No live simulation state. Apply config to build one.");
            return;
        }
        let render_backend = self.config.simulation.render_backend;
        let compute_backend = self.config.simulation.compute_backend;
        let show_nodes = self.config.simulation.show_nodes;
        let desired_size = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::click_and_drag());
        let draw_rect = plot_draw_rect(rect);

        {
            let state = self.live_state.as_ref().unwrap();
            let title = self.live_title(state.current_step, state.running, state.elapsed_runtime());
            if render_backend == RenderBackend::GpuRender {
                if let Some(shared) = &state.gpu_renderer {
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 10.0, egui::Color32::from_rgb(10, 14, 26));
                    let title_rect = egui::Rect::from_min_max(
                        rect.min,
                        egui::Pos2::new(rect.max.x, rect.min.y + 26.0),
                    );
                    painter.text(
                        title_rect.center_top() + egui::vec2(0.0, 6.0),
                        egui::Align2::CENTER_TOP,
                        title,
                        egui::FontId::proportional(14.0),
                        egui::Color32::from_rgb(232, 238, 255),
                    );
                    painter.rect_filled(draw_rect, 8.0, egui::Color32::from_rgb(15, 22, 42));

                    {
                        let mut renderer = shared.lock().unwrap();
                        renderer.set_world_bounds(state.view_bounds);
                        if compute_backend == ComputeBackend::Gpu {
                            if let Some(buffer) = state.engine.gpu_positions_buffer() {
                                renderer.use_external_positions(buffer);
                            }
                        } else {
                            renderer.upload_cpu_positions(&state.embedding.positions);
                        }
                    }

                    painter.add(egui::Shape::from(live_mesh_callback(
                        draw_rect,
                        shared.clone(),
                        show_nodes,
                    )));
                }
            } else {
                let snapshot = state.snapshot();
                let painter = ui.painter_at(rect);
                paint_snapshot(
                    &painter,
                    rect,
                    &state.render_cache,
                    &snapshot,
                    &title,
                    state.view_bounds,
                    show_nodes,
                );
            }
        }

        self.interact_live_view(ui.ctx(), &response, draw_rect);
    }

    fn ui_panel_view(&mut self, ui: &mut egui::Ui) {
        self.ensure_panel_cache();
        let Some(cache) = &self.panel_cache else {
            ui.label("Panel cache unavailable.");
            return;
        };

        let ncols = self.config.panel.ncols.max(1);
        let spacing = 12.0;
        let cell_width = ((ui.available_width() - spacing * (ncols.saturating_sub(1)) as f32)
            / ncols as f32)
            .max(180.0);
        let desired = egui::vec2(cell_width, cell_width);

        egui::Grid::new("panel_grid")
            .num_columns(ncols)
            .spacing(egui::vec2(spacing, spacing))
            .show(ui, |ui| {
                for (idx, panel) in cache.panels.iter().enumerate() {
                    draw_snapshot(
                        ui,
                        &cache.render_cache,
                        &panel.snapshot,
                        &format!("step {}", panel.step),
                        desired,
                        self.config.simulation.show_nodes,
                    );
                    if (idx + 1) % ncols == 0 {
                        ui.end_row();
                    }
                }
            });
    }
}

impl eframe::App for ViewerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.update_live(ctx);

        egui::SidePanel::left("controls")
            .resizable(true)
            .default_width(320.0)
            .show(ctx, |ui| {
                self.ui_controls(ui);
            });

        egui::CentralPanel::default().show(ctx, |ui| match self.config.view_mode {
            ViewMode::Live => self.ui_live_view(ui),
            ViewMode::Panel => self.ui_panel_view(ui),
        });
    }
}

fn parse_and_validate_config(config: &ViewerConfig, editor: &EditorState) -> Result<ViewerConfig> {
    let step_counts = parse_usize_list(&editor.step_counts_text)?;
    if config.simulation.width < 2 {
        anyhow::bail!("width must be at least 2");
    }
    if config.simulation.height < 3 || config.simulation.height % 2 == 0 {
        anyhow::bail!("height must be odd and at least 3 for the capped alternating layout");
    }
    if config.live.ds == 0 {
        anyhow::bail!("live ds must be positive");
    }
    if config.panel.ncols == 0 {
        anyhow::bail!("panel ncols must be positive");
    }
    if config.live.end_step < config.live.start_step {
        anyhow::bail!("live end_step must be >= start_step");
    }

    let mut out = config.clone();
    out.panel.step_counts = step_counts;
    Ok(out)
}

fn build_live_state(
    config: &ViewerConfig,
    shared_gpu_context: Option<&SharedGpuContext>,
) -> Result<SimulationState> {
    let row_widths =
        capped_alternating_row_widths(config.simulation.width, config.simulation.height)
            .context("invalid width/height for capped alternating layout")?;
    let graph = HexGraph::from_row_widths(row_widths)?;
    let mut embedding = HexGraphEmbedding::new(
        graph,
        config.simulation.radius,
        config.simulation.center,
        Some(config.simulation.seed),
        config.simulation.boundary_shape,
        config.simulation.boundary_shape_options,
    )?;
    let mut engine = ComputeEngine::new_with_shared_gpu(
        config.simulation.compute_backend,
        &embedding,
        shared_gpu_context,
    )?;
    let render_cache = GraphRenderCache::new(&embedding.graph);
    let snapshot = MeshSnapshot::from_embedding(&embedding);
    let base_world_bounds = initial_world_bounds(
        config.simulation.boundary_shape,
        config.simulation.radius,
        config.simulation.center,
        &snapshot.positions,
    );
    let gpu_renderer = if config.simulation.render_backend == RenderBackend::GpuRender {
        shared_gpu_context
            .map(|context| {
                let renderer = GpuMeshRenderer::new(
                    context,
                    &render_cache,
                    &snapshot,
                    config.simulation.boundary_shape,
                    config.simulation.radius,
                    config.simulation.center,
                )?;
                Ok::<_, anyhow::Error>(Arc::new(Mutex::new(renderer)))
            })
            .transpose()?
    } else {
        None
    };
    if config.live.start_step > 0 {
        if config.simulation.compute_backend == ComputeBackend::Gpu
            && config.simulation.render_backend == RenderBackend::GpuRender
            && gpu_renderer.is_some()
        {
            engine.evolve_resident(
                &mut embedding,
                config.live.start_step,
                config.simulation.alpha,
            )?;
        } else {
            engine.evolve(
                &mut embedding,
                config.live.start_step,
                config.simulation.alpha,
            )?;
        }
    }
    if config.simulation.compute_backend == ComputeBackend::Gpu
        && config.simulation.render_backend == RenderBackend::GpuRender
        && gpu_renderer.is_some()
    {
        engine.ensure_gpu_positions_uploaded(&embedding)?;
    }

    Ok(SimulationState {
        embedding,
        engine,
        render_cache,
        gpu_renderer,
        base_world_bounds,
        view_bounds: base_world_bounds,
        current_step: config.live.start_step,
        running: false,
        last_tick: Instant::now(),
        run_started_at: None,
        elapsed_runtime: Duration::ZERO,
    })
}

fn build_panel_cache(config: &ViewerConfig) -> Result<PanelCache> {
    let row_widths =
        capped_alternating_row_widths(config.simulation.width, config.simulation.height)
            .context("invalid width/height for capped alternating layout")?;
    let graph = HexGraph::from_row_widths(row_widths)?;
    let render_cache = GraphRenderCache::new(&graph);
    let mut embedding = HexGraphEmbedding::new(
        graph,
        config.simulation.radius,
        config.simulation.center,
        Some(config.simulation.seed),
        config.simulation.boundary_shape,
        config.simulation.boundary_shape_options,
    )?;
    let mut engine = ComputeEngine::new(config.simulation.compute_backend, &embedding)?;

    let mut indexed_steps: Vec<(usize, usize)> = config
        .panel
        .step_counts
        .iter()
        .copied()
        .enumerate()
        .collect();
    indexed_steps.sort_by_key(|&(_, step)| step);

    let mut snapshots = vec![None; config.panel.step_counts.len()];
    let mut current_step = 0usize;
    for (idx, step) in indexed_steps {
        if step > current_step {
            engine.evolve(&mut embedding, step - current_step, config.simulation.alpha)?;
            current_step = step;
        }
        snapshots[idx] = Some(PanelSnapshot {
            step,
            snapshot: MeshSnapshot::from_embedding(&embedding),
        });
    }

    let panels = snapshots
        .into_iter()
        .map(|snapshot| snapshot.context("missing panel snapshot"))
        .collect::<Result<Vec<_>>>()?;

    Ok(PanelCache {
        render_cache,
        panels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputeBackend;
    use crate::config::ViewerConfig;

    #[test]
    fn panel_snapshots_generate() {
        let mut config = ViewerConfig::default();
        config.panel.step_counts = vec![0, 1, 5];
        let cache = build_panel_cache(&config).unwrap();
        assert_eq!(cache.panels.len(), 3);
        assert_eq!(cache.panels[0].step, 0);
        assert_eq!(cache.panels[2].step, 5);
    }

    #[test]
    fn cpu_backend_switch_builds() {
        let mut config = ViewerConfig::default();
        for backend in [ComputeBackend::CpuSync, ComputeBackend::CpuParallel] {
            config.simulation.compute_backend = backend;
            let state = build_live_state(&config, None).unwrap();
            assert_eq!(state.engine.backend(), backend);
        }
    }
}
