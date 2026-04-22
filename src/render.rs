use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2 as EguiVec2};

use crate::Vec2;
use crate::boundary::BoundaryShape;
use crate::embedding::HexGraphEmbedding;
use crate::hexgraph::HexGraph;

#[derive(Clone, Debug)]
pub struct MeshSnapshot {
    pub positions: Vec<Vec2>,
    pub interior_nodes: Vec<usize>,
    pub ordered_boundary: Vec<usize>,
}

impl MeshSnapshot {
    pub fn from_embedding(embedding: &HexGraphEmbedding) -> Self {
        let (positions, interior_nodes, ordered_boundary) = embedding.export_render_snapshot();
        Self {
            positions,
            interior_nodes,
            ordered_boundary,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GraphRenderCache {
    pub edge_pairs: Vec<(usize, usize)>,
    pub edge_colors: Vec<Color32>,
}

impl GraphRenderCache {
    pub fn new(graph: &HexGraph) -> Self {
        let edge_pairs = edge_pairs(graph);
        let edge_colors = edge_colors(graph, &edge_pairs);
        Self {
            edge_pairs,
            edge_colors,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WorldBounds {
    pub x_bounds: [f32; 2],
    pub y_bounds: [f32; 2],
}

const BG_COLOR: Color32 = Color32::from_rgb(10, 14, 26);
const PANEL_COLOR: Color32 = Color32::from_rgb(15, 22, 42);
const INTERIOR_COLOR: Color32 = Color32::from_rgb(152, 160, 172);
const BOUNDARY_COLOR: Color32 = Color32::from_rgb(217, 176, 140);
const INTERIOR_STROKE: Color32 = Color32::from_rgb(6, 8, 12);
const NODE_STROKE: Color32 = Color32::from_rgb(13, 19, 40);
const TITLE_COLOR: Color32 = Color32::from_rgb(232, 238, 255);
const EDGE_STROKE_WIDTH: f32 = 1.7;

pub fn edge_pairs(graph: &HexGraph) -> Vec<(usize, usize)> {
    let mut drawn = std::collections::HashSet::new();
    let mut pairs = Vec::new();
    for n in 0..graph.num_nodes {
        for m in graph.neighbors(n) {
            let key = if n < m { (n, m) } else { (m, n) };
            if drawn.insert(key) {
                pairs.push(key);
            }
        }
    }
    pairs
}

pub fn edge_colors(_graph: &HexGraph, pairs: &[(usize, usize)]) -> Vec<Color32> {
    let edge_color = Color32::from_rgba_unmultiplied(150, 150, 150, 76);
    vec![edge_color; pairs.len()]
}

pub fn padded_bounds(positions: &[Vec2]) -> WorldBounds {
    let (mut x_min, mut x_max) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut y_min, mut y_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for [x, y] in positions {
        x_min = x_min.min(*x);
        x_max = x_max.max(*x);
        y_min = y_min.min(*y);
        y_max = y_max.max(*y);
    }
    let span = (x_max - x_min).max(y_max - y_min).max(1.0);
    let pad = span * 0.08;
    WorldBounds {
        x_bounds: [x_min - pad, x_max + pad],
        y_bounds: [y_min - pad, y_max + pad],
    }
}

fn padded_circle_bounds(radius: f32, center: Vec2) -> WorldBounds {
    let span = (2.0 * radius.abs()).max(1.0);
    let pad = span * 0.08;
    let extent = radius.abs() + pad;
    WorldBounds {
        x_bounds: [center[0] - extent, center[0] + extent],
        y_bounds: [center[1] - extent, center[1] + extent],
    }
}

pub fn initial_world_bounds(
    boundary_shape: BoundaryShape,
    radius: f32,
    center: Vec2,
    positions: &[Vec2],
) -> WorldBounds {
    match boundary_shape {
        BoundaryShape::Circle => padded_circle_bounds(radius, center),
        _ => padded_bounds(positions),
    }
}

pub fn plot_draw_rect(frame_rect: Rect) -> Rect {
    Rect::from_min_max(
        Pos2::new(frame_rect.left() + 12.0, frame_rect.top() + 30.0),
        Pos2::new(frame_rect.right() - 12.0, frame_rect.bottom() - 12.0),
    )
}

pub fn world_scale(rect: Rect, bounds: WorldBounds) -> f32 {
    let width = (bounds.x_bounds[1] - bounds.x_bounds[0]).max(1e-6);
    let height = (bounds.y_bounds[1] - bounds.y_bounds[0]).max(1e-6);
    let scale = (rect.width() / width).min(rect.height() / height);
    scale.max(1e-6)
}

pub fn screen_to_world(rect: Rect, bounds: WorldBounds, point: Pos2) -> Vec2 {
    let scale = world_scale(rect, bounds);
    let width = bounds.x_bounds[1] - bounds.x_bounds[0];
    let height = bounds.y_bounds[1] - bounds.y_bounds[0];
    let world_w = width * scale;
    let world_h = height * scale;
    let x_offset = rect.left() + 0.5 * (rect.width() - world_w);
    let y_offset = rect.top() + 0.5 * (rect.height() - world_h);
    [
        bounds.x_bounds[0] + (point.x - x_offset) / scale,
        bounds.y_bounds[1] - (point.y - y_offset) / scale,
    ]
}

fn to_screen(rect: Rect, bounds: WorldBounds, point: Vec2) -> Pos2 {
    let scale = world_scale(rect, bounds);
    let width = bounds.x_bounds[1] - bounds.x_bounds[0];
    let height = bounds.y_bounds[1] - bounds.y_bounds[0];
    let world_w = width * scale;
    let world_h = height * scale;
    let x_offset = rect.left() + 0.5 * (rect.width() - world_w);
    let y_offset = rect.top() + 0.5 * (rect.height() - world_h);

    let px = x_offset + (point[0] - bounds.x_bounds[0]) * scale;
    let py = y_offset + (bounds.y_bounds[1] - point[1]) * scale;
    Pos2::new(px, py)
}

pub fn paint_snapshot(
    painter: &egui::Painter,
    rect: Rect,
    render_cache: &GraphRenderCache,
    snapshot: &MeshSnapshot,
    title: &str,
    world_bounds: WorldBounds,
    show_nodes: bool,
) {
    painter.rect_filled(rect, 10.0, BG_COLOR);

    let title_rect = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.min.y + 26.0));
    painter.text(
        title_rect.center_top() + egui::vec2(0.0, 6.0),
        Align2::CENTER_TOP,
        title,
        FontId::proportional(14.0),
        TITLE_COLOR,
    );

    if snapshot.positions.is_empty() {
        return;
    }

    let draw_rect = plot_draw_rect(rect);
    painter.rect_filled(draw_rect, 8.0, PANEL_COLOR);

    let screen_positions: Vec<_> = snapshot
        .positions
        .iter()
        .copied()
        .map(|xy| to_screen(draw_rect, world_bounds, xy))
        .collect();

    for ((n, m), color) in render_cache
        .edge_pairs
        .iter()
        .zip(render_cache.edge_colors.iter())
    {
        let a = screen_positions[*n];
        let b = screen_positions[*m];
        painter.line_segment([a, b], Stroke::new(EDGE_STROKE_WIDTH, *color));
    }

    if show_nodes {
        for &n in &snapshot.interior_nodes {
            painter.circle_filled(screen_positions[n], 2.3, INTERIOR_COLOR.gamma_multiply(0.8));
            painter.circle_stroke(screen_positions[n], 2.3, Stroke::new(0.35, INTERIOR_STROKE));
        }

        for &n in &snapshot.ordered_boundary {
            painter.circle_filled(
                screen_positions[n],
                2.5,
                BOUNDARY_COLOR.gamma_multiply(0.82),
            );
            painter.circle_stroke(screen_positions[n], 2.5, Stroke::new(0.55, NODE_STROKE));
        }
    }
}

pub fn draw_snapshot(
    ui: &mut egui::Ui,
    render_cache: &GraphRenderCache,
    snapshot: &MeshSnapshot,
    title: &str,
    desired_size: EguiVec2,
    show_nodes: bool,
) {
    let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    paint_snapshot(
        &painter,
        rect,
        render_cache,
        snapshot,
        title,
        padded_bounds(&snapshot.positions),
        show_nodes,
    );
}
