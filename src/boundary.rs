use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::str::FromStr;

use anyhow::{Result, bail};

use crate::Vec2;
use crate::hexgraph::HexGraph;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryShape {
    Circle,
    Ellipse,
    Triangle,
    Square,
    Diamond,
    Hexagon,
}

impl FromStr for BoundaryShape {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "circle" => Ok(Self::Circle),
            "ellipse" => Ok(Self::Ellipse),
            "triangle" => Ok(Self::Triangle),
            "square" => Ok(Self::Square),
            "diamond" => Ok(Self::Diamond),
            "hexagon" => Ok(Self::Hexagon),
            _ => bail!("unknown boundary shape {s:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryShapeOptions {
    pub clockwise: bool,
    pub aspect: f32,
    pub rotation: f32,
}

impl Default for BoundaryShapeOptions {
    fn default() -> Self {
        Self {
            clockwise: true,
            aspect: 0.65,
            rotation: 0.0,
        }
    }
}

fn rotate_point([x, y]: Vec2, rotation: f32) -> Vec2 {
    [
        x * rotation.cos() - y * rotation.sin(),
        x * rotation.sin() + y * rotation.cos(),
    ]
}

pub fn canonical_polygon_vertices(shape: BoundaryShape) -> Option<Vec<Vec2>> {
    match shape {
        BoundaryShape::Triangle => Some(vec![
            [0.0, 1.0],
            [-(3.0f32).sqrt() / 2.0, -0.5],
            [(3.0f32).sqrt() / 2.0, -0.5],
        ]),
        BoundaryShape::Square => Some(vec![[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]),
        BoundaryShape::Diamond => Some(vec![[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]]),
        BoundaryShape::Hexagon => Some(
            (0..6)
                .map(|m| {
                    let theta = PI / 2.0 + 2.0 * PI * m as f32 / 6.0;
                    [theta.cos(), theta.sin()]
                })
                .collect(),
        ),
        BoundaryShape::Circle | BoundaryShape::Ellipse => None,
    }
}

pub fn shape_polygon_vertices(
    shape: BoundaryShape,
    radius: f32,
    center: Vec2,
    options: BoundaryShapeOptions,
) -> Option<Vec<Vec2>> {
    let mut vertices = canonical_polygon_vertices(shape)?;
    if options.rotation != 0.0 {
        vertices = vertices
            .into_iter()
            .map(|xy| rotate_point(xy, options.rotation))
            .collect();
    }
    Some(
        vertices
            .into_iter()
            .map(|[x, y]| [center[0] + radius * x, center[1] + radius * y])
            .collect(),
    )
}

fn point_in_convex_polygon(point: Vec2, polygon: &[Vec2]) -> bool {
    if polygon.len() < 3 {
        return false;
    }

    let mut sign = 0.0f32;
    for idx in 0..polygon.len() {
        let a = polygon[idx];
        let b = polygon[(idx + 1) % polygon.len()];
        let edge = [b[0] - a[0], b[1] - a[1]];
        let rel = [point[0] - a[0], point[1] - a[1]];
        let cross = edge[0] * rel[1] - edge[1] * rel[0];
        if cross.abs() < 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign.signum() {
            return false;
        }
    }
    true
}

pub fn shape_contains_point(
    shape: BoundaryShape,
    radius: f32,
    center: Vec2,
    options: BoundaryShapeOptions,
    point: Vec2,
) -> bool {
    let rel = [point[0] - center[0], point[1] - center[1]];
    let unrot = if options.rotation != 0.0 {
        rotate_point(rel, -options.rotation)
    } else {
        rel
    };

    match shape {
        BoundaryShape::Circle => {
            (unrot[0] * unrot[0] + unrot[1] * unrot[1]) <= radius * radius + 1e-6
        }
        BoundaryShape::Ellipse => {
            let a = radius.max(1e-6);
            let b = (radius * options.aspect).abs().max(1e-6);
            (unrot[0] / a).powi(2) + (unrot[1] / b).powi(2) <= 1.0 + 1e-6
        }
        BoundaryShape::Triangle
        | BoundaryShape::Square
        | BoundaryShape::Diamond
        | BoundaryShape::Hexagon => {
            let polygon =
                shape_polygon_vertices(shape, radius, center, options).unwrap_or_default();
            point_in_convex_polygon(point, &polygon)
        }
    }
}

#[derive(Clone, Debug)]
pub struct HexGraphBoundary {
    pub graph: HexGraph,
    pub hw: Vec<(usize, usize)>,
    pub degrees: Vec<usize>,
    pub boundary_nodes: Vec<usize>,
    pub boundary_set: HashSet<usize>,
    pub boundary_mask_u32: Vec<u32>,
    pub max_h: usize,
    pub top: Vec<usize>,
    pub bottom: Vec<usize>,
    pub left: Vec<usize>,
    pub right: Vec<usize>,
    pub ordered_boundary: Vec<usize>,
}

impl HexGraphBoundary {
    pub fn new(graph: HexGraph) -> Self {
        let hw: Vec<_> = (0..graph.num_nodes).map(|n| graph.node(n)).collect();
        let degrees: Vec<_> = (0..graph.num_nodes)
            .map(|n| graph.neighbors(n).len())
            .collect();

        let boundary_nodes: Vec<_> = degrees
            .iter()
            .enumerate()
            .filter_map(|(n, &d)| if d < 6 { Some(n) } else { None })
            .collect();
        let boundary_set: HashSet<_> = boundary_nodes.iter().copied().collect();

        let mut boundary_mask_u32 = vec![0u32; graph.num_nodes];
        for &n in &boundary_nodes {
            boundary_mask_u32[n] = 1;
        }

        let max_h = hw.iter().map(|(h, _)| *h).max().unwrap_or(0);
        let top: Vec<_> = hw
            .iter()
            .enumerate()
            .filter_map(|(n, (h, _))| if *h == 1 { Some(n) } else { None })
            .collect();
        let bottom: Vec<_> = hw
            .iter()
            .enumerate()
            .filter_map(|(n, (h, _))| if *h == max_h { Some(n) } else { None })
            .collect();
        let left: Vec<_> = hw
            .iter()
            .enumerate()
            .filter_map(|(n, (_, w))| if *w == 0 { Some(n) } else { None })
            .collect();
        let right: Vec<_> = hw
            .iter()
            .enumerate()
            .filter_map(|(n, (h, w))| {
                if *w == graph.row_width(*h) - 1 {
                    Some(n)
                } else {
                    None
                }
            })
            .collect();

        let ordered_boundary =
            Self::compute_ordered_boundary_impl(&hw, &boundary_nodes, &boundary_set);

        Self {
            graph,
            hw,
            degrees,
            boundary_nodes,
            boundary_set,
            boundary_mask_u32,
            max_h,
            top,
            bottom,
            left,
            right,
            ordered_boundary,
        }
    }

    fn compute_ordered_boundary_impl(
        hw: &[(usize, usize)],
        boundary_nodes: &[usize],
        boundary_set: &HashSet<usize>,
    ) -> Vec<usize> {
        let mut rows: HashMap<usize, Vec<usize>> = HashMap::new();
        for &n in boundary_nodes {
            let (h, _) = hw[n];
            rows.entry(h).or_default().push(n);
        }

        for row_nodes in rows.values_mut() {
            row_nodes.sort_by_key(|&n| hw[n].1);
        }

        let top_h = *rows.keys().min().unwrap();
        let bottom_h = *rows.keys().max().unwrap();

        let top = rows.get(&top_h).cloned().unwrap_or_default();
        let mut right = Vec::new();
        for h in (top_h + 1)..bottom_h {
            if let Some(row_nodes) = rows.get(&h) {
                right.extend(row_nodes.iter().skip(1).copied());
            }
        }
        let mut bottom = rows.get(&bottom_h).cloned().unwrap_or_default();
        bottom.reverse();
        let mut left = Vec::new();
        for h in ((top_h + 1)..bottom_h).rev() {
            if let Some(row_nodes) = rows.get(&h) {
                if let Some(&first) = row_nodes.first() {
                    left.push(first);
                }
            }
        }

        let raw = top.into_iter().chain(right).chain(bottom).chain(left);
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for n in raw {
            if boundary_set.contains(&n) && seen.insert(n) {
                out.push(n);
            }
        }

        if seen != *boundary_set {
            let mut missing: Vec<_> = boundary_set.difference(&seen).copied().collect();
            missing.sort_by_key(|&n| hw[n]);
            out.extend(missing);
        }

        out
    }

    fn boundary_phase(j: usize, k: usize, clockwise: bool) -> f32 {
        let phase = j as f32 / k as f32;
        if clockwise { 1.0 - phase } else { phase }
    }

    fn polygon_positions(
        &self,
        vertices: &[Vec2],
        radius: f32,
        center: Vec2,
        clockwise: bool,
    ) -> Vec<Vec2> {
        let k = self.ordered_boundary.len();
        if k == 0 {
            return Vec::new();
        }

        let scaled_vertices: Vec<_> = vertices
            .iter()
            .map(|[x, y]| [center[0] + radius * x, center[1] + radius * y])
            .collect();
        let edge_count = scaled_vertices.len();

        self.ordered_boundary
            .iter()
            .enumerate()
            .map(|(j, _)| {
                let phase = Self::boundary_phase(j, k, clockwise);
                let edge_pos = phase * edge_count as f32;
                let edge_idx = edge_pos.floor() as usize;
                let edge_idx = edge_idx.min(edge_count - 1);
                let local_t = edge_pos - edge_idx as f32;
                let [x1, y1] = scaled_vertices[edge_idx];
                let [x2, y2] = scaled_vertices[(edge_idx + 1) % edge_count];
                [
                    (1.0 - local_t) * x1 + local_t * x2,
                    (1.0 - local_t) * y1 + local_t * y2,
                ]
            })
            .collect()
    }

    pub fn shape_positions(
        &self,
        shape: BoundaryShape,
        radius: f32,
        center: Vec2,
        options: BoundaryShapeOptions,
    ) -> Result<Vec<Vec2>> {
        let k = self.ordered_boundary.len();
        if k == 0 {
            return Ok(Vec::new());
        }

        match shape {
            BoundaryShape::Circle => Ok(self
                .ordered_boundary
                .iter()
                .enumerate()
                .map(|(j, _)| {
                    let phase = Self::boundary_phase(j, k, options.clockwise);
                    let theta = PI / 2.0 + 2.0 * PI * phase + options.rotation;
                    [
                        center[0] + radius * theta.cos(),
                        center[1] + radius * theta.sin(),
                    ]
                })
                .collect()),
            BoundaryShape::Ellipse => Ok(self
                .ordered_boundary
                .iter()
                .enumerate()
                .map(|(j, _)| {
                    let phase = Self::boundary_phase(j, k, options.clockwise);
                    let theta = PI / 2.0 + 2.0 * PI * phase + options.rotation;
                    [
                        center[0] + radius * theta.cos(),
                        center[1] + radius * options.aspect * theta.sin(),
                    ]
                })
                .collect()),
            BoundaryShape::Triangle
            | BoundaryShape::Square
            | BoundaryShape::Diamond
            | BoundaryShape::Hexagon => {
                let mut vertices = canonical_polygon_vertices(shape).unwrap_or_default();
                if options.rotation != 0.0 {
                    vertices = vertices
                        .into_iter()
                        .map(|xy| rotate_point(xy, options.rotation))
                        .collect();
                }
                Ok(self.polygon_positions(&vertices, radius, center, options.clockwise))
            }
        }
    }
}
