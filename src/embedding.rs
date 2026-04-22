use std::f32::consts::PI;

use anyhow::Result;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::Vec2;
use crate::boundary::{
    BoundaryShape, BoundaryShapeOptions, HexGraphBoundary, shape_polygon_vertices,
};
use crate::hexgraph::HexGraph;

#[derive(Clone, Debug)]
pub struct HexGraphEmbedding {
    pub graph: HexGraph,
    pub boundary: HexGraphBoundary,
    pub radius: f32,
    pub center: Vec2,
    pub boundary_shape: BoundaryShape,
    pub boundary_shape_options: BoundaryShapeOptions,
    pub positions: Vec<Vec2>,
    pub interior_nodes: Vec<usize>,
}

impl HexGraphEmbedding {
    pub fn new(
        graph: HexGraph,
        radius: f32,
        center: Vec2,
        seed: Option<u64>,
        boundary_shape: BoundaryShape,
        boundary_shape_options: BoundaryShapeOptions,
    ) -> Result<Self> {
        let boundary = HexGraphBoundary::new(graph.clone());
        let mut positions = vec![center; graph.num_nodes];
        let boundary_positions =
            boundary.shape_positions(boundary_shape, radius, center, boundary_shape_options)?;

        for (&n, &xy) in boundary
            .ordered_boundary
            .iter()
            .zip(boundary_positions.iter())
        {
            positions[n] = xy;
        }

        let interior_nodes: Vec<_> = (0..graph.num_nodes)
            .filter(|n| !boundary.boundary_set.contains(n))
            .collect();

        let mut this = Self {
            graph,
            boundary,
            radius,
            center,
            boundary_shape,
            boundary_shape_options,
            positions,
            interior_nodes,
        };
        this.initialize_interior_random(seed);
        Ok(this)
    }

    pub fn export_render_snapshot(&self) -> (Vec<Vec2>, Vec<usize>, Vec<usize>) {
        (
            self.positions.clone(),
            self.interior_nodes.clone(),
            self.boundary.ordered_boundary.clone(),
        )
    }

    fn random_point_in_disk<R: Rng>(rng: &mut R) -> Vec2 {
        let theta = rng.gen_range(0.0..(2.0 * PI));
        let r = rng.gen_range(0.0..1.0f32).sqrt();
        [r * theta.cos(), r * theta.sin()]
    }

    fn sample_point_in_triangle<R: Rng>(rng: &mut R, a: Vec2, b: Vec2, c: Vec2) -> Vec2 {
        let u = rng.gen_range(0.0..1.0f32);
        let v = rng.gen_range(0.0..1.0f32);
        let su = u.sqrt();
        let w0 = 1.0 - su;
        let w1 = su * (1.0 - v);
        let w2 = su * v;
        [
            w0 * a[0] + w1 * b[0] + w2 * c[0],
            w0 * a[1] + w1 * b[1] + w2 * c[1],
        ]
    }

    fn triangle_area(a: Vec2, b: Vec2, c: Vec2) -> f32 {
        0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
    }

    fn random_point_in_shape<R: Rng>(
        rng: &mut R,
        shape: BoundaryShape,
        center: Vec2,
        radius: f32,
        options: BoundaryShapeOptions,
    ) -> Vec2 {
        match shape {
            BoundaryShape::Circle => {
                let [x, y] = Self::random_point_in_disk(rng);
                [center[0] + radius * x, center[1] + radius * y]
            }
            BoundaryShape::Ellipse => {
                let [x, y] = Self::random_point_in_disk(rng);
                let scaled = [radius * x, radius * options.aspect * y];
                let rotated = if options.rotation != 0.0 {
                    [
                        scaled[0] * options.rotation.cos() - scaled[1] * options.rotation.sin(),
                        scaled[0] * options.rotation.sin() + scaled[1] * options.rotation.cos(),
                    ]
                } else {
                    scaled
                };
                [center[0] + rotated[0], center[1] + rotated[1]]
            }
            BoundaryShape::Triangle
            | BoundaryShape::Square
            | BoundaryShape::Diamond
            | BoundaryShape::Hexagon => {
                let polygon = shape_polygon_vertices(shape, radius, center, options)
                    .unwrap_or_else(|| vec![center]);
                let mut cumulative = Vec::with_capacity(polygon.len());
                let mut total_area = 0.0f32;
                for idx in 0..polygon.len() {
                    let a = center;
                    let b = polygon[idx];
                    let c = polygon[(idx + 1) % polygon.len()];
                    total_area += Self::triangle_area(a, b, c);
                    cumulative.push(total_area);
                }
                let target = rng.gen_range(0.0..total_area.max(1e-6));
                let triangle_idx = cumulative
                    .iter()
                    .position(|&area| target <= area)
                    .unwrap_or(0);
                let b = polygon[triangle_idx];
                let c = polygon[(triangle_idx + 1) % polygon.len()];
                Self::sample_point_in_triangle(rng, center, b, c)
            }
        }
    }

    pub fn initialize_interior_random(&mut self, seed: Option<u64>) {
        match seed {
            Some(seed) => {
                let mut rng = StdRng::seed_from_u64(seed);
                for &n in &self.interior_nodes {
                    self.positions[n] = Self::random_point_in_shape(
                        &mut rng,
                        self.boundary_shape,
                        self.center,
                        self.radius,
                        self.boundary_shape_options,
                    );
                }
            }
            None => {
                let mut rng = rand::thread_rng();
                for &n in &self.interior_nodes {
                    self.positions[n] = Self::random_point_in_shape(
                        &mut rng,
                        self.boundary_shape,
                        self.center,
                        self.radius,
                        self.boundary_shape_options,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryShape, BoundaryShapeOptions, shape_contains_point};

    fn sample_graph() -> HexGraph {
        HexGraph::from_row_widths(vec![4, 5, 6, 5, 6, 5, 4]).unwrap()
    }

    #[test]
    fn interior_initialization_stays_inside_selected_shape() {
        let shapes = [
            (BoundaryShape::Circle, BoundaryShapeOptions::default()),
            (
                BoundaryShape::Ellipse,
                BoundaryShapeOptions {
                    aspect: 0.35,
                    rotation: 0.4,
                    ..Default::default()
                },
            ),
            (
                BoundaryShape::Triangle,
                BoundaryShapeOptions {
                    rotation: 0.2,
                    ..Default::default()
                },
            ),
            (
                BoundaryShape::Square,
                BoundaryShapeOptions {
                    rotation: 0.25,
                    ..Default::default()
                },
            ),
            (BoundaryShape::Diamond, BoundaryShapeOptions::default()),
            (
                BoundaryShape::Hexagon,
                BoundaryShapeOptions {
                    rotation: 0.1,
                    ..Default::default()
                },
            ),
        ];

        for (shape, options) in shapes {
            let embedding =
                HexGraphEmbedding::new(sample_graph(), 3.0, [0.0, 0.0], Some(17), shape, options)
                    .unwrap();
            for &n in &embedding.interior_nodes {
                assert!(
                    shape_contains_point(shape, 3.0, [0.0, 0.0], options, embedding.positions[n]),
                    "node {n} escaped {shape:?}"
                );
            }
        }
    }
}
