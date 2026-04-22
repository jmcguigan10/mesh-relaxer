struct RenderUniform {
    world_bounds: vec4<f32>,
    viewport: vec4<f32>,
    _screen: vec4<f32>,
};

struct NodeStyle {
    fill: vec4<f32>,
    stroke: vec4<f32>,
    params: vec4<f32>,
};

struct EdgeOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

struct NodeOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) fill: vec4<f32>,
    @location(2) stroke: vec4<f32>,
    @location(3) radius: f32,
    @location(4) stroke_width: f32,
};

@group(0) @binding(0) var<uniform> u_render: RenderUniform;
@group(0) @binding(1) var<storage, read> positions: array<vec2<f32>>;

@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> edge_colors: array<vec4<f32>>;

@group(0) @binding(2) var<storage, read> node_indices: array<u32>;
@group(0) @binding(3) var<uniform> node_style: NodeStyle;

fn world_to_points(point: vec2<f32>) -> vec2<f32> {
    let x_min = u_render.world_bounds.x;
    let x_max = u_render.world_bounds.y;
    let y_min = u_render.world_bounds.z;
    let y_max = u_render.world_bounds.w;

    let viewport_min = u_render.viewport.xy;
    let viewport_size = u_render.viewport.zw;

    let width = max(x_max - x_min, 1e-6);
    let height = max(y_max - y_min, 1e-6);
    let scale = min(viewport_size.x / width, viewport_size.y / height);
    let world_w = width * scale;
    let world_h = height * scale;
    let x_offset = viewport_min.x + 0.5 * (viewport_size.x - world_w);
    let y_offset = viewport_min.y + 0.5 * (viewport_size.y - world_h);

    let px = x_offset + (point.x - x_min) * scale;
    let py = y_offset + (y_max - point.y) * scale;
    return vec2<f32>(px, py);
}

fn points_to_ndc(point_in_points: vec2<f32>) -> vec2<f32> {
    let viewport_min = u_render.viewport.xy;
    let viewport_size = max(u_render.viewport.zw, vec2<f32>(1e-6, 1e-6));
    let local = point_in_points - viewport_min;
    let x = 2.0 * local.x / viewport_size.x - 1.0;
    let y = 1.0 - 2.0 * local.y / viewport_size.y;
    return vec2<f32>(x, y);
}

const EDGE_HALF_WIDTH: f32 = 0.85;
const EDGE_QUAD: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 1.0),
);

@vertex
fn vs_edge(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> EdgeOut {
    let pair = edges[instance_index];
    let quad = EDGE_QUAD[vertex_index];
    let start = world_to_points(positions[pair.x]);
    let end = world_to_points(positions[pair.y]);
    let delta = end - start;
    let len = length(delta);
    var dir = vec2<f32>(1.0, 0.0);
    if (len > 1e-6) {
        dir = delta / len;
    }
    let normal = vec2<f32>(-dir.y, dir.x);
    let point = mix(start, end, quad.x) + normal * quad.y * EDGE_HALF_WIDTH;

    var out: EdgeOut;
    out.clip_position = vec4<f32>(points_to_ndc(point), 0.0, 1.0);
    out.color = edge_colors[instance_index];
    return out;
}

@fragment
fn fs_edge(in: EdgeOut) -> @location(0) vec4<f32> {
    return in.color;
}

const NODE_QUAD: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
);

@vertex
fn vs_node(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> NodeOut {
    let node_index = node_indices[instance_index];
    let center_point = world_to_points(positions[node_index]);
    let local = NODE_QUAD[vertex_index];
    let offset = local * node_style.params.x;

    var out: NodeOut;
    out.clip_position = vec4<f32>(points_to_ndc(center_point + offset), 0.0, 1.0);
    out.local = local;
    out.fill = node_style.fill;
    out.stroke = node_style.stroke;
    out.radius = node_style.params.x;
    out.stroke_width = node_style.params.y;
    return out;
}

@fragment
fn fs_node(in: NodeOut) -> @location(0) vec4<f32> {
    let dist = length(in.local);
    if (dist > 1.0) {
        discard;
    }

    let edge_threshold = 1.0 - in.stroke_width / max(in.radius, 1e-6);
    if (dist >= edge_threshold) {
        return in.stroke;
    }
    return in.fill;
}
