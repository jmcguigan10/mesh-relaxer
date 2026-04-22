struct Params {
  num_nodes: u32,
  num_rows: u32,
  alpha: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> row_starts: array<u32>;
@group(0) @binding(2) var<storage, read> row_widths: array<u32>;
@group(0) @binding(3) var<storage, read> boundary_mask: array<u32>;
@group(0) @binding(4) var<storage, read> positions_in: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> positions_out: array<vec2<f32>>;

fn row_index_of(n: u32) -> u32 {
  var row: u32 = 0u;
  loop {
    if row + 1u >= params.num_rows || row_starts[row + 1u] > n {
      break;
    }
    row = row + 1u;
  }
  return row;
}

fn index_from_hw(row: u32, col: u32) -> u32 {
  return row_starts[row] + col;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if n >= params.num_nodes {
    return;
  }

  if boundary_mask[n] != 0u {
    positions_out[n] = positions_in[n];
    return;
  }

  let row = row_index_of(n);
  let this_width = row_widths[row];
  let wix = n - row_starts[row];

  var sum = vec2<f32>(0.0, 0.0);
  var count: f32 = 0.0;

  if wix > 0u {
    sum = sum + positions_in[index_from_hw(row, wix - 1u)];
    count = count + 1.0;
  }
  if wix + 1u < this_width {
    sum = sum + positions_in[index_from_hw(row, wix + 1u)];
    count = count + 1.0;
  }

  if row > 0u {
    let up_row = row - 1u;
    let up_width = row_widths[up_row];
    if up_width == this_width + 1u {
      sum = sum + positions_in[index_from_hw(up_row, wix)];
      count = count + 1.0;
      if wix + 1u < up_width {
        sum = sum + positions_in[index_from_hw(up_row, wix + 1u)];
        count = count + 1.0;
      }
    } else if up_width + 1u == this_width {
      if wix > 0u {
        sum = sum + positions_in[index_from_hw(up_row, wix - 1u)];
        count = count + 1.0;
      }
      if wix < up_width {
        sum = sum + positions_in[index_from_hw(up_row, wix)];
        count = count + 1.0;
      }
    }
  }

  if row + 1u < params.num_rows {
    let down_row = row + 1u;
    let down_width = row_widths[down_row];
    if down_width == this_width + 1u {
      sum = sum + positions_in[index_from_hw(down_row, wix)];
      count = count + 1.0;
      if wix + 1u < down_width {
        sum = sum + positions_in[index_from_hw(down_row, wix + 1u)];
        count = count + 1.0;
      }
    } else if down_width + 1u == this_width {
      if wix > 0u {
        sum = sum + positions_in[index_from_hw(down_row, wix - 1u)];
        count = count + 1.0;
      }
      if wix < down_width {
        sum = sum + positions_in[index_from_hw(down_row, wix)];
        count = count + 1.0;
      }
    }
  }

  if count == 0.0 {
    positions_out[n] = positions_in[n];
    return;
  }

  let avg = sum / count;
  let old = positions_in[n];
  positions_out[n] = vec2<f32>(
    (1.0 - params.alpha) * old.x + params.alpha * avg.x,
    (1.0 - params.alpha) * old.y + params.alpha * avg.y,
  );
}
