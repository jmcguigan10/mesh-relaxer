use anyhow::{Result, bail};

pub fn validate_width_nodes(num_nodes: usize, width: usize) -> bool {
    if num_nodes < width {
        return false;
    }

    (num_nodes - width) % (2 * width + 1) == 0
}

pub fn validate_row_widths(row_widths: &[usize]) -> bool {
    if row_widths.is_empty() || row_widths.iter().any(|&w| w < 1) {
        return false;
    }

    row_widths
        .windows(2)
        .all(|window| window[0].abs_diff(window[1]) == 1)
}

pub fn alternating_row_widths(num_nodes: usize, width: usize) -> Option<Vec<usize>> {
    if !validate_width_nodes(num_nodes, width) {
        return None;
    }

    let pair_count = (num_nodes - width) / (2 * width + 1);
    let height = 2 * pair_count + 1;
    Some(
        (1..=height)
            .map(|hix| if hix % 2 == 1 { width } else { width + 1 })
            .collect(),
    )
}

pub fn capped_alternating_row_widths(width: usize, height: usize) -> Option<Vec<usize>> {
    if width < 2 || height < 3 || height % 2 == 0 {
        return None;
    }

    Some(
        std::iter::once(width - 1)
            .chain((0..(height - 2)).map(|i| width + (i % 2)))
            .chain(std::iter::once(width - 1))
            .collect(),
    )
}

#[derive(Clone, Debug)]
pub struct HexGraph {
    pub num_nodes: usize,
    pub width: usize,
    pub row_widths: Vec<usize>,
    pub row_starts: Vec<usize>,
    pub height: usize,
}

impl HexGraph {
    pub fn new_legacy(num_nodes: usize, width: usize) -> Result<Self> {
        let row_widths = alternating_row_widths(num_nodes, width)
            .ok_or_else(|| anyhow::anyhow!("invalid legacy graph parameters"))?;
        Self::from_row_widths_with_width(row_widths, width)
    }

    pub fn from_row_widths(row_widths: Vec<usize>) -> Result<Self> {
        let width = row_widths.iter().copied().min().unwrap_or(0);
        Self::from_row_widths_with_width(row_widths, width)
    }

    pub fn from_row_widths_with_width(row_widths: Vec<usize>, width: usize) -> Result<Self> {
        if !validate_row_widths(&row_widths) {
            bail!(
                "row_widths must be non-empty, positive, and adjacent rows must differ by exactly 1"
            );
        }

        let inferred_width = row_widths.iter().copied().min().unwrap_or(0);
        if width != inferred_width {
            bail!("width must equal the minimum row width");
        }

        let mut row_starts = Vec::with_capacity(row_widths.len());
        let mut total = 0usize;
        for &row_width in &row_widths {
            row_starts.push(total);
            total += row_width;
        }

        Ok(Self {
            num_nodes: total,
            width,
            height: row_widths.len(),
            row_widths,
            row_starts,
        })
    }

    pub fn row_width(&self, hix: usize) -> usize {
        self.row_widths[hix - 1]
    }

    pub fn row_start(&self, hix: usize) -> usize {
        self.row_starts[hix - 1]
    }

    pub fn node(&self, n: usize) -> (usize, usize) {
        let hix = self.row_starts.partition_point(|&start| start <= n);
        let wix = n - self.row_starts[hix - 1];
        (hix, wix)
    }

    pub fn index_from_hw(&self, hix: usize, wix: usize) -> usize {
        self.row_start(hix) + wix
    }

    pub fn neighbors(&self, n: usize) -> Vec<usize> {
        let (hix, wix) = self.node(n);
        let mut out = Vec::with_capacity(6);
        let this_width = self.row_width(hix);

        if wix > 0 {
            out.push(self.index_from_hw(hix, wix - 1));
        }
        if wix + 1 < this_width {
            out.push(self.index_from_hw(hix, wix + 1));
        }

        let up_h = hix.saturating_sub(1);
        if up_h >= 1 {
            let up_w = self.row_width(up_h);
            let up_cols = if up_w == this_width + 1 {
                vec![wix as isize, wix as isize + 1]
            } else if up_w + 1 == this_width {
                vec![wix as isize - 1, wix as isize]
            } else {
                Vec::new()
            };
            for up_col in up_cols {
                if (0..up_w as isize).contains(&up_col) {
                    out.push(self.index_from_hw(up_h, up_col as usize));
                }
            }
        }

        let down_h = hix + 1;
        if down_h <= self.height {
            let down_w = self.row_width(down_h);
            let down_cols = if down_w == this_width + 1 {
                vec![wix as isize, wix as isize + 1]
            } else if down_w + 1 == this_width {
                vec![wix as isize - 1, wix as isize]
            } else {
                Vec::new()
            };
            for down_col in down_cols {
                if (0..down_w as isize).contains(&down_col) {
                    out.push(self.index_from_hw(down_h, down_col as usize));
                }
            }
        }

        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn neighbors_delta(&self, n: usize) -> Vec<usize> {
        self.neighbors(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_neighbors() {
        let graph = HexGraph::from_row_widths(vec![4, 5, 6, 5, 6, 5, 4]).unwrap();
        assert_eq!(graph.num_nodes, 35);
        assert_eq!(graph.node(0), (1, 0));
        assert_eq!(graph.node(34), (7, 3));
        assert_eq!(graph.neighbors(10), vec![4, 5, 9, 11, 15, 16]);
    }

    #[test]
    fn capped_profile_builder() {
        assert_eq!(
            capped_alternating_row_widths(5, 7).unwrap(),
            vec![4, 5, 6, 5, 6, 5, 4]
        );
        assert!(capped_alternating_row_widths(5, 8).is_none());
    }
}
