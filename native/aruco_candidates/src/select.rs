//! What OpenCV's ArUco detector does with one parameter set's candidate squares before it reads
//! their bits: put each square's corners in clockwise order, group squares that are nearly the
//! same, keep the largest of each group (with the group's other distinct squares as fall-backs),
//! and work out which kept squares lie inside which.
//!
//! This follows _reorderCandidatesCorners, MarkerCandidateTree, getAverageDistance,
//! getAverageModuleSize, checkMarker1InMarker2 and ArucoDetectorImpl::filterTooCloseCandidates
//! in OpenCV 4.13.0 (modules/objdetect/src/aruco/aruco_detector.cpp) statement by statement,
//! with the same float (f32) arithmetic, for detectInvertedMarker = false. point_in_quad is
//! cv::pointPolygonTest (measureDist = false) for float points. OpenCV is distributed under the
//! Apache 2 licence. scripts/test_aruco_fast.py compares the detector's final answers.

pub type Quad = [f32; 8];

pub struct SetParams {
    pub min_marker_distance_rate: f64,
    pub min_distance_to_border: i32,
    pub min_group_distance: f32,
    pub marker_size: i32,
    pub marker_border_bits: i32,
}

pub struct Selected {
    pub corners: Quad,
    pub parent: i32,
    pub depth: i32,
    pub close: Vec<Quad>,
}

#[inline]
fn norm_l2_sqr(dx: f32, dy: f32) -> f32 {
    dx * dx + dy * dy
}

/// Sum of the four side lengths, accumulated in f32 in corner order.
fn side_sum(c: &Quad) -> f32 {
    let mut total = 0f32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        total += norm_l2_sqr(c[2 * i] - c[2 * j], c[2 * i + 1] - c[2 * j + 1]).sqrt();
    }
    total
}

/// getAverageDistance: root of the smallest mean squared corner distance over the four ways of
/// pairing the corners in order.
fn average_distance(m1: &Quad, m2: &Quad) -> f32 {
    let mut min_dist_sq = f32::MAX;
    for fc in 0..4 {
        let mut dist_sq = 0f32;
        for c in 0..4 {
            let mod_c = (c + fc) % 4;
            dist_sq += norm_l2_sqr(m1[2 * mod_c] - m2[2 * c], m1[2 * mod_c + 1] - m2[2 * c + 1]);
        }
        dist_sq /= 4.0;
        if dist_sq < min_dist_sq {
            min_dist_sq = dist_sq;
        }
    }
    min_dist_sq.sqrt()
}

fn average_module_size(c: &Quad, marker_size: i32, marker_border_bits: i32) -> f32 {
    let num_modules = marker_size + marker_border_bits * 2;
    side_sum(c) / (4.0f32 * num_modules as f32)
}

/// cv::pointPolygonTest(quad, (px, py), false): 1 inside, 0 on an edge, -1 outside.
pub fn point_in_quad(q: &Quad, px: f32, py: f32) -> i32 {
    let mut counter = 0;
    let mut v = (q[6], q[7]);
    for i in 0..4 {
        let v0 = v;
        v = (q[2 * i], q[2 * i + 1]);
        if (v0.1 <= py && v.1 <= py) || (v0.1 > py && v.1 > py) || (v0.0 < px && v.0 < px) {
            if py == v.1 && (px == v.0 || (py == v0.1 && ((v0.0 <= px && px <= v.0) || (v.0 <= px && px <= v0.0)))) {
                return 0;
            }
            continue;
        }
        let mut dist = (py - v0.1) as f64 * (v.0 - v0.0) as f64 - (px - v0.0) as f64 * (v.1 - v0.1) as f64;
        if dist == 0.0 {
            return 0;
        }
        if v.1 < v0.1 {
            dist = -dist;
        }
        counter += (dist > 0.0) as i32;
    }
    if counter % 2 == 0 { -1 } else { 1 }
}

fn marker1_in_marker2(m1: &Quad, m2: &Quad) -> bool {
    (0..4).all(|k| point_in_quad(m2, m1[2 * k], m1[2 * k + 1]) >= 0)
}

/// The detector's selected candidates for one parameter set, from its candidate squares in the
/// order its threshold passes produce them. `width`, `height`: the image searched.
pub fn select(squares: &[[i32; 8]], width: i32, height: i32, p: &SetParams) -> Vec<Selected> {
    // _reorderCandidatesCorners and MarkerCandidateTree
    let mut tree: Vec<(Quad, f32)> = Vec::with_capacity(squares.len());
    for s in squares {
        let mut c: Quad = [0.0; 8];
        for k in 0..8 {
            c[k] = s[k] as f32;
        }
        let dx1 = (c[2] - c[0]) as f64;
        let dy1 = (c[3] - c[1]) as f64;
        let dx2 = (c[4] - c[0]) as f64;
        let dy2 = (c[5] - c[1]) as f64;
        if dx1 * dy2 - dy1 * dx2 < 0.0 {
            c.swap(2, 6);
            c.swap(3, 7);
        }
        let perimeter = side_sum(&c);
        tree.push((c, perimeter));
    }
    // sort candidates from big to small (stable)
    tree.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let n = tree.len();
    let mut group_id = vec![-1i32; n];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut is_selected = vec![true; n];
    let rate = p.min_marker_distance_rate as f32;
    for i in 0..n {
        for j in i + 1..n {
            let min_dist = average_distance(&tree[i].0, &tree[j].0);
            if min_dist < tree[j].1 * rate {
                is_selected[i] = false;
                is_selected[j] = false;
                if group_id[i] < 0 && group_id[j] < 0 {
                    group_id[i] = groups.len() as i32;
                    group_id[j] = group_id[i];
                    groups.push(vec![i, j]);
                } else if group_id[i] > -1 && group_id[j] == -1 {
                    let group = group_id[i];
                    group_id[j] = group;
                    groups[group as usize].push(j);
                } else if group_id[j] > -1 && group_id[i] == -1 {
                    let group = group_id[j];
                    group_id[i] = group;
                    groups[group as usize].push(i);
                }
            }
        }
        if is_selected[i] {
            is_selected[i] = false;
            group_id[i] = groups.len() as i32;
            groups.push(vec![i]);
        }
    }

    let mut close: Vec<Vec<Quad>> = vec![Vec::new(); n];
    let border = p.min_distance_to_border as f32;
    let max_x = (width - 1 - p.min_distance_to_border) as f32;
    let max_y = (height - 1 - p.min_distance_to_border) as f32;
    for grouped in groups.iter_mut() {
        grouped.sort(); // largest first: the candidates are sorted by perimeter
        let first = grouped[0];
        let mut curr_id = first;
        let c = &tree[curr_id].0;
        let mut too_near_border = false;
        for k in 0..4 {
            if c[2 * k] < border || c[2 * k + 1] < border || c[2 * k] > max_x || c[2 * k + 1] > max_y {
                too_near_border = true;
                break;
            }
        }
        if too_near_border {
            continue;
        }
        is_selected[curr_id] = true;
        for &id in grouped.iter().skip(1) {
            let dist = average_distance(&tree[id].0, &tree[curr_id].0);
            let module_size = average_module_size(&tree[id].0, p.marker_size, p.marker_border_bits);
            if dist > p.min_group_distance * module_size {
                curr_id = id;
                close[first].push(tree[id].0);
            }
        }
    }

    let mut selected: Vec<Selected> = Vec::with_capacity(groups.len());
    for i in 0..n {
        if is_selected[i] {
            selected.push(Selected { corners: tree[i].0, parent: -1, depth: 0, close: std::mem::take(&mut close[i]) });
        }
    }
    // find hierarchy in the candidate tree
    for i in (0..selected.len()).rev() {
        for j in (0..i).rev() {
            if marker1_in_marker2(&selected[i].corners, &selected[j].corners) {
                selected[i].parent = j as i32;
                selected[j].depth = selected[j].depth.max(selected[i].depth + 1);
                break;
            }
        }
    }
    selected
}
