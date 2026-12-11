//! The square test of OpenCV's ArUco detector for one border: polygon approximation, convexity
//! and corner spacing.
//!
//! approx_closed and is_convex follow cv::approxPolyDP (closed curves of integer points) and
//! cv::isContourConvex in OpenCV 4.13.0 (modules/imgproc/src/approx.cpp and convhull.cpp)
//! statement by statement: the same loops, comparisons and double arithmetic, so the same
//! corners. OpenCV is distributed under the Apache 2 licence; those two files also carry the
//! Intel License Agreement notice (Copyright (C) 2000, Intel Corporation). scripts/test_aruco_fast.py
//! compares both with OpenCV on real borders.

type Pt = [i32; 2];

/// cv::approxPolyDP(src, dst, epsilon, closed = true) for integer points.
/// `stack` is scratch space; `dst` receives the polygon.
pub fn approx_closed(src: &[Pt], epsilon: f64, dst: &mut Vec<Pt>, stack: &mut Vec<[i32; 2]>) {
    dst.clear();
    stack.clear();
    let count = src.len() as i32;
    if count == 0 {
        return;
    }
    let eps = epsilon * epsilon;
    let mut slice = [0i32, 0i32]; // [start, end]
    let mut right_slice = [0i32, 0i32];
    let mut start_pt: Pt = [-1000000, -1000000];
    let mut pos: i32 = 0;
    let mut le_eps = false;

    // 1. Find approximately two farthest points of the contour
    for _ in 0..3 {
        let mut max_dist = 0f64;
        pos = (pos + right_slice[0]) % count;
        start_pt = src[pos as usize];
        pos += 1;
        if pos >= count {
            pos = 0;
        }
        for j in 1..count {
            let pt = src[pos as usize];
            pos += 1;
            if pos >= count {
                pos = 0;
            }
            let dx = (pt[0] - start_pt[0]) as f64;
            let dy = (pt[1] - start_pt[1]) as f64;
            let dist = dx * dx + dy * dy;
            if dist > max_dist {
                max_dist = dist;
                right_slice[0] = j;
            }
        }
        le_eps = max_dist <= eps;
    }

    // 2. initialize the stack
    if !le_eps {
        slice[0] = pos % count;
        right_slice[1] = slice[0];
        right_slice[0] = (right_slice[0] + slice[0]) % count;
        slice[1] = right_slice[0];
        stack.push(right_slice);
        stack.push(slice);
    } else {
        dst.push(start_pt);
    }

    // 3. run recursive process
    while let Some(top) = stack.pop() {
        slice = top;
        let end_pt = src[slice[1] as usize];
        pos = slice[0];
        start_pt = src[pos as usize];
        pos += 1;
        if pos >= count {
            pos = 0;
        }
        if pos != slice[1] {
            let dx = (end_pt[0] - start_pt[0]) as f64;
            let dy = (end_pt[1] - start_pt[1]) as f64;
            let segment_len_2 = dx * dx + dy * dy;
            let mut max_dist_2_mul_segment_len_2 = 0f64;
            while pos != slice[1] {
                let pt = src[pos as usize];
                pos += 1;
                if pos >= count {
                    pos = 0;
                }
                let sx = pt[0] - start_pt[0];
                let sy = pt[1] - start_pt[1];
                let projection = sx as f64 * dx + sy as f64 * dy;
                let dist_2_mul_segment_len_2 = if projection < 0.0 {
                    (sx * sx + sy * sy) as f64 * segment_len_2
                } else if projection > segment_len_2 {
                    let ex = pt[0] - end_pt[0];
                    let ey = pt[1] - end_pt[1];
                    (ex * ex + ey * ey) as f64 * segment_len_2
                } else {
                    let dist = sy as f64 * dx - sx as f64 * dy;
                    dist * dist
                };
                if dist_2_mul_segment_len_2 > max_dist_2_mul_segment_len_2 {
                    max_dist_2_mul_segment_len_2 = dist_2_mul_segment_len_2;
                    right_slice[0] = (pos + count - 1) % count;
                }
            }
            le_eps = max_dist_2_mul_segment_len_2 <= eps * segment_len_2;
        } else {
            le_eps = true;
            start_pt = src[slice[0] as usize];
        }
        if le_eps {
            dst.push(start_pt);
        } else {
            right_slice[1] = slice[1];
            slice[1] = right_slice[0];
            stack.push(right_slice);
            stack.push(slice);
        }
    }

    // last stage: remove extra points on the [almost] straight lines
    let count = dst.len() as i32;
    let mut new_count = count;
    let mut pos = count - 1;
    let mut start_pt = dst[pos as usize];
    pos += 1;
    if pos >= count {
        pos = 0;
    }
    let mut wpos = pos;
    let mut pt = dst[pos as usize];
    pos += 1;
    if pos >= count {
        pos = 0;
    }
    let mut i = 0;
    while i < count && new_count > 2 {
        let end_pt = dst[pos as usize];
        pos += 1;
        if pos >= count {
            pos = 0;
        }
        let dx = (end_pt[0] - start_pt[0]) as f64;
        let dy = (end_pt[1] - start_pt[1]) as f64;
        let dist = ((pt[0] - start_pt[0]) as f64 * dy - (pt[1] - start_pt[1]) as f64 * dx).abs();
        let successive_inner_product = ((pt[0] - start_pt[0]) * (end_pt[0] - pt[0])
            + (pt[1] - start_pt[1]) * (end_pt[1] - pt[1])) as f64;
        if dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0.0 && dy != 0.0 && successive_inner_product >= 0.0 {
            new_count -= 1;
            start_pt = end_pt;
            dst[wpos as usize] = start_pt;
            wpos += 1;
            if wpos >= count {
                wpos = 0;
            }
            pt = dst[pos as usize];
            pos += 1;
            if pos >= count {
                pos = 0;
            }
            i += 2;
            continue;
        }
        start_pt = pt;
        dst[wpos as usize] = start_pt;
        wpos += 1;
        if wpos >= count {
            wpos = 0;
        }
        pt = end_pt;
        i += 1;
    }
    dst.truncate(new_count as usize);
}

/// cv::isContourConvex for integer points.
pub fn is_convex(p: &[Pt]) -> bool {
    let n = p.len();
    if n == 0 {
        return false;
    }
    let mut prev_pt = p[(n - 2 + n) % n];
    let mut cur_pt = p[n - 1];
    let mut dx0 = cur_pt[0] - prev_pt[0];
    let mut dy0 = cur_pt[1] - prev_pt[1];
    let mut orientation = 0;
    for i in 0..n {
        prev_pt = cur_pt;
        cur_pt = p[i];
        let dx = cur_pt[0] - prev_pt[0];
        let dy = cur_pt[1] - prev_pt[1];
        let dxdy0 = dx.wrapping_mul(dy0);
        let dydx0 = dy.wrapping_mul(dx0);
        orientation |= if dydx0 > dxdy0 { 1 } else if dydx0 < dxdy0 { 2 } else { 3 };
        if orientation == 3 {
            return false;
        }
        dx0 = dx;
        dy0 = dy;
    }
    true
}

/// The square test of the detector's _findMarkerContours for one border that is already within
/// the perimeter limits: Some(corners) if the border approximates to a convex quadrilateral
/// whose corners are far enough apart. `longest_side` is max(image columns, image rows).
pub fn square_of(border: &[Pt], accuracy_rate: f64, min_corner_distance_rate: f64, longest_side: i32,
                 poly: &mut Vec<Pt>, stack: &mut Vec<[i32; 2]>) -> Option<[i32; 8]> {
    approx_closed(border, border.len() as f64 * accuracy_rate, poly, stack);
    if poly.len() != 4 || !is_convex(poly) {
        return None;
    }
    let mut min_dist_sq = (longest_side.wrapping_mul(longest_side)) as f64;
    for j in 0..4 {
        let a = poly[j];
        let b = poly[(j + 1) % 4];
        let d = (a[0] - b[0]) as f64 * (a[0] - b[0]) as f64 + (a[1] - b[1]) as f64 * (a[1] - b[1]) as f64;
        if d < min_dist_sq {
            min_dist_sq = d;
        }
    }
    let min_corner_distance_pixels = border.len() as f64 * min_corner_distance_rate;
    if min_dist_sq < min_corner_distance_pixels * min_corner_distance_pixels {
        return None;
    }
    Some([poly[0][0], poly[0][1], poly[1][0], poly[1][1], poly[2][0], poly[2][1], poly[3][0], poly[3][1]])
}
