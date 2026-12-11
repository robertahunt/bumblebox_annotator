//! ArUco candidate search for several detector parameter sets at once, with the candidates
//! OpenCV 4.13's cv2.aruco.ArucoDetector finds.
//!
//! The detector thresholds its image once per window size, follows every border in each
//! thresholded image, and keeps the borders that are roughly square. A bank of parameter sets
//! that differ only in threshold constant and largest window repeats many of those passes
//! (same window and constant) and repeats the window means for every constant. Here each window
//! mean arrives once (made by cv2.boxFilter, the call cv2.adaptiveThreshold itself makes), each
//! distinct pass is run once, and each parameter set is then assembled from its passes exactly
//! as the detector assembles it. Reading the squares' bits stays with OpenCV, in
//! core/aruco_fast.py.
//!
//! This is a port of parts of OpenCV 4.13.0, which is distributed under the Apache 2 licence
//! (https://github.com/opencv/opencv); see the notes at the top of each module.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

mod approx;
mod contours;
mod select;

/// One threshold pass: (index of its window's mean, floor of the threshold constant,
/// min perimeter in pixels, max perimeter in pixels, polygonalApproxAccuracyRate,
/// minCornerDistanceRate).
type PassSpec = (usize, i32, u32, u32, f64, f64);
/// One parameter set: (its passes in scale order, minMarkerDistanceRate, minDistanceToBorder,
/// minGroupDistance, dictionary marker size, markerBorderBits).
type SetSpec = (Vec<usize>, f64, i32, f32, i32, i32);

struct Scratch {
    binary: contours::Binary,
    pts: Vec<[i32; 2]>,
    poly: Vec<[i32; 2]>,
    stack: Vec<[i32; 2]>,
}

impl Scratch {
    fn new(w: usize, h: usize) -> Self {
        Scratch { binary: contours::Binary::new(w, h), pts: Vec::new(), poly: Vec::new(), stack: Vec::new() }
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn slice_of<'a>(b: &'a PyBuffer<u8>, len: usize, what: &str) -> PyResult<&'a [u8]> {
    if !b.is_c_contiguous() || b.item_count() != len {
        return Err(PyValueError::new_err(format!("{what}: expected {len} contiguous bytes, got {}", b.item_count())));
    }
    Ok(unsafe { std::slice::from_raw_parts(b.buf_ptr() as *const u8, len) })
}

/// The candidate squares of one pass, in the order the detector's _findMarkerContours lists
/// them (the order cv2.findContours returns borders: last met first).
fn pass_squares(src: &[u8], mean: &[u8], w: usize, h: usize, spec: &PassSpec, s: &mut Scratch) -> Vec<[i32; 8]> {
    let (_, idelta, min_per, max_per, accuracy, min_corner) = *spec;
    s.binary.binarize(src, mean, idelta);
    let longest = w.max(h) as i32;
    let mut out: Vec<[i32; 8]> = Vec::new();
    let Scratch { binary, pts, poly, stack } = s;
    binary.follow_all(min_per as usize, max_per as usize, pts, |border| {
        if let Some(q) = approx::square_of(border, accuracy, min_corner, longest, poly, stack) {
            out.push(q);
        }
    });
    out.reverse();
    out
}

/// search(src, width, height, means, passes, sets) -> one bytes object per parameter set.
///
/// src: the grey image, height x width uint8, contiguous. means: one array like src per window.
/// Each returned blob is 4-byte little-endian words: n, then per selected candidate its parent
/// index, depth, number of fall-back squares k, eight float32 corner coordinates, and k more
/// squares of eight float32 each.
#[pyfunction]
fn search<'py>(py: Python<'py>, src: PyBuffer<u8>, width: usize, height: usize, means: Vec<PyBuffer<u8>>,
               passes: Vec<PassSpec>, sets: Vec<SetSpec>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let len = width * height;
    if width == 0 || height == 0 {
        return Err(PyValueError::new_err("empty image"));
    }
    let src_s = slice_of(&src, len, "src")?;
    let mut mean_s = Vec::with_capacity(means.len());
    for m in &means {
        mean_s.push(slice_of(m, len, "mean")?);
    }
    for p in &passes {
        if p.0 >= mean_s.len() {
            return Err(PyValueError::new_err("pass refers to a missing mean"));
        }
    }
    for s in &sets {
        if s.0.iter().any(|&i| i >= passes.len()) {
            return Err(PyValueError::new_err("set refers to a missing pass"));
        }
    }
    let blobs: Vec<Vec<u8>> = py.allow_threads(|| {
        let mut scratch = Scratch::new(width, height);
        let squares: Vec<Vec<[i32; 8]>> =
            passes.iter().map(|p| pass_squares(src_s, mean_s[p.0], width, height, p, &mut scratch)).collect();
        let mut blobs = Vec::with_capacity(sets.len());
        let mut joined: Vec<[i32; 8]> = Vec::new();
        for (pass_ids, rate, border, group_distance, marker_size, border_bits) in &sets {
            joined.clear();
            for &i in pass_ids {
                joined.extend_from_slice(&squares[i]);
            }
            let params = select::SetParams {
                min_marker_distance_rate: *rate,
                min_distance_to_border: *border,
                min_group_distance: *group_distance,
                marker_size: *marker_size,
                marker_border_bits: *border_bits,
            };
            let selected = select::select(&joined, width as i32, height as i32, &params);
            let mut blob: Vec<u8> = Vec::with_capacity(4 + selected.len() * 44);
            blob.extend_from_slice(&(selected.len() as i32).to_le_bytes());
            for c in &selected {
                blob.extend_from_slice(&c.parent.to_le_bytes());
                blob.extend_from_slice(&c.depth.to_le_bytes());
                blob.extend_from_slice(&(c.close.len() as i32).to_le_bytes());
                for v in c.corners.iter() {
                    blob.extend_from_slice(&v.to_le_bytes());
                }
                for q in &c.close {
                    for v in q.iter() {
                        blob.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            blobs.push(blob);
        }
        blobs
    });
    Ok(blobs.iter().map(|b| PyBytes::new_bound(py, b)).collect())
}

// ---- the parts on their own, for scripts/test_aruco_fast.py ----

/// The binary image of a pass (height x width bytes, 0 or 1).
#[pyfunction]
fn threshold<'py>(py: Python<'py>, src: PyBuffer<u8>, mean: PyBuffer<u8>, width: usize, height: usize,
                  idelta: i32) -> PyResult<Bound<'py, PyBytes>> {
    let len = width * height;
    let (s, m) = (slice_of(&src, len, "src")?, slice_of(&mean, len, "mean")?);
    let mut binary = contours::Binary::new(width, height);
    binary.binarize(s, m, idelta);
    let mut out = Vec::with_capacity(len);
    for y in 0..height {
        out.extend(binary.row(y).iter().map(|&v| v as u8));
    }
    Ok(PyBytes::new_bound(py, &out))
}

/// The borders of a binary image (non-zero = set) with min_len <= points <= max_len, each as
/// int32 (x, y) pairs, in cv2.findContours(RETR_LIST, CHAIN_APPROX_NONE) order.
#[pyfunction]
fn borders<'py>(py: Python<'py>, binary: PyBuffer<u8>, width: usize, height: usize, min_len: usize,
                max_len: usize) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let b = slice_of(&binary, width * height, "binary")?;
    let mut binary = contours::Binary::new(width, height);
    binary.load(b);
    let mut pts = Vec::new();
    let mut found: Vec<Vec<[i32; 2]>> = Vec::new();
    binary.follow_all(min_len, max_len, &mut pts, |border| found.push(border.to_vec()));
    found.reverse();
    Ok(found.iter().map(|f| PyBytes::new_bound(py, bytes_of(f))).collect())
}

/// cv2.approxPolyDP(points, epsilon, True) for int32 (x, y) pairs; returns int32 pairs.
#[pyfunction]
fn approx_closed<'py>(py: Python<'py>, points: PyBuffer<i32>, epsilon: f64) -> PyResult<Bound<'py, PyBytes>> {
    let n = points.item_count() / 2;
    let p = unsafe { std::slice::from_raw_parts(points.buf_ptr() as *const [i32; 2], n) };
    let (mut dst, mut stack) = (Vec::new(), Vec::new());
    approx::approx_closed(p, epsilon, &mut dst, &mut stack);
    Ok(PyBytes::new_bound(py, bytes_of(&dst)))
}

/// cv2.isContourConvex for int32 (x, y) pairs.
#[pyfunction]
fn is_convex(points: PyBuffer<i32>) -> bool {
    let n = points.item_count() / 2;
    let p = unsafe { std::slice::from_raw_parts(points.buf_ptr() as *const [i32; 2], n) };
    approx::is_convex(p)
}

/// cv2.pointPolygonTest(quad, (x, y), False) for a quadrilateral of float32 corners.
#[pyfunction]
fn point_in_quad(quad: [f32; 8], x: f32, y: f32) -> i32 {
    select::point_in_quad(&quad, x, y)
}

#[pymodule]
fn aruco_candidates(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(threshold, m)?)?;
    m.add_function(wrap_pyfunction!(borders, m)?)?;
    m.add_function(wrap_pyfunction!(approx_closed, m)?)?;
    m.add_function(wrap_pyfunction!(is_convex, m)?)?;
    m.add_function(wrap_pyfunction!(point_in_quad, m)?)?;
    m.add("VERSION", 1)?;
    Ok(())
}
