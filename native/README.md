# Compiled parts

## aruco_candidates

The compiled half of the shared bee-crop tag search (`core/aruco_fast.py`): for one bee crop it
thresholds each distinct (window, constant) pass of a bank of ArUco parameter sets once, follows
the borders as `cv2.findContours` does, keeps the square ones as OpenCV's detector does, and
groups them per parameter set. It is a port of parts of OpenCV 4.13.0 (Apache 2 licence; see the
notes at the top of each file in `aruco_candidates/src/`). The tracker finds the same tags with or
without it; with it the tag search is several times faster.

Build it once per machine and Python environment, from the repository's top folder:

```bash
native/build_aruco_candidates.sh /path/to/env/bin/python
```

This needs a Rust toolchain (`cargo`). It was written and built with Rust 1.71; the one dependency,
`pyo3` 0.22.6, states Rust 1.63 as its minimum. The first build downloads `pyo3` unless cargo
already has it (`CARGO_FLAGS=--offline` forbids downloading). The result is
`core/aruco_candidates.so` (`.pyd` on Windows), which git ignores. It is tied to the Python minor
version it was built for.

Check it against OpenCV:

```bash
python scripts/test_aruco_fast.py
```

Without the built module those tests are skipped, and the tracker searches for tags with OpenCV's
detector alone, as before. With it, `MarkerDetector` still searches the first 12 bee crops of
every video and every 500th after both ways, and goes back to OpenCV's detector for the rest of
the video if anything differs (it logs a warning). Setting `BUMBLEBOX_ARUCO_SHARED_SEARCH=0` in
the environment turns the shared search off.

Only built and run on Apple silicon so far.
