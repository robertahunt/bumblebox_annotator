#!/usr/bin/env bash
# Build the compiled ArUco candidate search (native/aruco_candidates) for one Python and put it
# where core/aruco_fast.py looks for it: core/aruco_candidates.<so|pyd>.
#
#   native/build_aruco_candidates.sh [python]      (default: the python on PATH)
#
# Needs a Rust toolchain (cargo). The first build fetches the pyo3 crate unless it is already in
# cargo's cache; pass CARGO_FLAGS=--offline to forbid fetching. The module is tied to the Python
# minor version it was built for: build once per environment. Without it the tracker searches
# for tags with OpenCV alone, as before, with the same results.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${1:-python}"
export PYO3_PYTHON="$(command -v "$python")"
build="${ARUCO_CANDIDATES_TARGET:-$here/aruco_candidates/target}"
(cd "$here/aruco_candidates" && cargo build --release ${CARGO_FLAGS:-} --target-dir "$build")
case "$(uname -s)" in
  Darwin) lib="$build/release/libaruco_candidates.dylib"; ext="so" ;;
  MINGW*|MSYS*|CYGWIN*) lib="$build/release/aruco_candidates.dll"; ext="pyd" ;;
  *) lib="$build/release/libaruco_candidates.so"; ext="so" ;;
esac
cp "$lib" "$here/../core/aruco_candidates.$ext"
"$PYO3_PYTHON" -c "import sys; sys.path.insert(0, '$here/..'); from core import aruco_candidates as m; print('built core/aruco_candidates.$ext, version', m.VERSION)"
