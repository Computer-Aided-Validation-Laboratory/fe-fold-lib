#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-$(nproc)}"

echo "==> Building CGAL worker from pinned submodule (third_party/cgal)"
cmake -S "${ROOT}/native" -B "${ROOT}/build/native" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/native" --parallel "${JOBS}"

echo "==> Building msolve from pinned submodule (third_party/msolve)"
MSOLVE_SRC="${ROOT}/third_party/msolve"
MSOLVE_BUILD="${ROOT}/build/msolve-build"
MSOLVE_PREFIX="${ROOT}/build/msolve"

(
    cd "${MSOLVE_SRC}"
    if [[ ! -x configure ]]; then
        ./autogen.sh
    fi
)
mkdir -p "${MSOLVE_BUILD}"
(
    cd "${MSOLVE_BUILD}"
    "${MSOLVE_SRC}/configure" --prefix="${MSOLVE_PREFIX}"
    make -j"${JOBS}"
    make install
)

echo "==> Recording submodule provenance in build/native/native_build.json"
CGAL_COMMIT="$(git -C "${ROOT}/third_party/cgal" rev-parse HEAD)"
MSOLVE_COMMIT="$(git -C "${ROOT}/third_party/msolve" rev-parse HEAD)"
CXX_VERSION="$(c++ --version | head -n 1)"

cat > "${ROOT}/build/native/native_build.json" <<EOF
{
  "cgal_submodule_commit": "${CGAL_COMMIT}",
  "msolve_submodule_commit": "${MSOLVE_COMMIT}",
  "cxx": "${CXX_VERSION}",
  "cgal_binary": "build/native/fe-fold-cgal",
  "msolve_binary": "build/msolve/bin/msolve"
}
EOF

echo "==> Done:"
echo "  CGAL:   ${ROOT}/build/native/fe-fold-cgal"
echo "  msolve: ${ROOT}/build/msolve/bin/msolve"
