#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-$(nproc)}"

echo "==> Building CGAL worker from pinned submodule (third_party/cgal)"
cmake -S "${ROOT}/native" -B "${ROOT}/build/cgal" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "${ROOT}/build/cgal" --parallel "${JOBS}"

echo "==> Building msolve from pinned submodule (third_party/msolve)"
MSOLVE_SRC="${ROOT}/third_party/msolve"
MSOLVE_PREFIX="${ROOT}/build/msolve"
MSOLVE_BUILD="$(mktemp -d)"
trap 'rm -rf "${MSOLVE_BUILD}"' EXIT

(
    cd "${MSOLVE_SRC}"
    if [[ ! -x configure ]]; then
        ./autogen.sh
    fi
)
(
    cd "${MSOLVE_BUILD}"
    "${MSOLVE_SRC}/configure" --prefix="${MSOLVE_PREFIX}"
    make -j"${JOBS}"
    make install
)

echo "==> Recording submodule provenance in build/cgal/native_build.json"
CGAL_COMMIT="$(git -C "${ROOT}/third_party/cgal" rev-parse HEAD)"
MSOLVE_COMMIT="$(git -C "${ROOT}/third_party/msolve" rev-parse HEAD)"
CXX_VERSION="$(c++ --version | head -n 1)"

cat > "${ROOT}/build/cgal/native_build.json" <<EOF
{
  "cgal_submodule_commit": "${CGAL_COMMIT}",
  "msolve_submodule_commit": "${MSOLVE_COMMIT}",
  "cxx": "${CXX_VERSION}",
  "cgal_binary": "build/cgal/fe-fold-cgal",
  "msolve_binary": "build/msolve/bin/msolve"
}
EOF

echo "==> Done:"
echo "  CGAL:   ${ROOT}/build/cgal/fe-fold-cgal"
echo "  msolve: ${ROOT}/build/msolve/bin/msolve"
