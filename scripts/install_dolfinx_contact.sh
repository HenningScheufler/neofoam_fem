#!/usr/bin/env bash
# Build dolfinx_contact (contact method "nitsche") into the active conda/pixi environment.
#
# The bindings exchange mesh and function objects with dolfinx, which works only when both use
# the same nanobind ABI: conda-forge's dolfinx 0.10 has ABI 16 (nanobind 2.9) and the stable
# Python ABI. The environment's own nanobind (for NeoFOAM) is newer and stays untouched.
set -euo pipefail

VERSION=v0.10.0  # follows the dolfinx version
NANOBIND=2.9.2
JOBS=${JOBS:-2}
PREFIX=${CONDA_PREFIX:?activate the environment first}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git clone --quiet --depth 1 --branch "$VERSION" \
    https://github.com/Wells-Group/asimov-contact.git "$work/src" 2>/dev/null
python -m pip install --quiet --no-deps --target "$work/nanobind" "nanobind==$NANOBIND"
python -m pip install --quiet "scikit-build-core>=0.10"

# the stable ABI, as dolfinx: needs the SABIModule component and the STABLE_ABI flag
sed -i -e 's/^find_package(Python COMPONENTS Interpreter Development REQUIRED)/find_package(Python COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)/' \
    -e '/^nanobind_add_module(/,/^ *cpp$/ s/^ *cpp$/  cpp STABLE_ABI/' "$work/src/python/CMakeLists.txt"
grep -q "cpp STABLE_ABI" "$work/src/python/CMakeLists.txt"
grep -q "Development.SABIModule" "$work/src/python/CMakeLists.txt"

# the environment has the MPI wrappers but not conda's compiler
export OMPI_CC=${OMPI_CC:-/usr/bin/gcc} OMPI_CXX=${OMPI_CXX:-/usr/bin/g++}
export CC="$PREFIX/bin/mpicc" CXX="$PREFIX/bin/mpicxx"
export CMAKE_PREFIX_PATH="$PREFIX" CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -B "$work/build" -S "$work/src/cpp"
ninja -j "$JOBS" -C "$work/build" install
PYTHONPATH="$work/nanobind" python -m pip install --no-build-isolation --no-deps \
    --force-reinstall -Ccmake.define.nanobind_DIR="$work/nanobind/nanobind/cmake" \
    -Cwheel.py-api=cp312 "$work/src/python"

cd / && python - <<'PY'
import dolfinx.graph, dolfinx_contact.cpp, numpy
from mpi4py import MPI
from dolfinx import mesh

m = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
dolfinx_contact.cpp.entities_to_geometry_dofs(m._cpp_object, 2, numpy.array([0], dtype="int32"))
print("dolfinx_contact works with this dolfinx")
PY
