# neofoam_fem

FEniCSx (dolfinx 0.10) solid add-on for NeoFOAM: steady/transient heat conduction, linear
(thermo)elasticity with thermal strain and von Mises stress, as a standalone solver, as a
GEMSEO discipline, and as a **region solver of NeoFOAM's multiRun** (NeoFOAM 0.4) that couples to
a NeoFOAM fluid region (conjugate heat transfer, FSI). Built with the same strategy as
[neofoam_mdao](../neofoam_mdao): a separate repository, pixi, entry points, pydantic I/O
models with units and limits, a GEMSEO discipline wrapper.

```bash
pixi install
pixi run install-neofoam   # clones NeoFOAM simplify-mp/9-precice-fsi into ext/NeoFOAM-simplify-mp, builds it into build/neofoam-simplify-mp
pixi run test              # full suite with NeoFOAM and OpenFOAM
pixi run cold-plate        # examples/cold_plate_solid, every step under a 6 GB memory cap
```

## Development

Python tests live in `test/`. Run `pixi run test-fem` for the standalone suite
or `pixi run test` with the NeoFOAM and OpenFOAM integration tests enabled.

Install `pre-commit` and run `pre-commit install` to apply the NeoFOAM-style
Ruff and file checks before commits. Run `pre-commit run --all-files` for the
same check as CI. Keep imports local when they load optional backends, start MPI,
or break import cycles.

Run `pixi run type-check` for strict mypy on `src/`. Pre-commit and CI run the same check.

## Package

| Module | Contents |
|---|---|
| `io` | `Io`/`Var` (as `neofoam_mdao.io`: default, limits, unit, description; `design_space`), `Material` (6061-T6 default), thermal BCs `fixedTemperature`/`heatFlux` (over time by `factor`, with convection by `h`)/`convection`/`coupledConduction`, mechanical BCs `fixed`/`displacement`/`fixedComponents`/`traction`/`pressure`/`coupledForce`, meshes `interval`/`rectangle`/`box`/`gmsh`, `SolidCase`, `SolidResult` |
| `time_steps` | `timeSteps` of `system/controlDict.yaml`: phases with their own time step that repeat until `endTime`, for loads that come again and again |
| `mesh` | `SolidMesh` (dolfinx mesh + named patches), generated meshes, gmsh `.msh` (physical groups = patches), `step_to_msh` (STEP from FreeCAD via gmsh/OCC) |
| `solid` | `SolidRegion`: `ThermalProblem` (Lagrange P_k, backward Euler or steady), `MechanicalProblem` (vector P_k; 3D, plane strain/stress; quasi-static or generalized-alpha dynamics; LU or CG+GAMG with rigid body near-null space), `von_mises()`, coupling views `ThermalInterface`/`MechanicalInterface`, `ResultWriter` (VTX) |
| `mapping` | `NearestNeighbour` (the stack's mapping), `Projection` (lumped L2 projection of face data onto P1 patch nodes, conservative), `conservative_forces`, `SurfaceMesh` |
| `density` | a material density per cell for topology optimisation, `mechanical.density` in `solid.yaml` (`file`, `penalty`, `min_stiffness`, `filter_radius`): SIMP stiffness and density filter; also on several processes (`mpirun -n 4 neofoam solver elasticsolid`, with `linear_solver: iterative` for large meshes) |
| `sensitivity` | how an objective (peak stress on a patch, compliance, volume fraction) changes with every mesh node and every cell's density, by automatic differentiation and one adjoint solve; `thermal_sensitivity` does it for the mean and the highest temperature, also by the heat source and the heat fluxes |
| `adjoint` | the optional model that runs it in `elasticSolid` and `thermalSolid`: switched on by the list `gradients:` of `system/<region>/adjoint.yaml`, each entry written to `results/<region>/gradients/<name>.npz` (`value`, `nodes`, `density` or `source` and `heat_flux/<patch>`); the table source `solidObjective` gives its value |
| `refinement` | the optional model switched on by `system/<region>/refinement.yaml`: solve, remesh the CAD file finer where the stress (`elasticSolid`) or the heat flux (`thermalSolid`) on a patch peaks, keep the patches, solve again until the peak settles; `refinement/report.json` |
| `models` | the optional model families; NeoFOAM detects, builds and injects them from the case files |
| `region` | the shared NeoFOAM region lifecycle and patch ports |
| `plugin`, `solver`, `cli` | entry points, `neofoam-fem` CLI |
| `discipline` | `@solid_case`: a solid case as a GEMSEO discipline (each sample in a fresh process, cached run dirs, peak memory logged) |

## How it maps to NeoFOAM's coupling framework

NeoFOAM 0.4 (`simplify-mp/9-precice-fsi`, read only): every region is an ordinary NeoFOAM `Solver`
that runs its own time loop; `multiRun` (`participants` in `system/controlDict.yaml`, a
region's files in `constant/<region>/`, `0/<region>/`, `system/<region>/`) runs each region on a
thread of its own. `system/coupling.yaml` pairs the regions' ports (`exchanges`) and couples
them in loops (`couplings`: serial/parallel, mapping, constant/Aitken/IQN-ILS per exchange,
convergence) that wrap the named operations of each region (`wraps`). A port is a `@coupled`
object bound to a patch: it declares the data model it sends and the one it receives.

Both solvers run `start_step`, `solve_solid` and `write_output`. A coupling loop
can wrap `solve_solid`. Result files are written to `results/<region>/solid.vtkhdf`.

| Solver | Patch | Sends | Receives |
|---|---|---|---|
| `thermalSolid` | `coupledConduction` | Near-wall temperature and conductance | Near-wall temperature and conductance |
| `elasticSolid` | `coupledConduction`, with a `thermal` block | as `thermalSolid` | as `thermalSolid` |
| `elasticSolid` | `coupledForce` | Wall displacement | Wall traction |

The [thermoelastic example](examples/thermoelastic_plate/) uses a separate
cell-temperature exchange. It solves the thermal region first, maps cell
temperatures to the elastic mesh, and solves thermal expansion there.

```bash
pixi run neofoam-fem elasticSolid -case examples/elastic_cantilever
pixi run neofoam-fem thermalSolid -case examples/thermal_plate
pixi run neofoam-fem multirun -case examples/thermoelastic_plate
```

Source OpenFOAM and install the plugin in the NeoFOAM environment before running
these commands. NeoFOAM also discovers `elasticsolid` and `thermalsolid` through
`neofoam solver` and recognizes the camel-case names in `participants`.

For same-mesh thermoelasticity, run `neofoam-fem elasticSolid -case DIR`
or `neofoam solver elasticsolid` from the case directory. Adding the optional
`thermal` block next to `mechanical` enables heat conduction. The mechanical solve
uses the finite-element temperature directly, and tables declared in
`system/postProcess.yaml` are written during the NeoFOAM time loop.

## Adjoint models

Enable the optional adjoint with `system/adjoint.yaml` for a standalone solver
or `system/<region>/adjoint.yaml` for a named region.

- `elasticSolid` accepts a `gradients` list of named `stress_norm`, `compliance`,
  or `volume_fraction` objectives. The result files contain the objective and
  its supported mesh-node and material-density derivatives.
- `thermalSolid` accepts a `gradients` list of named `mean_temperature` or
  `temperature_norm` objectives (the smooth highest temperature on a patch). The
  result files contain the derivatives by the mesh nodes, the heat source and
  every prescribed heat flux.
- `thermalSolid`, and `elasticSolid` with a `thermal` block, also accept
  `objective: mean_temperature` and an optional `heat_flux_patches` list. For steady heat conduction with a temperature
  reference, it computes derivatives with respect to the uniform volumetric
  source and the selected prescribed heat fluxes. The thermal adjoint requires
  a heat operator independent of a coupled conduction interface.

Both write NPZ results to `results/[<region>/]gradients/` at write times.

## Environment and versions

One pixi environment (`pixi.lock`): python 3.12, **fenics-dolfinx 0.10.0** (the stack's
pin; 0.11.0 exists on conda-forge), petsc 3.25.5, openmpi 5.0.10, gmsh 4.15.2, numpy 2.3.3,
scipy 1.15.2, pydantic 2.11.9, h5py 3.14.0, gemseo 6.3.3 and nanobind 3.0.x from PyPI; NeoFOAM
(`simplify-mp/9-precice-fsi`, NeoN from `NEOFOAM_NEON_DIR`, pybFoam bundled) built from source against
the system **OpenFOAM v2406** with the system compiler.

Why not neofoam_mdao's environment: conda-forge's `openfoam` (greole channel) needs int64
scotch, dolfinx int32 scotch, so they cannot share an environment; conda-forge's nanobind
3.0 (NeoFOAM) and dolfinx's nanobind ABI 19 also clash (nanobind comes from PyPI here; each
extension keeps its own nanobind state). The stack's own `fenicsx/pixi.toml` solves it the
same way as here: system OpenFOAM (system OpenMPI 4) + conda openmpi 5, which keeps the
`libmpi.so.40` SONAME/ABI, so OpenFOAM and dolfinx share one MPI in one process. This is what
lets the solid run inside multiRun; it is verified serially only.

`install-neofoam` builds with at most 8 jobs under a 12 GB memory cap; heavy runs use
`$CAPPED` (6 GB, no swap, prints peak RSS); `OMP_NUM_THREADS=1` (MUMPS/BLAS threads
oversubscribed the cores in coupled runs: 2 min 21 s vs 44 s).

## Verification

| Test | Reference | Error |
|---|---|---|
| 1D slab, fixed temperatures; 2D slab, heat flux + convection | linear profile, `T_w = T_inf + q/h` | < 1e-8 K (exact for P1) |
| volumetric source | parabola, `T_max = Q L^2/8k` | < 1e-8 K (P2) |
| transient sine mode | `exp(-t/tau)` | 3.1e-4 relative |
| slab under a constant flux | Carslaw and Jaeger, series | < 2e-3 relative |
| flux falling to zero and repeating, steps 0.25 s / 4 s | heat put in per stop | 1e-6 relative, on 1 and 4 processes |
| heated slab held sideways, stress at the surface (`solidSurface`) | `-E alpha (T - T_ref) / (1 - nu)` | 1.3 MPa of 270 MPa, falls with the square of the cell size |
| refinement, plate with a hole in tension | Kirsch, `3 sigma` | 5 %; patches kept, hole nodes on the cylinder, 1 = 4 processes |
| refinement in `thermalSolid`, heat past an insulated hole | potential flow, `2 q` | 5 %; patches and heat flow kept |
| gradients of a temperature by nodes, source, heat flux | central differences | < 1e-5 relative |
| refinement, clamped next to the hole | grows with every mesh | reported as a warning |
| free thermal expansion (3D) | `u = alpha dT x`, sigma = 0 | 1e-12 m, vm < 1e-6 E alpha dT |
| axially restrained bar (3D; 2D plane stress/strain) | `sigma = -E alpha dT` (`/(1-nu)` plane strain) | 1e-9 relative |
| cantilever, tip load (3D Q2 hex) | Euler-Bernoulli `PL^3/3EI` | -0.37 % |
| iterative (CG+GAMG) vs LU | | < 1e-7 relative |
| interface: projection of fluid faces onto a tet patch | `sum A_f h_f` | < 0.2 % (NN onto the coarse nodes: much larger) |
| coupled Robin = convection BC; coupledForce initial pressure = pressure BC | | 1e-9 |
| **multiRun**: NeoFOAM `heatConductionNeoN` (`coupledMixed`) ⇄ `thermalSolid`, composite slab, non-matching meshes, IQN-ILS | piecewise linear, interface 325 K | < 1e-6 K; flux into the solid exact to 1e-6 |
| **multiRun FSI port**: a test "fluid" sending `WallTraction` ⇄ `elasticSolid` (2D plane stress P2 cantilever under the received traction) | `wL^4/8EI` | 0.8 %, and the fluid gets the displacement back |
| 5 in-process 3D P2 solves | RSS growth | 19 MB (< 200 MB) |

Examples: [flow_over_heated_plate](examples/flow_over_heated_plate) (NeoFOAM's CHT tutorial
with the plate as `thermalSolid`: mean plate-top temperature 303.880 K, the tutorial's
`heatConductionNeoN` plate 303.869 K) and [cold_plate_solid](examples/cold_plate_solid) (battery cold plate: standalone,
2D coupled CHT with NeoFOAM, one-way CFD → 3D FEM, GEMSEO DOE).

## Limitations

* **Coupling dimension**: the stack's fluids send x-y coordinates (2D cases); a 3D solid can
  only be coupled to a 3D fluid once the fluid side sends 3D points. 3D coupling is shown
  one-way here (CFD h(x) → 3D FEM).
* A patch that is both `coupledConduction` and `coupledForce` is refused; thermo-mechanical
  coupling inside the solid is one-way (T → thermal strain).
* **FSI with a real NeoFOAM fluid is not run**: the hooks are verified with a test fluid
  region; `perpendicularFlap` (pybFoam `incompressibleFluid` with mesh motion) with
  `elasticSolid` (`dynamic: true`) was not attempted. Small strain only, no geometric
  nonlinearity; the dynamic (generalized-alpha) mode is implemented but not verified.
* **Contact** is quasi-static with small sliding. `method: penalty` is built in, serial and
  frictionless; with `degree: 2` its interface is too soft, whatever the penalty (11 % more
  shortening on two stacked cubes), because the master side takes the load at the vertices only.
  `method: nitsche` (optional package dolfinx_contact, `pixi run install-dolfinx-contact`) has
  no such error, supports Coulomb `friction` and runs in parallel (`mpirun -n 4 ...`).
  `method: flexibility` is built in, serial and frictionless: it reduces the problem to the
  contact nodes by their compliance matrix (the method of CoFEBEM), without penetration or a
  parameter. Other surface shapes (tolerances) then cost milliseconds, but the matrix is dense
  and needs a direct solver and one solve per contact node: use one thread and a moderate mesh.
* Serial only (no MPI-parallel coupled runs tested); mapping in the loop is the stack's
  nearest-neighbour (the conservative `Projection` is for one-way use).
* von Mises maxima at rigid supports and sharp corners are singular (mesh dependent); the
  example reports a value away from the supports as well.

## Split cases with external field values

In a case directory, keep physics in `constant/solid.yaml`, discretization and
solver options in `system/numerics.yaml`, and time and I/O in
`system/controlDict.yaml`. For example, for a transient thermal rectangle use

```yaml
startTime: 0
endTime: 2
deltaT: 0.1
fieldIO:
  reader: {type: vtkhdf, file: 0/fieldData.vtkhdf}
  writers:
    results: {type: vtkhdf, file: results/solid.vtkhdf}
```

The corresponding `0/T.yaml` contains boundary configuration only.

```yaml
boundaryField:
  xmin: {type: fixedValue}
  xmax:
    type: heatFlux
    timeSeries: {file: flux.csv, timeColumn: time_s, valueColumn: flux_W_m2}
  ymin: {type: convection}
  ymax: {type: zeroGradient}
```

Run this Python code in the case directory to supply the values.

```python
from pathlib import Path
from neofoam_fem.io.field_io import write_uniform

write_uniform(Path("0/fieldData.vtkhdf"), {
    "T/internalField": 300, "T/xmin/value": 310,
    "T/ymin/h": 20, "T/ymin/T_inf": 295,
})
Path("flux.csv").write_text("time_s,flux_W_m2\n0,1000\n2,0\n")
```

The native VTK HDF reader and writer use a static unstructured grid with
one carrier vertex. Its FieldData arrays each have one tuple and a URL-escaped
logical name (slashes become `%2F`). Uniform values are independent of mesh
and MPI partition. Spatial point/cell arrays and checkpoint restore are unsupported.
CSV heat flux is absolute, linearly interpolated and averaged over each step.
An optional `period` repeats the series. Without a series, heatFlux reads
`T/<patch>/q`. Add `convection: true` to also read `h` and `T_inf`.

For `0/D.yaml`, store `D/internalField` and fixedValue `D/<patch>/value`
as vectors of mesh dimension. For fixedComponents, supply one value per
listed component in order. Traction reads `traction` (vector) and pressure
reads `pressure` (scalar). TractionFree needs no value. Mechanical symmetry
constrains the specified Cartesian components to zero.

The standalone `solve` command and both NeoFOAM solvers accept this split configuration. NeoN writes VTKHDF visualization results. For DOLFINx VTX
set `results: {type: vtx, file: results/vtx}` where file names a directory.
Omit writers within fieldIO to disable result output. Standalone `--out`
overrides the configuration with VTX. Without fieldIO, legacy inline values
and output defaults remain in effect.
### Optional Ginkgo FEM solves

The default FEM backend is PETSc. Thermal problems use MUMPS LU and mechanical
problems use the existing `linear_solver` selection in `solid.yaml`. To opt in
for either physics, set its backend in the case's `system/numerics.yaml`.
The top-level FEM settings apply to all regions. An optional `fem` block in
`system/<region>/numerics.yaml` overrides them per physics. Either block can be
omitted to keep its PETSc default.

```yaml
fem:
  thermal:
    backend: ginkgo
    executor: reference
    rtol: 1.0e-10
    max_iterations: 2000
    solver: gmres
    preconditioner: {type: Multigrid, nCellsInCoarsestLevel: 64}
  mechanical:
    backend: petsc
    solver: cg
    preconditioner: gamg
```

For MCP, use solver `thermalSolid` or `elasticSolid`
and config key `fem_numerics_config`
with the same `fem` mapping. This requires a multiphysics NeoFOAM installation
with `neofoam.framework.coupling`.
Standalone solves use the FEM schema without importing OpenFOAM.
The `fem` block can share the file with the split-case `thermal` and
`mechanical` discretization blocks.

* PETSc accepts `lu` (MUMPS, omit the preconditioner), `cg`, `gmres` and
  `bcgs` (BiCGSTAB). The `hypre` preset uses PETSc GMRES with HYPRE BoomerAMG
  and requires PETSc built with HYPRE. Omit `preconditioner` for this preset.
  Other iterative choices accept `none`, `jacobi`, `gamg`,
  `ilu` and `icc`. PETSc’s native factorization preconditioners `ilu` and
  `icc` are for serial solves.
  Specifying only an iterative method selects GAMG. Specifying only a
  preconditioner selects CG, or GMRES for ILU. Previously ignored PETSc preconditioner settings
  now activate an iterative solve. Executor and device settings belong to
  Ginkgo only. Contact solvers keep their own PETSc settings. The structured
  `{type: GAMG}` preconditioner accepts `coarse_eq_limit`, `threshold`, and
  `agg_nsmooths`.
* Ginkgo accepts `cg` (default), `gmres` and `bicgstab`. Use `jacobi`
  (point Jacobi, default), `none`, `{type: Jacobi, max_block_size: 2}`
  or `multigrid` (one V-cycle with deterministic PGM coarsening).
  The structured Multigrid config also accepts `max_levels`, `cycle` (`v`,
  `f`, or `w`), `smoother_iters` and `smoother_relax` for the default
  smoother, and `coarsening` options `max_iterations`,
  `max_unassigned_ratio`, `deterministic`, and `skip_sorting`.
  Rebuild the extension after upgrading because its constructor changed.
* Use CG for symmetric positive-definite systems. Both iterative backends
  default to `rtol: 1.0e-10` and `max_iterations: 2000`. GMRES restarts at 30.
  Ginkgo checks the final relative residual explicitly.

DOLFINx and PETSc assemble and apply boundary conditions. PETSc
`getValuesCSR()` still copies the matrix on every solve. Wide indices
require conversion to int32. The CPU bridge views the exported CSR arrays
and PETSc vector buffers synchronously, with separate residual workspace.
It uses Ginkgo directly. NeoN's solver expects NeoN matrix and executor
objects and its distributed setup is outside this bridge.

Ginkgo supports a single-rank mesh communicator with real double-precision
PETSc and CSR indices that fit in 32 bits. Distributed FEM solves use PETSc.
Choose `reference` for the serial CPU executor or `omp` for a Ginkgo build
with OpenMP support. `cuda` and `hip` require the corresponding Ginkgo build
and a visible GPU. Set `device_id` to select the GPU (default `0`).
GPU solves copy the PETSc assembly from host to device and return the solution
to host.

Build the optional bridge with CMake, nanobind in the FEM Python environment,
and a Ginkgo development installation that provides `GinkgoConfig.cmake`.
When running in a process with NeoFOAM, use the same Ginkgo build as NeoFOAM.
If Ginkgo was built with MPI, its MPI runtime must also be compatible with the
one loaded by DOLFINx and PETSc. A Ginkgo build with MPI disabled suffices for
standalone FEM.

```sh
cmake -S native/ginkgo -B build/ginkgo -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -DGinkgo_DIR=/path/to/lib/cmake/Ginkgo
cmake --build build/ginkgo
export PYTHONPATH="$PWD/build/ginkgo${PYTHONPATH:+:$PYTHONPATH}"
```

Run the serial comparison after building the bridge.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmark_solvers.py
```

The script assembles one thermal system on one rank. Each sample starts
with a zero guess and times fresh solver and preconditioner setup, transfers,
solve and an independent relative residual check through PETSc. Assembly and
destruction are excluded. It reports five samples in milliseconds and their
median after two warmups. The relative residual must be at most 1e-8.
PETSc GAMG and Ginkgo PGM use different hierarchies and smoothers.

To screen AMG configurations for serial heat conduction and check the shortlisted
settings on additional grids, launch the profile script with one MPI rank and
one thread:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
python scripts/profile_ginkgo.py --mesh 64 128 256 --amg-grid --coarse-rows 64 128 256
python scripts/profile_ginkgo.py --mesh 96 192 --amg-finalists --coarse-rows 64 256
```

For these structured thermal systems, a Ginkgo F-cycle with
`nCellsInCoarsestLevel: 128` was the fastest shortlisted Ginkgo AMG setting
from 16,641 through 66,049 unknowns. A V-cycle with 256 coarse rows was faster
on the two smaller systems. These results cover one matrix family and fresh
hierarchy setup per solve. FEM solver defaults are unchanged.
