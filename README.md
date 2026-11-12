# neofoam_mechanics

FEniCSx (dolfinx 0.10) solid add-on for NeoFOAM: steady/transient heat conduction, linear
(thermo)elasticity with thermal strain and von Mises stress, as a standalone solver, as a
GEMSEO discipline, and as a **region solver of NeoFOAM's coupling framework**
(`coupling/9-heated-plate`) that couples to a NeoFOAM fluid region (conjugate heat transfer;
FSI ports, without a NeoFOAM FSI fluid yet). Built with the same strategy as
[neofoam_mdao](../neofoam_mdao): a separate repository, pixi, entry points, pydantic I/O
models with units and limits, a GEMSEO discipline wrapper.

```bash
pixi install
pixi run install-neofoam   # clones NeoFOAM coupling/9-heated-plate @ 508c3ba2d into ext/NeoFOAM, builds it
pixi run test              # 38 tests (+1 skipped: needs feat/plugin-entry-points)
pixi run cold-plate        # examples/cold_plate_solid, every step under a 6 GB memory cap
```

## Package

| Module | Contents |
|---|---|
| `io` | `Io`/`Var` (as `neofoam_mdao.io`: default, limits, unit, description; `design_space`), `Material` (6061-T6 default), thermal BCs `fixedTemperature`/`heatFlux`/`convection`/`coupledConduction` (per-dof Robin set from Python)/`coupledHeatFlux`/`coupledTemperature`, mechanical BCs `fixed`/`displacement`/`fixedComponents`/`traction`/`pressure`/`coupledForce`, meshes `interval`/`rectangle`/`box`/`gmsh`, `SolidCase`, `SolidResult` |
| `mesh` | `SolidMesh` (dolfinx mesh + named patches), generated meshes, gmsh `.msh` (physical groups = patches), `step_to_msh` (STEP from FreeCAD via gmsh/OCC) |
| `solid` | `SolidRegion`: `ThermalProblem` (Lagrange P_k, backward Euler or steady), `MechanicalProblem` (vector P_k; 3D, plane strain/stress; quasi-static or generalized-alpha dynamics; LU or CG+GAMG with rigid body near-null space), `von_mises()`, per-dof patch views `ThermalInterface`/`MechanicalInterface`, `ResultWriter` (VTX) |
| `mapping` | `NearestNeighbour` (the stack's mapping), `Projection` (lumped L2 projection of face data onto P1 patch nodes, conservative), `conservative_forces`, `SurfaceMesh` |
| `region` | `fenicsxSolid`, the NeoFOAM region solver (multiRun): its `@coupled` ports and mesh geometry |
| `vtk_export` | `DolfinxMeshExport`: a dolfinx mesh (this process's owned cells over P1 points) as NeoFOAM's `neofoam.io.vtkhdf.MeshExport` |
| `vtkhdf` | fallback for a neofoam without `neofoam.io.vtkhdf`: `VtkHdfFile`, one transient VTKHDF file per process (to be deleted once the pin has it) |
| `plugin`, `solver`, `cli` | entry points, `neofoam-mechanics` CLI |
| `discipline` | `@solid_case`: a solid case as a GEMSEO discipline (each sample in a fresh process, cached run dirs, peak memory logged) |

## How it maps to NeoFOAM's coupling framework

NeoFOAM `coupling/9-heated-plate` (read, not modified): every region is an ordinary `Solver`
that runs **its own graph and time loop**, on a thread of its own (or its own MPI processes
under `mpirun`). `multiRun` reads `system/controlDict.yaml` (times, `participants`) and
`system/coupling.yaml` (`exchanges` of two ports each, `couplings` = coupling loops with
scheme, acceleration (constant, Aitken), convergence and the operations they `wrap` in each
region). Each region is a case of its own (`<region>/`). A region solver adds a
`Participant(self.coupling, geometry)` model and binds one `@coupled` object per port
(`coupling(ctx).add(Patch(name), port)`); a port sends and receives pydantic data models
(`FaceData` with `Array` fields, one row per point of the location). The group agrees on the
smallest time step; an op marked `first=True` runs once per time step inside a loop. The CHT
contract is **Dirichlet-Neumann** (`WallTemperature{T}` / `WallHeatFlux{q}`, `q` into the
sending region): NeoFOAM's `incompressibleFluid` (OpenFOAM via pybFoam, Boussinesq) is the
Dirichlet side (`coupledTemperature`), `heatConductionNeoN` either side.

`fenicsxSolid` follows `heatConductionNeoN`: graph `time_loop: set_time_step →
increment_time → start_step (first) → solve_solid → write_output`, a loop wraps
`solve_solid`. Its ports are the coupled patches of `<r>/constant/solid.yaml`, at the patch
dofs this process owns (points padded to 3D, since OpenFOAM's face centres are 3D):

| `solid.yaml` patch type | sends | receives |
|---|---|---|
| `coupledHeatFlux` (Neumann) | `WallTemperature{T}`: `T` at the dofs | `WallHeatFlux{q}`: `-q` into the solid, a per-dof flux in `L` |
| `coupledTemperature` (Dirichlet) | `WallHeatFlux{q}`: the consistent boundary flux (residual of the equation at the dofs, solved against the patch mass matrix) | `WallTemperature{T}`: per-dof Dirichlet values |
| `coupledForce` | `WallDisplacement{D}`: `u`, `(n, 3)` | `WallTraction{traction}`: force/area on the solid, `(n, 3)` or `(n, gdim)` |

A patch is coupled thermally or mechanically, not both (one set of points per port); thermal
and mechanical ports on different patches of one solid can sit in the same or in different
coupling loops. Time control from `<r>/system/controlDict.yaml`, or the case's
`system/controlDict.yaml`; results in `<r>/results/solid.vtkhdf`, written by NeoFOAM's
`VtkHdfWriter` (one part per process), or by the local fallback (`solid_<rank>.vtkhdf` per
process in parallel) when the installed neofoam lacks `neofoam.io.vtkhdf`.

**Discovery.** `multiRun`'s registry only imports `neofoam.solver.<name>`. This package
declares the entry point group `neofoam.region_solvers` (`fenicsxSolid =
neofoam_mechanics.region:fenicsxSolid`) and resolves it by wrapping the registry
(`neofoam_mechanics.plugin`, loaded as a `neofoam.plugins` entry point when NeoFOAM has
plugin entry points, and by `neofoam_mechanics.solver.run_multi_region`, which returns each
region's final `Context` by region).
[docs/neofoam-region-solvers.patch](docs/neofoam-region-solvers.patch) is the 30-line change
that would make NeoFOAM's registry do this itself. Run a coupled case with

```bash
cd <case> && pixi run --manifest-path <this repo>/pixi.toml python -m neofoam_mechanics.solver
# or neofoam-mechanics multirun -case <case>
# with feat/plugin-entry-points merged: neofoam solver multiRunMechanics
# per-step coupling iterations: an execution observer's coupling_finished (neofoam.framework.execution_observer)
```

## Environment and versions

One pixi environment (`pixi.lock`): python 3.12, **fenics-dolfinx 0.10.0** (the stack's
pin; 0.11.0 exists on conda-forge), petsc 3.25.5, openmpi 5.0.10, gmsh 4.15.2, numpy 2.3.3,
scipy 1.15.2, pydantic 2.11.9, h5py 3.14.0, gemseo 6.3.3 and nanobind 3.0.x from PyPI; NeoFOAM
(`coupling/9-heated-plate` @ 508c3ba2d, NeoN 1c09d84d1 through CPM) and pybFoam built from source against the system
**OpenFOAM v2406** with the system compiler.

Why not neofoam_mdao's environment: conda-forge's `openfoam` (greole channel) needs int64
scotch, dolfinx int32 scotch, so they cannot share an environment; conda-forge's nanobind
3.0 (NeoFOAM) and dolfinx's nanobind ABI 19 also clash (nanobind comes from PyPI here; each
extension keeps its own nanobind state). The stack's own `fenicsx/pixi.toml` solves it the
same way as here: system OpenFOAM (system OpenMPI 4) + conda openmpi 5, which keeps the
`libmpi.so.40` SONAME/ABI, so OpenFOAM and dolfinx share one MPI in one process. This is what
lets the solid run inside multiRun; it is verified serially only.

`install-neofoam` builds with at most 4 jobs under a 12 GB memory cap (8 jobs hit it); heavy runs use
`$CAPPED` (6 GB, no swap, prints peak RSS); `OMP_NUM_THREADS=1` (MUMPS/BLAS threads
oversubscribed the cores in coupled runs: 2 min 21 s vs 44 s).

## Verification

| Test | Reference | Error |
|---|---|---|
| 1D slab, fixed temperatures; 2D slab, heat flux + convection | linear profile, `T_w = T_inf + q/h` | < 1e-8 K (exact for P1) |
| volumetric source | parabola, `T_max = Q L^2/8k` | < 1e-8 K (P2) |
| transient sine mode | `exp(-t/tau)` | 3.1e-4 relative |
| free thermal expansion (3D) | `u = alpha dT x`, sigma = 0 | 1e-12 m, vm < 1e-6 E alpha dT |
| axially restrained bar (3D; 2D plane stress/strain) | `sigma = -E alpha dT` (`/(1-nu)` plane strain) | 1e-9 relative |
| cantilever, tip load (3D Q2 hex) | Euler-Bernoulli `PL^3/3EI` | -0.37 % |
| iterative (CG+GAMG) vs LU | | < 1e-7 relative |
| interface: projection of fluid faces onto a tet patch | `sum A_f h_f` | < 0.2 % (NN onto the coarse nodes: much larger) |
| coupled Robin = convection BC; coupledForce initial pressure = pressure BC | | 1e-9 |
| **multiRun**: `fenicsxSolid` (`coupledTemperature`) ⇄ `fenicsxSolid` (`coupledHeatFlux`), composite slab, non-matching meshes (P1 triangles / quads), Aitken | piecewise linear, interface 325 K | 4e-10 K; consistent flux of the Dirichlet side = Q to 1e-8; 26 → 2 iterations per step |
| **multiRun FSI ports**: a `@coupled` test "fluid" (traction at 50 3D face centres) ⇄ `fenicsxSolid` `coupledForce` (2D plane stress P2 cantilever) | `wL^4/8EI` | 0.8 %, and the fluid gets the displacement back, `(n, 3)` |
| 5 in-process 3D P2 solves | RSS growth | 19 MB (< 200 MB) |

Examples: [flow_over_heated_plate](examples/flow_over_heated_plate) (NeoFOAM's CHT tutorial
with the plate as `fenicsxSolid` next to the OpenFOAM `incompressibleFluid`: mean fluid wall
temperature 303.729 K against 303.751 K with NeoFOAM's `heatConductionNeoN` and preCICE's
303.77 K; plate top within 0.11 K of `heatConductionNeoN`), the same case through preCICE,
[flow_over_heated_plate_precice](examples/flow_over_heated_plate_precice) (fluid and plate as
two preCICE participants, `type: precice` in `system/coupling.yaml`: 303.729 K, the plate within
4e-6 K of the native run) and
[cold_plate_solid](examples/cold_plate_solid) (battery cold plate: standalone, 2D coupled CHT
with NeoFOAM, one-way CFD → 3D FEM, GEMSEO DOE).

## Limitations

* **No NeoFOAM FSI fluid** on `coupling/9-heated-plate`: no fluid sends a traction or moves
  its mesh (feat/fsi's `fluidStructure.cpp` and mesh motion are not ported). `coupledForce`
  is verified with a test fluid region only. Small strain only, no geometric nonlinearity,
  no contact; the dynamic (generalized-alpha) mode is implemented but not verified.
* **Threads**: multiRun runs every region on a thread of one process. dolfinx compiles its
  forms with cffi, which changes the process's working directory while it compiles, so
  `fenicsxSolid` builds a multiRun region (and compiles every form) when multiRun
  instantiates it, on the main thread. Code that adds a `fem.form`/`fem.Expression` must
  compile it there too, not in an operation.
* **Process exit**: with an OpenFOAM region, OpenFOAM finalizes MPI (which mpi4py started)
  while its objects go, and a dolfinx object freed later aborts the process; the entry points
  (`python -m neofoam_mechanics.solver`, `neofoam-mechanics multirun`) end the process with
  `solver.exit_now` once the run is done. Scripts that call `run_multi_region` do the same.
* **MPI**: not run. Under `mpirun`, a `fenicsxSolid` region on one process builds its mesh on
  `MPI.COMM_SELF`, on several on multiRun's region communicator (`RegionComm`), and sends its
  owned dofs; but multiRun's `check_decomposed` requires `<region>/processor0..n-1`
  directories for every region (empty ones would do for `fenicsxSolid`), and the output is one
  file per rank.
* **Acceleration**: constant and Aitken only (IQN-ILS of feat/fsi is not on the branch);
  Dirichlet-Neumann on non-matching meshes needs relaxation (the slab test: plain iterations
  amplify a dof-to-dof ripple).
* **Mapping**: the loop's nearest-neighbour mapping does not conserve heat (0.13 % in the
  cold plate); the conservative `Projection` is for one-way use.
* **Entry points**: the coupling branch has no `neofoam.plugins`/`neofoam.solvers`
  (`feat/plugin-entry-points`), so `neofoam solver fenicsxSolid` is untested (1 skipped
  test); discovery uses the registry wrapper instead.
* **Packaging (upstream)**: NeoFOAM's `.gitignore` has a bare `loop/`, which drops
  `neofoam/framework/coupling/loop` from a non-editable wheel; `install-neofoam` adds it back
  (`sdist.include`).
* von Mises maxima at rigid supports and sharp corners are singular (mesh dependent); the
  example reports a value away from the supports as well.
