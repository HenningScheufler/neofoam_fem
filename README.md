# neofoam_mechanics

FEniCSx (dolfinx 0.10) solid add-on for NeoFOAM: steady/transient heat conduction, linear
(thermo)elasticity with thermal strain and von Mises stress, as a standalone solver, as a
GEMSEO discipline, and as a **region solver of NeoFOAM's multiphysics stack** that couples to
a NeoFOAM fluid region (conjugate heat transfer, FSI). Built with the same strategy as
[neofoam_mdao](../neofoam_mdao): a separate repository, pixi, entry points, pydantic I/O
models with units and limits, a GEMSEO discipline wrapper.

```bash
pixi install
pixi run install-neofoam   # clones NeoFOAM feat/fsi into ext/NeoFOAM, builds it into build/neofoam
pixi run test              # 37 tests (+1 skipped: needs feat/plugin-entry-points)
pixi run cold-plate        # examples/cold_plate_solid, every step under a 6 GB memory cap
```

## Package

| Module | Contents |
|---|---|
| `io` | `Io`/`Var` (as `neofoam_mdao.io`: default, limits, unit, description; `design_space`), `Material` (6061-T6 default), thermal BCs `fixedTemperature`/`heatFlux`/`convection`/`coupledConduction`, mechanical BCs `fixed`/`displacement`/`fixedComponents`/`traction`/`pressure`/`coupledForce`, meshes `interval`/`rectangle`/`box`/`gmsh`, `SolidCase`, `SolidResult` |
| `mesh` | `SolidMesh` (dolfinx mesh + named patches), generated meshes, gmsh `.msh` (physical groups = patches), `step_to_msh` (STEP from FreeCAD via gmsh/OCC) |
| `solid` | `SolidRegion`: `ThermalProblem` (Lagrange P_k, backward Euler or steady), `MechanicalProblem` (vector P_k; 3D, plane strain/stress; quasi-static or generalized-alpha dynamics; LU or CG+GAMG with rigid body near-null space), `von_mises()`, coupling views `ThermalInterface`/`MechanicalInterface`, `ResultWriter` (VTX) |
| `mapping` | `NearestNeighbour` (the stack's mapping), `Projection` (lumped L2 projection of face data onto P1 patch nodes, conservative), `conservative_forces`, `SurfaceMesh` |
| `region` | `fenicsxSolid`, the NeoFOAM region solver (multiRun) |
| `plugin`, `solver`, `cli` | entry points, `neofoam-mechanics` CLI |
| `discipline` | `@solid_case`: a solid case as a GEMSEO discipline (each sample in a fresh process, cached run dirs, peak memory logged) |

## How it maps to NeoFOAM's multiphysics stack

What the stacks provide (read from the NeoFOAM worktrees, not modified):

* **mdao stack** (`feat/plugin-entry-points`): `neofoam.plugins` (modules imported on every
  `neofoam` command) and `neofoam.solvers` (`run(argv)` callables exposed as
  `neofoam solver <name>`). Not part of the multiphysics branches.
* **multiphysics stack** (`feat/buoyant-cht` → `feat/fsi`, the superset used here): every
  region is an ordinary NeoFOAM `Solver`; `multiRun` (`regionSolvers` in
  `system/controlDict.yaml`, files in `constant/<region>/`, `0/<region>/`) runs them in one
  time loop; `system/regionCoupling.yaml` couples **one** patch pair with a native
  preCICE-kernel `CouplingLoop` (serial/parallel implicit, one coupling window per time step,
  nearest-neighbour mapping built once, constant/Aitken/IQN-ILS, convergence on the second
  side's data). Regions exchange numpy arrays at "vertices" through hooks:
  `interface.coordinates/condition`, `coupledConduction.{sink_temperature,
  heat_transfer_coefficient, receive}` (Robin-Robin CHT: each side sends
  `T_sink = T_wall + q_out/h`, `h = k/delta`) and, for FSI, `coupledDisplacement` (fluid:
  sends traction at face centres, receives displacement and moves its mesh) paired with
  `coupledForce` (solid: receives traction, sends displacement). A solver re-solves its
  `repeat_in_coupling` operations from the same old state each coupling iteration. Built-in
  solids: `heatConduction` and `linearElasticity` (FEniCSx, box meshes, 2D);
  `feat/region-coupling` is an older, conduction-only alternative design (not used).

`fenicsxSolid` implements that contract exactly like the built-in `heatConduction` /
`linearElasticity` (same hooks, same Robin formula, same `h = k / cell height`, P_k dofs as
coupling vertices, `start_step` → `solve_solid` (repeat_in_coupling) → `write_output`), and
extends it: general gmsh/STEP meshes in 2D and 3D, thermoelasticity with stresses, both
thermal and mechanical coupled patches in one solid, one case file (`constant/<r>/solid.yaml`,
a validated `SolidCase`), results in `results/<r>/solid.vtkhdf` (joined by multiRun).

| Hook | fenicsxSolid |
|---|---|
| `interface.condition(patch)` | `("T", "coupledConduction")` or `("D", "coupledForce")` from `solid.yaml` |
| `interface.coordinates(patch)` | patch dofs `(n, gdim)` |
| `coupledConduction.sink_temperature` / `heat_transfer_coefficient` / `receive(T_sink, h)` | `T + q_out/h`, `k/delta`, the partner's Robin data at the dofs |
| `coupledForce.displacement` / `receive_traction(t)` | `u` at the dofs / traction on the solid at the dofs |

**Discovery.** `multiRun`'s registry only imports `neofoam.solver.<name>`. This package
declares the entry point group `neofoam.region_solvers` (`fenicsxSolid =
neofoam_mechanics.region:fenicsxSolid`) and resolves it by wrapping the registry
(`neofoam_mechanics.plugin`, loaded as a `neofoam.plugins` entry point when NeoFOAM has
plugin entry points, and by `neofoam_mechanics.solver.run_multi_region`).
[docs/neofoam-region-solvers.patch](docs/neofoam-region-solvers.patch) is the 30-line change
that would make NeoFOAM's registry do this itself. Run a coupled case with

```bash
cd <case> && pixi run --manifest-path <this repo>/pixi.toml python -m neofoam_mechanics.solver
# or neofoam-mechanics multirun -case <case>
# with feat/plugin-entry-points merged: neofoam solver multiRunMechanics
```

## Environment and versions

One pixi environment (`pixi.lock`): python 3.12, **fenics-dolfinx 0.10.0** (the stack's
pin; 0.11.0 exists on conda-forge), petsc 3.25.5, openmpi 5.0.10, gmsh 4.15.2, numpy 2.3.3,
scipy 1.15.2, pydantic 2.11.9, h5py 3.14.0, gemseo 6.3.3 and nanobind 3.0.x from PyPI; NeoFOAM
0.3.0 (`feat/fsi` @ d80f02f) and pybFoam 0.5.3 built from source against the system
**OpenFOAM v2406** with the system compiler.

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
| free thermal expansion (3D) | `u = alpha dT x`, sigma = 0 | 1e-12 m, vm < 1e-6 E alpha dT |
| axially restrained bar (3D; 2D plane stress/strain) | `sigma = -E alpha dT` (`/(1-nu)` plane strain) | 1e-9 relative |
| cantilever, tip load (3D Q2 hex) | Euler-Bernoulli `PL^3/3EI` | -0.37 % |
| iterative (CG+GAMG) vs LU | | < 1e-7 relative |
| interface: projection of fluid faces onto a tet patch | `sum A_f h_f` | < 0.2 % (NN onto the coarse nodes: much larger) |
| coupled Robin = convection BC; coupledForce initial pressure = pressure BC | | 1e-9 |
| **multiRun**: NeoFOAM `heatConduction` ⇄ `fenicsxSolid`, composite slab, non-matching meshes, IQN-ILS | piecewise linear, interface 325 K | < 1e-6 K; flux into the solid exact to 1e-6 |
| **multiRun FSI hooks**: a coupledDisplacement test "fluid" ⇄ `fenicsxSolid` (2D plane stress P2 cantilever under the received traction) | `wL^4/8EI` | 0.8 %, and the fluid gets the displacement back |
| 5 in-process 3D P2 solves | RSS growth | 19 MB (< 200 MB) |

Examples: [flow_over_heated_plate](examples/flow_over_heated_plate) (NeoFOAM's CHT tutorial
with the plate as `fenicsxSolid`: matches NeoFOAM's `heatConduction` to 7e-11 K with the NeoN
fluid) and [cold_plate_solid](examples/cold_plate_solid) (battery cold plate: standalone,
2D coupled CHT with NeoFOAM, one-way CFD → 3D FEM, GEMSEO DOE).

## Limitations

* **Coupling dimension**: the stack's fluids send x-y coordinates (2D cases); a 3D solid can
  only be coupled to a 3D fluid once the fluid side sends 3D points. 3D coupling is shown
  one-way here (CFD h(x) → 3D FEM).
* **One coupled interface per case** (stack): a patch that is both `coupledConduction` and
  `coupledForce` is refused; thermo-mechanical coupling inside the solid is one-way
  (T → thermal strain).
* **FSI with a real NeoFOAM fluid is not run**: the hooks are verified with a test fluid
  region; `perpendicularFlap` (pybFoam `incompressibleFluid` with mesh motion) with
  `fenicsxSolid` (`dynamic: true`) was not attempted. Small strain only, no geometric
  nonlinearity, no contact; the dynamic (generalized-alpha) mode is implemented but not verified.
* **Entry points**: the multiphysics branch has no `neofoam.plugins`/`neofoam.solvers`;
  merging `feat/plugin-entry-points` into `feat/fsi` (one conflict in `pyproject.toml`,
  pybFoam bundling) was not done, so `neofoam solver fenicsxSolid` is untested (1 skipped
  test); discovery uses the registry wrapper instead.
* Serial only (no MPI-parallel coupled runs tested); mapping in the loop is the stack's
  nearest-neighbour (the conservative `Projection` is for one-way use).
* von Mises maxima at rigid supports and sharp corners are singular (mesh dependent); the
  example reports a value away from the supports as well.
