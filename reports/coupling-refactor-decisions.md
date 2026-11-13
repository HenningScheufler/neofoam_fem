# neofoam_mechanics on NeoFOAM `coupling/9-heated-plate`: decisions and recommendations

The record of the decisions and recommendations for:

- porting neofoam_mechanics to NeoFOAM's coupling framework;
- the FSI building blocks in pybFoam and NeoFOAM;
- the iterative loops after that.

Everything is committed locally on feature branches; nothing is pushed.

| Repository | Branch | Local commits (oldest first) |
|---|---|---|
| NeoFOAM (base) | `coupling/9-heated-plate` @ `508c3ba2d` | none |
| NeoFOAM (new work) | `feat/coupling-state`, worktree `NeoFOAM/.claude/worktrees/coupling-state` | `aaf817eb1` iteration state registry; `e26d39cf0` pybFoam state handlers; `e0985d171` VTKHDF writer; `ff6ce082c` preCICE backend; `636c59ffd` IQN-ILS, convergence measures, RBF as native strategies; `812bc5986` FSI, point data, incompressibleFluid's FSI port; `e91237ecf` IQN-ILS first iteration fix; `0a43264e7` `.gitignore` `loop/` fix; `c4cc1b165` bundle pybFoam `2ac40452`; `4e1fb4210` point data under MPI; `ee64e6c4e` point data through preCICE |
| pybFoam | `feat/point-fields-and-mesh-motion` | `e8e480e` polyPatch points as numpy; `679ea93` fvMesh points, boundaryMesh, movePoints; `0f199e6` `dynamicFvMesh.New`/`update`; `8d7b1ee` forced assignment, point fields; `2ac4045` fsi_box test |
| neofoam_mechanics | `feat/neofoam-coupling` (from `main` @ `9d12c0e`) | `111ff5c` port to `coupling/9-heated-plate`; `1c558e7` dolfinx state handler, VTKHDF output; `2b9d7bd` preCICE tasks and example; `fca13fb` FSI, perpendicular flap; `8a79293` ruff/mypy tooling; `ce56932` this report; `a0e8033` cleanup; `d5bb7ed` mypy strict; `3c48da3` point-data `WallDisplacement`; plus the commit with this update |

## Principles agreed on

- **Minimal upstream changes.** CHT needed no changes in NeoFOAM.
- **The framework is as flexible as possible.** Generic mechanisms go into the NeoFOAM framework. Whatever can live in neofoam_mechanics lives there.
- **pybFoam only holds general OpenFOAM building blocks.** No coupling concepts go into pybFoam.
- **NeoFOAM needs no C++ for FSI.** `fluidStructure.cpp` and `regionMesh.cpp` from `feat/fsi` are replaced by pybFoam building blocks plus Python in NeoFOAM.
- **Work in small loops.** Each loop is reviewed, and the next one starts only when the user agrees.
- **Code and test style follow NeoFOAM.** neofoam_mechanics adopts it step by step, only for code that changes.

## Step 0: port to `coupling/9-heated-plate` (CHT)

**Decisions**
- Build NeoFOAM `508c3ba2d` in pixi:
  - `-j4`, because 8 jobs hit the 12 GB memory cap;
  - `sdist.include=src/neofoam/framework/coupling/loop`, because NeoFOAM's `.gitignore` entry `loop/` drops that package from the wheel. That is an upstream bug; a one-line fix is recommended.
- New boundary conditions in `solid.yaml`:
  - `coupledHeatFlux` (Neumann): receives `q`, sends `T`;
  - `coupledTemperature` (Dirichlet): receives `T`, sends `q`;
  - `coupledForce` (FSI): receives traction, sends `D`.
- One `@coupled` port per boundary condition: `HeatFluxPort`, `TemperaturePort`, `ForcePort`.
  - The data models `WallTemperature{T}`, `WallHeatFlux{q}`, `WallDisplacement{D}` and `WallTraction{traction}` are defined locally. They are paired with NeoFOAM's by field name.
- Coupled values are per-dof dolfinx `Function`s inside a weak form that is compiled once. A coupling iteration only writes array values and solves again.
- **Dirichlet-side heat flux:** the residual `a(T,v) − L(v)` at the patch dofs, solved against the boundary mass matrix. It is consistent and conserves energy, whereas `k ∇T·n` would be first order and noisy.
- **dolfinx JIT:** forms are compiled eagerly, on the main thread, before the region threads start, because cffi changes the process's working directory while it compiles.
- **Process exit:** `exit_now` uses `os._exit`, because OpenFOAM finalizes the MPI that mpi4py started.
- **Output:** VTKHDF (`solid/results/solid.vtkhdf`), with the file reopened on every write.

**Results**
- Tests: 38 passed, 1 skipped.
- `flow_over_heated_plate`, mean wall temperature:

  | Solid | Mean wall T |
  |---|---|
  | fenicsxSolid | 303.729 K |
  | heatConductionNeoN | 303.751 K |
  | preCICE | 303.77 K |

- `cold_plate_solid`: 7.6 coupling iterations on average; Q 1997.3 of 2000 W.

## Step 1: FSI, where the code belongs

**Decision.** `feat/fsi`'s `fluidStructure.cpp` is not moved into neofoam_mechanics. Its callers are NeoFOAM's `incompressibleFluid`, so it would invert the dependency. It is split up as follows:

| Feature | Location |
|---|---|
| Patch points and face centres, `pointVectorField`, forced patch assign, `movePoints`, field `==`, `dynamicFvMesh.New(io)` | pybFoam |
| State snapshot/restore (registry), point location, IQN-ILS (or via preCICE), absolute convergence limit, vector data in the loop, spring tests | NeoFOAM framework |
| `wall_traction` (numpy), pybFoam state handlers, fluid FSI port, mesh motion in the loop | NeoFOAM `incompressibleFluid` / `neofoam/foam` |
| `WallTraction`/`WallDisplacement` data models | NeoFOAM `neofoam/solver/regions.py` (shared) |
| Solid FSI port, dynamic solid, dolfinx state handler, `linearElasticity` (dropped in NeoFOAM, covered by `fenicsxSolid`), perpendicular flap example | neofoam_mechanics |

**Recommendations**
- Use a point location (`PatchPoints`) in the framework. The alternative is for the fluid to map displacement to points itself.
- The fluid's mesh update must be one of the wrapped ops, not a `first=True` op. Each pass then restores the step-start state and moves the mesh with the new displacement.

## Step 2: pybFoam building blocks (`feat/point-fields-and-mesh-motion`)

**Decisions**
- Forced assignment is OpenFOAM's `==`, overloaded as Python `__eq__`, as the user asked. Name alternatives (`forceAssign`, `overwrite`, …) were rejected.
  - Patch level: `field.boundaryFieldRef()[patch] == values`, the same spelling as in OpenFOAM.
  - `!=` raises `TypeError`, because Python's default would silently assign.
- `polyPatch.localPoints()/meshPoints()/faceCentres()` return copies, because OpenFOAM frees those caches on `movePoints`.
- New API: `fvMesh.movePoints/points/boundaryMesh`, `pointMesh`, `pointScalarField`/`pointVectorField`, `dynamicFvMesh.New(io)`/`update()`.

**Known side effects**
- `a in [b, a]` assigns `b` into `a`, because `in` calls `==`. Nothing in pybFoam does this today. Hashing is unaffected.
- `gf["unknown"]` now raises `ValueError` instead of FatalError.
- Existing bug, not fixed: `np.array(field)` returns a view. Use `np.asarray(x).copy()`.

**Results:** 10 new tests pass, `tests/pybind` passes (191), and ruff and mypy (strict) are clean.

## Step 3: framework design (preCICE, VTKHDF, state)

**Decisions**
- **State saving** is a generic, type-dispatched handler registry in the framework. A region declares the relevant part of its state. "Everything" means all `ctx.fields` entries and raises for types without a handler; state outside `ctx` (PETSc, the OpenFOAM registry) can't be covered.
- **VTKHDF** goes into the framework as a writer plus a `MeshExport` protocol that each backend implements.
- **preCICE** becomes a second coupling backend next to the native loop. It reuses `@coupled` ports and `MeshGeometry`, and maps preCICE's checkpoints onto the state registry. It also brings IQN-ILS, RBF mapping and absolute convergence limits, so the framework's own IQN-ILS and RBF become optional.
- **Name:** `IterationState`, not `FlowCheckpoint`, because the mechanism applies to every backend.

**Loop plan**

| Loop | NeoFOAM | neofoam_mechanics |
|---|---|---|
| 1 | State registry and loop integration | — |
| 2 | pybFoam handlers (fields, mesh) | dolfinx handler, NeoFOAM style for new code |
| 3 | VTKHDF writer + `MeshExport` | Switch to it, dolfinx `MeshExport`, tooling |
| 4 | preCICE backend | Flow over heated plate against preCICE |
| 5 | FSI: point location, traction/displacement models, fluid port and mesh motion | Perpendicular flap |

## Loop 1: state registry (NeoFOAM)

**API** (`neofoam.framework.coupling.iteration_state`)
```python
register_state_handler(kind, save, restore)            # MRO lookup; numpy built in
coupling(ctx).iteration_state.declare("T", history=obj)
coupling(ctx).iteration_state.declare_all_fields()
snap = participant.iteration_state.snapshot(ctx.fields); snap.restore(ctx.fields)
```

**Behaviour**
- The loop takes the snapshot at the first pass of a time step.
- It restores before each repeated pass, after `mark_final` and before the ports' hand-over, so received data is not overwritten.
- It does nothing when no state is declared or `max_iterations <= 1`.
- Every MPI rank snapshots its own part.

**Results**
- 14 new tests. The coupling tests pass (257) and all of `test/framework` passes (862, 5 skipped).
- A region that adds what it receives (`x += received`) ends at 4 after 4 passes without restore, and at 1 with it.

**Answers to the loop's open questions (agreed)**
1. Restore raises if a declared field has been replaced by a different object (rebinding). Done in loop 2.
2. State is declared per region, not per nested loop, for now.
3. A `coupling.yaml` declaration may come later; for now, declarations are in code only.
4. A plain dict registry is enough; `PluginSystem` is not needed.
5. The pybFoam handler doesn't save old times, since OpenFOAM keeps them within one time index.
6. MPI test once an mpirun setup is available.

## Loop 2: pybFoam and dolfinx handlers

**NeoFOAM**
- `StateSnapshot.restore(fields)` checks that each field is still the same object.
- `neofoam/foam/iteration_state.py`:
  - **Fields:** vol and surface fields (scalar, vector, tensor, symmTensor). Save is the copy constructor, restore is `field == saved`.
  - **Mesh:** save copies `points()` when the mesh is dynamic or moving; restore is `movePoints`.
  - Registered through `neofoam/foam/coupling.py`, so coupled pybFoam solvers get the handlers automatically.
- **Duplicate registration:** OpenFOAM v2406 does not register a copied field in the object registry, and does not write it.
- **Tests:** 4 on a real case (`test/foam/cases/fsiBox`) pass with the new pybFoam, and fail without `==` or `movePoints`. The framework tests pass (258).

**neofoam_mechanics**
- `src/neofoam_mechanics/iteration_state.py`: a dolfinx `Function` handler (`x.array` copy, then `scatter_forward`). It is skipped with neofoam 508c3ba2d.
- **The solid declares nothing by default.** Thermal uses `T_old`, and dynamics `u_old/v_old/a_old`, all set in `start_step(first=True)`.
- **Tests:** a unit test, plus a coupled test with 2 regions and 4 passes, serial and parallel. 41 passed and 3 skipped with the installed neofoam; 48 passed and 1 skipped with the overlay.

**Recommendations (agreed)**

| Topic | Recommendation |
|---|---|
| `test/foam` needs the new pybFoam | Add a `skipif` until the CPM pin is bumped |
| Static mesh | Saves nothing; add a test |
| Snapshot timing | At the start of the time step, before the first wrapped pass; the fluid's mesh update is a wrapped op |
| Old times | Restore only within the same time step, which also holds for preCICE checkpoints; document it |
| dolfinx imported at `region.py` load | Acceptable, since the plugin needs dolfinx anyway |
| `solid.yaml` option for declaring state | Not yet; only once a solid with history variables (plasticity) exists |

**Style: neofoam_mechanics vs NeoFOAM**

| Topic | Decision |
|---|---|
| Pre-commit (ruff, format), ruff in pixi, mypy on `src` | Adopt |
| NeoFOAM's docstring and test-naming rules | Adopt for new code |
| SPDX headers | Only if the repo is meant to merge into NeoFOAM or share its license |
| `from __future__ import annotations` | Keep avoiding it, because the dependency resolver compares annotations with `is Context` |
| Lazy imports (no `PLC0415`) | Keep |
| Skip-if-missing tests | Keep, since neofoam and dolfinx are optional |

**How tests run without a NeoFOAM C++ build**
- **Pure Python:** the pixi env with a symlink overlay of the worktree's `src/neofoam` over the installed compiled bindings (in the session scratchpad).
- **pybFoam handlers:** the pybFoam `.venv`, where `import neofoam` works without the compiled bindings, so the two pybFoam builds' binary interfaces are never mixed in one process.

## Loop 3: VTKHDF in the framework

**API** (`neofoam.io.vtkhdf`)
```python
class MeshExport(Protocol): points(); connectivity(); offsets(); cell_types()
class UnstructuredMesh(points, connectivity, offsets, cell_types)   # a MeshExport from arrays
class VtkHdfWriter(path, mesh: MeshExport, comm=None).write(time, point_data=None, cell_data=None)
```
- **Deviation from the planned API:** `UnstructuredMesh` is a plain class, not a frozen dataclass, because a field `points` would clash with the method `points()`.

**Decisions**
- VTKHDF 2.1 `UnstructuredGrid` with `Steps`, mixed cell types, the file reopened on every write, and a static mesh (every step's mesh offsets are 0).
- **MPI:** the constructor and `write()` are collective. Each rank's piece is gathered (mpi4py `gather`) to rank 0, which writes one part per rank, in rank order, with plain h5py.
  - VTK reads the file as a `vtkPartitionedDataSet`.
  - ParaView shows it fine; a script that expects a single grid has to merge the parts.
- **h5py** is imported on first use. NeoFOAM doesn't depend on it.

**NeoFOAM changes**
- `src/neofoam/io/vtkhdf.py`, plus serial tests on a hex and a tet over 3 steps, also read with VTK's `vtkHDFReader`.
- A real `mpirun -np 2` test through the existing `needs_mpi` mark.
- Loop 2 leftovers:
  - a `skipif` when pybFoam has no `movePoints`;
  - a test that a static mesh saves nothing;
  - the docstrings say a snapshot is only restorable within the same time step.

**NeoFOAM results:** 268 passed (pure Python, with the overlay); 5 passed (pybFoam handlers with the new pybFoam). The writer tests fail with zeroed data offsets or reversed rank order.

**neofoam_mechanics changes**
- `vtk_export.py`: `DolfinxMeshExport` gives this rank's owned cells over the P1 points (ghosts included), with P2 fields interpolated to P1. The output content is the same as before.
- **Choosing the writer:** `SolidModel` uses `neofoam.io.vtkhdf.VtkHdfWriter` when it can be imported. Otherwise it falls back to the local `vtkhdf.py` (marked for deletion), which writes per-rank files in parallel.
  - With the framework writer, a parallel run writes one `solid.vtkhdf`.
  - `compare.py` is unchanged.
- **Tooling:**
  - `.pre-commit-config.yaml`: ruff and ruff-format at NeoFOAM's v0.14.2, plus a mypy hook;
  - a pixi `dev` feature with the tasks `lint`, `format` and `type-check`;
  - a ruff `extend-exclude`.
- **mypy:** a non-strict baseline that passes. Strict reports 85 errors in 9 files (53 in `solid.py`, 21 in `region.py`); the new `vtk_export.py` passes strict.

**neofoam_mechanics results**

| Run | Result |
|---|---|
| Installed neofoam | 47 passed, 4 skipped |
| With the overlay | 55 passed, 1 skipped |
| `mpirun -np 2` `test_vtk_export.py`, installed neofoam | 6 passed, 1 skipped per rank |
| `mpirun -np 2` `test_vtk_export.py`, with the overlay | 7 passed per rank |

lint and type-check are clean.

**Recommendations (open for decision)**

| Topic | Recommendation |
|---|---|
| `UnstructuredMesh` is a plain class | Accept. The constructor and methods are as agreed. |
| `neofoam.io` holds config bindings, so it is the wrong package | Move the writer to `neofoam/postprocess/writers/vtkhdf.py` and add an optional extra `vtkhdf = ["h5py"]` |
| A moving mesh needs its points written per step | Add an optional `points` argument to `write()` in loop 5 (FSI) |
| The writer gathers everything to rank 0 | Fine at the current sizes. Parallel HDF5 or one file per rank becomes a NeoFOAM design point for large runs. |
| OpenFOAM `MeshExport` | Map hex, prism, pyramid and tet cells as `vtkTopo` does. Decompose polyhedra into tets and pyramids around added cell centres, as `foamToVTK` does, because VTKHDF 2.1 has no polyhedron faces. A separate loop. |
| **MPI garbage collection** | Different ranks freed dolfinx and PETSc objects at different times, which deadlocked the 2-rank tests; fixed in the tests with `gc.collect()`. Recommended: also call `gc.collect()` before the collective writer setup in `SolidModel.write`. |
| Ruff `PLC0415` (import outside top level) | Don't adopt it: lazy imports stay |
| mypy strict | Fix it module by module when that code is touched; the baseline stays until then |

**User decisions on loop 3**
- Accepted: `UnstructuredMesh` as a plain class.
- Not applied for now:
  - moving the writer to `postprocess/writers` with an `h5py` extra;
  - `gc.collect()` in `SolidModel.write`;
  - the mypy-strict plan.

## Loop 4: preCICE as a second coupling backend

**User decisions**
- preCICE is an optional NeoFOAM dependency: the extra `precice = ["pyprecice>=3"]`, imported lazily, with an `ImportError` that names `neofoam[precice]` when it's missing.
- **PETSc:** preCICE is built without PETSc (`PETSC_MAPPING=OFF`). The PETSc that dolfinx uses (3.25.5) stays untouched and no other PETSc is added.

**Install (neofoam_mechanics pixi)**
- conda-forge's `precice` (3.3.1, 3.4.0, 3.5.0) always depends on `petsc` and `mpich`, so it can't be used.
- preCICE v3.5.0 and pyprecice v3.5.0 are built from source into `ext/precice`:
  - MPI communication against the env's OpenMPI 5;
  - no Python actions, no Fortran;
  - `-j4`; the build takes 47 s and peaks at 2.1 GB.
- A pixi feature `precice`, in the default env, adds only `gxx 16.2`, `cython`, `pkgconfig` and `setuptools-git-versioning`. The tasks are `clone-precice` and `install-precice`.
- **Checks:**
  - pybFoam, neofoam, precice, dolfinx and mpi4py import in one process with a single `libmpi`;
  - `get_version_information()` reports `PETSC_MAPPING=N`.

**Design (NeoFOAM)**
- **Interface:** a `CouplingBackend` protocol (`coupling_op`, `time_step`). The region code is shared with the native backend (`Participant`, ports, op placement, `wraps`, the time-step slot); only the op body and the time step come from the backend.
- **Config:** `system/precice.yaml`, separate from `coupling.yaml`, which requires native exchanges.
  ```yaml
  region: fluid
  participant: Fluid
  config: ../precice-config.xml
  meshes: {interface: Fluid-Mesh}      # port -> preCICE mesh
  wraps: {operations: [inner_loop]}
  ```
  Data names follow a convention: the `@coupled` data field name is the preCICE data name.
- **Mesh vertices:** face centres, cut to the mesh dimension.
- **Time step:** `min(own Δt, get_max_time_step_size())`.
- **Lifecycle:** the participant is initialized lazily and `finalize`d when the coupling ends.
- **Checkpoints:**
  - `requires_writing_checkpoint` takes `iteration_state.snapshot`;
  - `requires_reading_checkpoint` restores it and runs another pass.
  - An implicit window that isn't complete after one step (subcycling) raises an error, because the snapshot holds no old-time values.
- **Mapping, acceleration and convergence** come from `precice-config.xml`.
- **Limits:** one preCICE region per process; serial; no yaml field ports; scalars tested, vectors not yet.

**Results**
- 7 new tests with two processes, with `b`'s faces in reverse order so the nearest-neighbour mapping is really exercised:
  - explicit;
  - implicit with constant and with Aitken relaxation, which reach the fixed point x = 28/9 and y = 14/9 to 1e-8;
  - without declared state the implicit case diverges (x reaches about 1e17); with the restore disabled, the tests fail.
- `framework/coupling` passes (265); `solver/multiRun` passes (85, 1 xfail). ruff is clean.

**Open, with recommendations**

| Topic | Recommendation |
|---|---|
| `final` ops inside a wrapped preCICE scope run on every pass (preCICE decides convergence only after a pass) | Accept. Keep writers and other `final` ops outside the wrapped scope, as the solid's `write_output` already is. |
| `precice.yaml` separate from `coupling.yaml` | Keep it separate for now. Merge only if `coupling.yaml` is relaxed anyway. |
| Field ports for preCICE regions | Add them in loop 5 if the fluid case needs them |
| MPI for preCICE regions | Later |

## Loop 5: preCICE in `coupling.yaml`, flow over heated plate through preCICE

**User decision:** preCICE is a variant of a coupling in `system/coupling.yaml`. `system/precice.yaml` is removed.

**Design (NeoFOAM)**
- **Config:** each `couplings` entry has a discriminator `type`.
  - `native` is the default, with today's fields (`CouplingLoopConfig`). Its `type` is left out of `model_dump`, so existing dumps don't change.
  - `precice` is the new `PreciceCouplingConfig` in `framework/coupling/config.py`:
  ```yaml
  couplings:
    - type: precice
      name: precice              # default; the op is <region>.<name>
      region: fluid
      participant: Fluid
      config: ../precice-config.xml
      meshes: {interface: Fluid-Mesh}       # port -> preCICE mesh
      wraps:
        fluid: {operations: [inner_loop]}   # keyed by region, as a native loop's
  ```
- **The union:** validated by a `PlainValidator` that dispatches on `type`, not by pydantic's tagged union.
  - A tagged union puts the tag into every error location (`couplings.0.native.scheme`); with the validator, errors keep today's locations.
  - An unknown `type` raises `unknown coupling type`.
  - The JSON schema shows both models.
- **What changed on purpose:**
  - `exchanges` defaults to `[]`; it used to need at least 1 item. `couplings` still needs at least 1.
  - No existing test changed.
- **Checks on load:**
  - at most one `precice` coupling per file, since preCICE runs one participant per process;
  - loop names are unique across both kinds;
  - a region doesn't couple both natively and through preCICE;
  - `wraps` names only the preCICE region.
  - Whether the case runs the region is checked in `participant_exchanges`.
- **Loader:** `CouplingConfig.participant_exchanges` builds the native couplings plus the preCICE one, and `multiRun.couplings()` is back to its pre-loop-4 form.
- **Package layout:** `precice/config.py` (`PreciceConfig`) is deleted, and `precice/__init__` exports only the backend; this avoids a circular import with `config.py`.

**NeoFOAM changes**
- `framework/coupling/config.py`: the union, `PreciceCouplingConfig`, `CouplingConfig.precice()`, and `_check_precice`.
- `framework/coupling/__init__.py`: exports `PreciceCouplingConfig`.
- `framework/coupling/precice/{__init__,backend}.py`: docstrings and the `ImportError` text.
- `solver/multiRun/multiRun.py`: reverted to reading only `coupling.yaml`.
- **Tests:**
  - the loop 4 cases now use `system/coupling.yaml`;
  - `precice_region_worker.py` reads it;
  - `test_precice_config.py` has 4 tests plus 7 rejection cases: unknown type, no meshes, a typo, wraps of another region, two preCICE couplings, a duplicate loop name, and a region both native and preCICE.

**The example:** `examples/flow_over_heated_plate_precice/`
- `precice-config.xml`:
  - after preCICE's tutorial, but with the sides of the native case: the fluid is Dirichlet, reads `T` and writes `q`;
  - serial-implicit, the fluid first;
  - nearest-neighbour mapping on the reading side;
  - Aitken with initial relaxation 0.1 on `T`;
  - relative convergence 1e-5 on `T` and `q`, at most 30 iterations;
  - sockets with `exchange-directory=".."`;
  - `T` is initialized with the plate's 310 K, as the fluid's own wall temperature is in the native first iteration.
- **Data names:** the `@coupled` field names `T` and `q`. Both sides use NeoFOAM's convention, `q` into the fluid, exactly as in the native exchange, and the results match the native run.
- **One region per process:**
  - multiRun runs every region in `participants`, so each participant is its own multiRun case with one region: `fluid-neofoam/` (with `fluid/` inside) and `solid-fenicsx/` (with `solid/` inside). The region files are copies of the native case's.
  - `Allrun` starts both with `python -m neofoam_mechanics.solver` in the background, each in its own directory.
  - No region-selection option was needed.
- **No changes needed** to `fenicsxSolid`, `incompressibleFluid` or any field ports: the BC-bound and `solid.yaml` ports are enough.

**Results** (t = 1 s, `OMP_NUM_THREADS=1`, 6 GB cap)

| | preCICE | native fenicsxSolid | native heatConductionNeoN | preCICE tutorial |
|---|---|---|---|---|
| mean fluid wall T | 303.729 K | 303.729 K | 303.751 K | 303.77 K |
| plate top, preCICE − native | max 4.1e-6 K | | | |
| fluid passes per time step | 9.74 (max 14; all 100 windows converge) | 12.44 (including the final pass) | | |
| runtime | 95 s, both participants (peak RSS 373 MB) | 119 s, whole `./Allrun` (peak RSS 406 MB) | | |

**Tests**
- NeoFOAM `framework/coupling` and `solver/multiRun` with the overlay: 359 passed, 1 xfail. The preCICE tests: 16 passed.
- ruff is clean, and mypy strict is clean on the changed modules. The only error is the env's missing `types-PyYAML`, which predates this loop.
- neofoam_mechanics: 47 passed and 4 skipped (installed neofoam); 55 passed and 1 skipped (overlay). lint and type-check are clean.

**Open, with recommendations**

| Topic | Recommendation |
|---|---|
| `wraps` of a preCICE coupling is keyed by region, which repeats `region` | Keep it, for the same shape as a native loop. The alternative is a bare `wraps: {operations: [...]}`. |
| Field ports (`ports:`) for a preCICE region | Not supported: `check_field_ports` sees only native exchanges, so the port would be reported as "in no exchange". Add it when a case needs it. |
| One multiRun case per participant | Keep it; it is preCICE's tutorial layout. A `-region` option for multiRun would save copying the region files. |
| Native and preCICE iteration counts differ (12.44 vs 9.74 passes) | The native loop runs one final pass after convergence, and the two Aitken implementations differ in which data they relax. This isn't a bug. |

## Spike: preCICE algorithms inside the native coupling

User decision: preCICE comes into `coupling.yaml` both ways:
- as a coupling type (`type: precice`), done in loop 5;
- with its algorithms selectable as variants of native couplings.

A spike (no repository changes; files in the session scratchpad `precice_spike/`) tested how to get the second.

| Option | Result | Evidence |
|---|---|---|
| Two `precice.Participant`s in one process, on two threads | Works only with three fixes. Stock: deadlock or crash. | **1.** Stock pyprecice holds the GIL in `initialize`/`advance`, so it deadlocks; a ~15-line `nogil` fork fixes it. **2.** Concurrent construction races in `setupLogging`; construct under a lock. **3.** `profiling::EventRegistry` is not thread-safe even with profiling off: heap corruption, 6/30 runs pass; patching libprecice with a mutex fixes it. With all three fixes: 30/30 runs with nearest-neighbour + IQN-ILS, 15/15 with RBF + IQN-ILS, 15/15 with RBF + IQN-IMVJ, 15/15 with `COMM_SELF`. |
| The same over `m2n:mpi` | Fails | `MPI_Comm_accept` gives `MPI_ERR_INTERN` with OpenMPI 5 singletons here, even with two separate processes |
| Both participants alternating on one thread | Deadlock | `initialize`/`advance` are blocking handshakes between the participants |
| Binding preCICE's acceleration/mapping classes directly | Not realistic | Only 99 public API symbols are exported; the internals (cplscheme, mesh, time, IntraComm) would have to be built and bound: 1–2 weeks plus maintenance |
| Native port into NeoFOAM's strategies | Recommended | A 51-line IQN-ILS prototype matches preCICE on a toy case (d = 0.61702). On a stiff 40-dof case it needs 17,3,3,3 iterations per window with reuse of 2 past windows, against Aitken's 199,159 and a false convergence (error 0.34). |

**Conceptual problem with in-process preCICE:** a `Participant` owns the whole coupling loop, so it can't be a selectable strategy inside the native loop. It would also mean maintaining a pyprecice fork and a libprecice patch.

**Recommendation: native ports in `framework/coupling/strategies`**

| Port | Effort |
|---|---|
| IQN-ILS (QR filter, preconditioner, reuse of past windows) | 1–2 days |
| RBF mapping (Gaussian / Wendland, consistent and conservative; scipy) | 1–2 days |
| preCICE's convergence measures | Hours |
| IQN-IMVJ | Optional, 2–3 days |

- preCICE's own unit tests (`ext/precice-src/src/acceleration/test`) serve as the reference.
- Real preCICE stays available as `type: precice` for coupling to external solvers.
- **Limit:** NeoFOAM accelerates per exchange. Parallel-implicit or quasi-Newton across several exchanges at once needs a joint-acceleration hook.

## Loop 6: preCICE's algorithms as native strategies (bindings)

**User decisions**
- Bind preCICE's real algorithm classes; don't port them to Python (this overrides the spike's recommendation).
- The bindings live inside NeoFOAM, in `src/bindings/precice_algorithms`, behind `NEOFOAM_WITH_PRECICE_ALGORITHMS` (default OFF). All three come in this loop: IQN-ILS, the convergence measures and RBF mapping.
- No PETSc: only Eigen RBF solvers (`rbf-global-direct`, `rbf-pum-direct`).
- From loop 5:
  - keep `wraps` of a preCICE coupling keyed by region;
  - the multiRun `-region` option, field ports for a preCICE region and the iteration-count note are **not** accepted for now.

**Build**
- libprecice hides every non-API symbol, so the module compiles preCICE's sources itself.
  - `CMakeLists.txt` reads the `.cpp` list from `$PRECICE_SOURCE_DIR/src/sources.cmake`, generates `versions.*`, `Version.h` and `export.h`, and builds a static `precice_internals`:
    - serial (`PRECICE_NO_MPI`), no PETSc, Ginkgo, Kokkos or Python actions;
    - unity build per preCICE directory, as preCICE does;
    - linked against the env's Boost (log, log_setup, program_options, thread), Eigen, libxml2 and preCICE's bundled fmt.
  - Statically linked nanobind 3.0.1, numpy/Eigen arguments only; nothing is shared with `neofoam_bindings`.
  - The module exports no `precice::` symbol, so it doesn't clash with pyprecice's libprecice in the same process (checked: both import and run together).
  - The project builds standalone or as a subdirectory of NeoFOAM's top-level CMake with the option on (configure checked through a wrapper project).
  - preCICE's `add_subdirectory` was not usable: it hard-codes `add_library(precice SHARED)` and `CMAKE_BINARY_DIR`, and its install rules would run.
- `pixi run install-precice-algorithms`:
  - builds in `ext/build-precice-algorithms`, `-j4`, under a 12 GB cap, and installs into the env's `neofoam/`;
  - `PRECICE_ALGORITHMS_SRC` points at the NeoFOAM checkout (default `$NEOFOAM_SRC`, which doesn't contain the module yet);
  - full build: **70 s, peak RSS 1.57 GB**; incremental: ~30 s.
- Module init:
  - profiling `Mode::Off`, since the registry would otherwise queue entries forever;
  - `IntraComm::configure(0, 1)`: without it the size is -1, and the conservative global RBF loops over "secondary ranks" and segfaults.
  - Every call into preCICE holds one module mutex.

**yaml API** (option names after preCICE's xml; snake_case works in Python)

```yaml
exchanges:
  - ports: {fluid: interface, solid: top}
    mapping:
      type: rbf                # also: rbf-pum-direct, rbf-global-direct
      constraint: consistent   # or conservative
      polynomial: separate     # on (global only), off
      basis-function: {type: compact-polynomial-c6, support-radius: 0.1}
      # pum only: vertices-per-cluster, relative-overlap, project-to-input
couplings:
  - name: cht
    exchanges:
      - name: interface
        acceleration:
          type: iqn-ils
          initial-relaxation: 0.1
          enforce-initial-relaxation: false
          max-used-iterations: 100
          time-windows-reused: 10
          filter: {type: QR3, limit: 1.0e-2}          # QR1, QR1-absolute, QR2
          preconditioner: {type: residual-sum, freeze-after: -1, update-on-threshold: true}
          data: [T]            # primary data; default all, the rest secondary
    convergence:
      - {type: absolute, data: T, limit: 1.0e-6}
      - {type: residual-relative, data: T, limit: 1.0e-3}
      - {type: absolute-or-relative, data: q, abs-limit: 1.0e-8, rel-limit: 1.0e-5}
      - {type: relative, data: T, limit: 1.0e-5}    # the native one, same formula as preCICE's
```

- **Defaults:**
  - IQN-ILS: preCICE's `DefaultValuesIQNILS`.
  - Mappings: `rbf` uses the alias's PUM defaults (100 vertices, 0.3 overlap); `rbf-pum-direct` uses 50 and 0.15.
  - The default basis function is thin-plate-splines.
- **Basis-function checks:**
  - compact functions need `support-radius`;
  - (inverse) multiquadrics need `shape-parameter`;
  - gaussian takes exactly one of the two.
- **Mapping geometry:** axes along which no point spreads drop out, as preCICE's dead axes do: a 2-D case's z.
- **`relative` naming:** preCICE's `relative` would collide with the native `relative`. Both use the same formula (a test checks this), so `relative` stays native.

**Protocol (NeoFOAM changes)**

| Change | Where |
|---|---|
| `CouplingAcceleration.converged(sent)`, a no-op by default. The leader calls it with the final iteration's output of the exchange's carried streams; this is preCICE's `iterationsConverged`. A plain function as acceleration is skipped. | `strategies/acceleration.py`, `loop/_leader.py` |
| `CouplingConvergence.new_series()`, a no-op by default. The leader calls it at iteration 0 of each coupling, for residual-relative. | `strategies/convergence.py`, `loop/_leader.py` |
| `IQNILSAcceleration`: the first call initializes and passes through; every later call is `performAcceleration` with what the last iteration took in and what it gave back; `converged` closes the window (moving it by 1). | `strategies/acceleration.py` |
| Each (stream, field) is one preCICE coupling data (dimension 1), so the preconditioner scales each separately. | binding `acceleration.cpp` |
| The compiled module is imported lazily when a strategy is built. Without it, `ImportError` names `-DNEOFOAM_WITH_PRECICE_ALGORITHMS=ON -DPRECICE_SOURCE_DIR=...`. | `strategies/precice_algorithms.py` |

- **Why the hook:** closing a window at the next window's iteration 1, with that iteration's data, puts a column mixing two windows into V/W. On the 40-dof case, the first quasi-Newton step then reproduces the old point exactly, and the windows "converge" falsely in one iteration (error 1.26). With the final iteration's data, the column belongs to one window.

**Tests** (NeoFOAM, `test/framework/coupling/precice_algorithms/`; each module is skipped without the compiled module)

| Test | Result |
|---|---|
| preCICE's `testVIQNPPWithoutSubsteps` and `testILSQR1WithSecondaryData` through the binding | values to 1e-12 (`-0.563401340929692…`, `-0.565217391304349…`) |
| Spike toy, through `IQNILSAcceleration` | 4, 1, 1 iterations; d = 0.61702 |
| Spike 40-dof case, `time-windows-reused: 2` | 17, 7, 2, 2 (the native port took 17, 3, 3, 3); error 1e-10; Aitken 199, 159 |
| Native loop, fake regions, yaml `acceleration: {type: iqn-ils, time-windows-reused: 2}`, serial, 60 iterations at most | IQN-ILS converges in 18 passes (with the final one), error < 1e-7; Aitken 0.1 doesn't converge in 60 and warns |
| Measures, hand-computed changes (5, then 0.5; relative 0.0925) | absolute, absolute-or-relative, residual-relative (with restart per time step), all streams of a data; preCICE `relative` matches native `relative` |
| RBF on 40 → 15 scattered points at constant z (`rbf`, global TPS, PUM C6, global gaussian) | consistent: a linear scalar and a vector field exact to 1e-12; conservative: sums kept to 1e-12 |
| Option parsing and errors | xml names through the yaml `TypeAdapter`s, basis-function checks, PUM with `polynomial: on`, points on a line |
| Leader | the final iteration's data reaches `converged` once; `new_series` runs once per time step |
| Missing module | `ImportError` with the option, for iqn-ils, absolute and rbf |

- **Changed fixtures:** the loop 5 config tests used `rbf`, `absolute` and `iqn-ils` as their "unknown type" examples. They now use `nearest-projection`, `relative-change` and `iqn-imvj`.
- **Runs:**
  - `framework/coupling` + `solver/multiRun` with the overlay: **399 passed, 1 xfail** (359 before, plus 40 new);
  - ruff: clean;
  - mypy strict: clean on the changed modules and new tests. The only error is the env's missing `types-PyYAML`, which predates this loop.
  - clang-format (18; CI pins 17) and cmake-format/lint 0.6.13 were applied to the new C++ and CMake files.
  - The compiled module is importable in the overlay through a symlink: `$S/overlay/neofoam/precice_algorithms.cpython-312-x86_64-linux-gnu.so` → the env's installed module.

**Limits**
- **Per exchange:** IQN-ILS sees one exchange's carried streams. Parallel-implicit across several exchanges (preCICE's usual parallel IQN on all data) needs a joint-acceleration hook in the leader.
- **Serial only:** the module runs preCICE serially, so a decomposed region would accelerate rank-local data with rank-local norms. `IntraComm` would have to be wired to NeoFOAM's MPI communicator.
- **Threads:** the leader calls acceleration and convergence on its own thread, and a bound mapping runs on the receiving region's thread. All calls hold the GIL and the module mutex, and preCICE's singletons in the module are its own copies. Boost.Log's core is shared with pyprecice (shared Boost), so preCICE warnings go through whichever sinks exist; with none, Boost's default sink prints them to stderr with a timestamp. Example: "coupling residual equals almost zero" when a time step converges in its first iteration.
- **Final iteration:** NeoFOAM accelerates the data carried into the final iteration too, which preCICE doesn't do after convergence. That adds one near-zero secant per time step; the QR filter handles it.
- **Not bound:** IQN-IMVJ, Aitken/constant (native exist), bounds (`on-bound-violation`), `strict`/`suffices`/`min-iterations` per measure, `rbf-global-iterative` (PETSc), scaled-consistent constraints, data `scaling` for the constant preconditioner (all 1), and `reduced-time-grid=false` (no substeps exchanged).

**Open, with recommendations**

| Topic | Recommendation |
|---|---|
| preCICE's `relative` collides with the native `relative` | Keep the native one (same formula, tested equal). The alternative is `precice-relative`. |
| preCICE warnings on stderr without a sink | Add a module function to raise Boost.Log's threshold, or install a sink filtered to the module's records, when a case wants quiet logs. |
| A wheel build (`SKBUILD`) with the option on | Untested. It needs `PRECICE_SOURCE_DIR` in `[tool.scikit-build.cmake.define]`, and the module installs to `neofoam/`. |
| Joint acceleration of several exchanges | Add when a parallel-implicit case needs it; the binding already takes any number of data. |

## Loop 7: FSI, perpendicular flap (native coupling)

**Build:** NeoFOAM from the worktree, with the local pybFoam bundled
- New pixi task `install-neofoam-local`. It mirrors `install-neofoam`:
  - `-j4`, a 12 GB cap, `sdist.include=…/loop`, OpenFOAM sourced;
  - the source is `$NEOFOAM_LOCAL_SRC` (default: the coupling-state worktree);
  - `-DCPM_pybFoam_SOURCE=$PYBFOAM_LOCAL_SRC` (default `../pybFoam`);
  - its own build dir, `build/neofoam-local`;
  - it uninstalls the PyPI pybFoam first, because the wheel ships `pybFoam/` itself.
  - `install-neofoam` is unchanged.
- Result: **713 s, peak RSS 2.26 GB** (the largest single process). `neofoam.precice_algorithms` survived the reinstall; it imports and runs.
- pybFoam (`movePoints`, `pointVectorField`, `dynamicFvMesh.New`, `==`), neofoam, dolfinx and precice_algorithms import in one process. The scratchpad overlay is no longer used. Python edits in the worktree are copied over the installed package (`.py` only).

**Design (NeoFOAM)**

| Topic | Decision |
|---|---|
| Point data | New `PointData` (entity `point`) next to `FaceData`. `PatchPoints(name)` is a location with entities `("point",)` and geometry `MeshGeometry.patch_points(name)`, an optional method. |
| One port, two locations | A `Patch` holds `face` **and** `point` data. `Geometry` gets `entities` (a patch's `{"point": …}`) and `of_entity()`. The loop op binds one mapping **per received stream**, each from the sender's geometry of the sent entity to its own geometry of the received entity. The row check takes the stream's entity. The FSI port is therefore one `Patch("flap")`: it sends `WallTraction` at the face centres and receives `WallDisplacement` at the points. |
| Mappings | Nearest-neighbour and RBF map `face↔point` and `point↔point`; identity maps `point→point`. RBF dead axes now come from the RBF system's points only (consistent: the sent ones; conservative: the received ones). Before, they came from both point sets, and a 2-D OpenFOAM patch (z = 0 and 1) against a dolfinx patch (z = 0) kept a z axis along which the source does not spread. |
| Limits | Point data raises `NotImplementedError` on a region spread over MPI processes (the shared patch points need a global numbering) and in a preCICE coupling (one mesh per port at its face centres). |
| Data models | `WallTraction(FaceData){traction}` and `WallDisplacement(PointData){D}` in `neofoam/solver/regions.py`. neofoam_mechanics keeps its local copies; `WallDisplacement` there is `FaceData`, at the dofs. They pair by field name, and the mapping takes the solid's face (dof) points onto the fluid's patch points. |
| `wall_traction(U, p, rho, patch, nu_eff)` | numpy, in `neofoam/foam/forces.py`. It computes `rho (p Sf + Sf·(−nu_eff devTwoSymm(fvc::grad U)))/|Sf|`, as `fluidStructure.cpp` and the forces function object do. **Deviation:** `nu_eff` is an argument (a number or per face), because pybFoam has no registry lookup of the turbulence model. The port passes `nu + nut` of the patch. |
| Region mesh | No new code: the base already selects `dynamicFvMesh.New(arglist, runtime)` when the case has `constant/dynamicMeshDict`. A multiRun region is its own case (`-case <region>`), so the dictionary is `<region>/constant/dynamicMeshDict`, not `constant/<region>/…`. **Fixed:** `new_mesh` and `refuse_mesh_refinement` looked in the working directory (the multiRun root); they now take the region's case dir. `dynamicFvMesh.New(io)` is not needed in this layout. |
| FSI port | `CoupledDisplacement` in `incompressibleFluid/coupled_patches.py`, chosen by `coupled coupledDisplacement;` on a `fixedValue` patch of `0/pointDisplacement`, in the same way as `coupledTemperature` on `0/T`. `receive`: `pointDisplacement.boundaryFieldRef()[patch] == D`. `send`: `wall_traction` with `rho` from `constant/transportProperties`. It raises without `rho`, or when the mesh doesn't move. The written `pointDisplacement` keeps its `coupled` entry, through `keep_coupled_entries`. |
| Mesh update | Already the head of the wrapped `inner_loop` (pimple's `mesh_update`, `firstIter`). Each pass: restore → receive D → `inner_loop` → `controlledUpdateMesh` (displacementLaplacian from `points0`) → correctPhi → PISO. |
| Declared state | `U`, `p`, `phi` (fields) plus objects: `mesh` (points), `Uf`, `cellDisplacement`, `pointDisplacement`. Point fields were added to the pybFoam handlers (copy, `==`). |

**yaml API**
```
# fluid/0/pointDisplacement
flap { type fixedValue; coupled coupledDisplacement; value uniform (0 0 0); }
```
```yaml
# solid/constant/solid.yaml (neofoam_mechanics)
mesh: {type: rectangle, …, groups: {flap: [xmin, ymax, xmax]}}
mechanical: {dynamic: true, patches: {ymin: {type: fixed}, flap: {type: coupledForce}}}
# system/coupling.yaml
exchanges: [{name: interface, ports: {fluid: flap, solid: flap}, mapping: nearest-neighbor}]
couplings:
  - name: fsi
    scheme: serial
    maxIterations: 50
    exchanges: [{name: interface, acceleration: {type: iqn-ils, initial-relaxation: 0.5,
                 max-used-iterations: 100, time-windows-reused: 15, filter: {type: QR2, limit: 1.0e-2}, data: [D]}}]
    convergence: [{type: relative, data: D, limit: 5.0e-3}]
    wraps: {fluid: {operations: [inner_loop]}, solid: {operations: [solve_solid]}}
```

**neofoam_mechanics changes**
- **Patch groups:** `Rectangle`/`Box` take `groups: {flap: [xmin, ymax, xmax]}`, one patch made of several sides. A coupled port is one patch, and the fluid's `flap` covers three sides.
- **Bug fix:** the solid's `write_output` is now `final=True`. As an op downstream of `solve_solid` it ran in every coupling pass, and the VTKHDF got one step per pass at write times. `flow_over_heated_plate`'s file had, for example, 0.8 eleven times; `compare.py` read the last one, so its results stand.
- **Dynamics verified:** generalized-alpha (α_m 0.2, α_f 0.4, γ 0.7, β 0.36) and the Newmark update are correct. `tests/test_dynamics.py` runs the flap under a step traction through `coupledForce`:

  | | Simulated | Analytic | Tolerance |
  |---|---|---|---|
  | First-mode period | 1.628 s | 1.617 s (Euler-Bernoulli, plane strain) | 2 % |
  | Mean tip deflection | 3.48e-4 m | 3.41e-4 m (static) | 3 % |
  | Overshoot | 2.06× static | | |

- **`examples/perpendicular_flap/`:** the fluid case files from `feat/fsi` with the coupled entry; `solid.yaml`; `coupling.yaml`; `Allrun`/`Allclean`/`README.md`. `run.py` is multiRun plus an execution observer that writes `results/probes.csv` per step. `plot.py` makes the figures. `compare_acceleration.py` (`./Allcompare`) runs the Aitken and tight-convergence variants.

**Results** (5 s, 500 steps, **69 s wall**, peak RSS 0.40 GB, `OMP_NUM_THREADS=1`)

| t [s] | tip x, this | preCICE OF+FEniCS | feat/fsi |
|---|---|---|---|
| 0.25 | 0.0715 | 0.0715 | |
| 0.50 | 0.1633 | 0.1654 | |
| 0.75 (peak) | 0.1947 | 0.1986 | 0.195 |
| 1.00 | 0.1403 | 0.1452 | |

- **Convergence:** all steps converge. The fluid mesh's flap top follows the solid tip to 1.3e-3 m, about the convergence limit.
- **Iterations per step**, the final pass included:

  | Convergence | IQN-ILS | Aitken 0.5 |
  |---|---|---|
  | Relative 5e-3 | 3.98 (max 8) | 3.86 (max 4) |
  | Relative 1e-5 | 4.03 | 4.84 |

  With ρ_f/ρ_s = 1/3000 the coupling is weak, and IQN-ILS only pays off at the tight limit.
- **Figures:** `examples/perpendicular_flap/figures/{tip_displacement, coupling_iterations, flow_0p7s, flow_1p5s}.png`.

**Tests**
- **NeoFOAM, new:**
  - `test/framework/coupling/test_patch_points.py` (10);
  - `test/foam/test_forces.py` (7): shear-flow traction exact to 1e-12 on bottom, top and sides; per-face `nu_eff`; `patch_points` order;
  - `test/solver/incompressibleFluid/test_fsi_wall.py` (4), with a fake `wallMotion` region. It checks that the patch points end at their start plus D to 1e-12, that the traction the wall got equals the fluid's own at the nearest faces, and that 3 passes per step end on the U of 1 pass to 1e-10. Without the declared state it fails.
- **NeoFOAM, updated:** the expected "kinds" messages in 2 existing tests, and the `test_data` regex.
- **NeoFOAM runs:**
  - `framework/coupling`, `solver/multiRun`, `foam`, `io` and the new tests: **734 passed, 1 xfail**.
  - `test_heated_plate.py` and `test_coupled_patches.py` fail in this worktree before any change: their `fluid/system/controlDict` is git-ignored (`test/**/system/controlDict`) and absent, so blockMesh fails. `test_fsi_wall.py` writes its own controlDict for that reason.
- **neofoam_mechanics:** 57 passed, 1 skipped (the existing CLI skip). lint and type-check are clean.

**Open, with recommendations**

| Topic | Recommendation |
|---|---|
| IQN-ILS's second pass of a step hands the fluid its previous input unchanged (seen in step 2: 0.000455 twice, while the solid gave 0.00140). That is one wasted pass, and it explains IQN ≈ Aitken at 5e-3. Likely the reused columns, including loop 6's "near-zero secant" of the final iteration. | Investigate in the loop 6 binding: skip the final iteration's column, or take preCICE's first-iteration relaxation in a new window. |
| Point data across MPI processes and through preCICE | Add when needed (a global point numbering; a second preCICE mesh per port). |
| `wall_traction`'s `nu_eff` argument | Keep it. Alternative: a `nuEff(patchi)` forwarder on `FallbackHandle`. |
| neofoam_mechanics' local `WallDisplacement` is `FaceData` | Switch it to `PointData` (with `SolidGeometry.patch_points` = dofs) once the NeoFOAM pin has `PointData`. |
| Ops downstream of a wrapped op run in every pass | Done for the solid's writer (`final=True`). The fluid's `write_output` still writes every pass on write steps; it overwrites, so it only costs time. Recommend `final=True` in fieldWriter. |
| `-case` layout vs `constant/<region>` | `dynamicFvMesh.New(io)` is unused; keep it in pybFoam for `-region` cases. |

## Loop 8: finishing FSI (IQN-ILS at a time step's start, fluid writes, strong coupling)

**IQN-ILS's wasted pass: root cause and fix**
- **Symptom (loop 7):** the second pass of a time step handed the fluid its first pass's input again.
- **Cause:** the leader's iteration 1 carries what the regions sent at iteration 0, before any solve of the new step: the solid's converged D of the last step. `IQNILSAcceleration` ran `performAcceleration` on it.
  - preCICE treats that call as the first iteration of the new window: no column, but it stores x̃ and the residual.
  - Iteration 2, the first real evaluation, then added the column (x̃₁ − x̃_old, r₁ − r_old). It mixes two windows, which is loop 6's "column mixing two windows", one call later.
  - The least-squares step with that column returns x̃_old, the input of pass 1.
- **Not the cause:** the final iteration's near-zero secant.
- **preCICE's sequence:** `BaseCouplingScheme::doImplicitStep` calls `iterationsConverged` on convergence and then `moveToNextWindow` + `storeIteration`. The partner gets the converged values unaccelerated. The window's first `performAcceleration` comes after its first evaluation (`_firstIteration`).
- **Fix** (`strategies/acceleration.py`): IQN-ILS passes iteration 1 through unchanged, as constant and Aitken already do, and keeps it as the input of iteration 2.
  - It still raises if `converged()` didn't close the step before.
  - Neither the binding nor the leader changes.
- **Evidence:** the Leader driven directly over 4 time steps, serial, on the 40-dof problem:
  - before: pass 2 of step 1 received −0.78263 twice; iterations 18, 4, 5, 8;
  - after: 18, 3, 3, 3.
- **Regression test:** `test_iqn_ils_takes_a_quasi_newton_step_in_a_time_steps_second_iteration`.
  - The second iteration of time step 2 must be 1000× closer to the step's solution than the first.
  - It fails without the fix (ratio ≈ 1).

**Loop 6's numbers again** (`test_iqn_ils.py`'s `_solve` now iterates like the leader: iteration 1 takes what the partner sent last; counts are evaluations until two deliveries agree)

| Case | Loop 6 | Loop 8 | Why |
|---|---|---|---|
| preCICE's unit tests through the binding | 1e-12 | unchanged | they call the binding directly |
| Toy | 4, 1, 1 | 3, 1, 1 | The first evaluation is now relaxed (initial relaxation), not passed raw. preCICE's 4 measures the partner's answer against its input, which agrees one evaluation after two deliveries do. |
| 40-dof, `time-windows-reused: 2` | 17, 7, 2, 2 | **17, 2, 2, 2** | the wasted, mixed-window step is gone (native port: 17, 3, 3, 3) |
| 40-dof, Aitken 0.1 | 199, 159 | 192, 117 | iteration 1 is now the start data, so Aitken's first relaxation acts on the first evaluation |
| Native loop, one time step | 18 | 18 | one step has no window start after `converged` |

**Fluid output once per time step: already the case**
- `fieldWriter.write_output` has been `final=True` since NeoFOAM `437d4d3ca8`. In the flap, it also sits outside the fluid's coupling loop, which wraps only `inner_loop`.
- **Checked:**
  - an execution observer and `strace` on a 4-step flap run (writeInterval 2) saw one `write_output` per step and region, and one open-for-write per file and write time.
- Loop 7's open item was wrong.
- **New test:** `test_fsi_wall_fluid_writes_once_per_time_step`. 3 passes per step, `writeInterval 1`: the fluid's `write_output` ran at 0.01 and 0.02 only.
- Uncoupled runs are untouched: no code changed, and a `final` op with no wrapping loop runs every step.

**Strongly coupled flap**
- **Variant:** the flap's density goes from 3000 to 1 kg/m³, the fluid's. The Reynolds number, load and stiffness are unchanged; only ρ_s/ρ_f goes from 3000 to 1 (heart valve in blood ≈ 1.1).
- **Coupling strength:** the added mass is ≈ π/4 ρ_f L² against ρ_s t L, about 8× the flap's mass.
- **Why not the alternative:** raising the fluid's density instead would need the inflow or ν scaled by 3000 to keep the load, which changes the flow regime. Lowering the solid's density is one number.
- **Relaxation:** initial relaxation 0.5 diverges in the first step for IQN-ILS and Aitken (the mesh tangles). The variant uses 0.1, and constant relaxation uses 0.2.
- **Run:** 1 s, 100 steps, relative 5e-3; about 10 to 14 s wall each.

| | mean | 0–0.1 s | 0–0.3 s | max | not converged |
|---|---|---|---|---|---|
| IQN-ILS 0.1, loop 7 code | 2.94 | 5.0 | 4.17 | 6 | 0 |
| **IQN-ILS 0.1** | **2.40** | **4.1** | **3.17** | 6 | 0 |
| Aitken 0.1 | 3.51 | 6.7 | 4.70 | 10 | 0 |
| constant 0.2 | 2.83 | 8.0 | 4.77 | 13 | 0 |

- **Limit:** after ≈ 0.25 s the flap rests at its static deflection (tip 0.094 m). Viscosity damps it (ν = 1 m²/s), so the means over 1 s are dominated by 2-iteration steps.

**Original flap with the fix** (5 s, 500 steps, all converged)

| | Loop 7 | Loop 8 |
|---|---|---|
| IQN-ILS, relative 5e-3 | 3.98 (max 8) | **2.93** (max 4) |
| IQN-ILS, relative 1e-5 | 4.03 | **3.02** |
| Aitken 0.5, 5e-3 / 1e-5 | 3.86 / 4.84 | unchanged |
| Tip x at 0.25, 0.5, 0.75, 1 s | 0.0715, 0.1633, 0.1947, 0.1403 | 0.0715, 0.1633, 0.1947, 0.1402 |
| Fluid flap top vs solid tip | 1.3e-3 m | 5.4e-6 m |
| Wall | 69 s | 51 s |

**Example changes**
- `compare_acceleration.py`: variants `strong-iqn`, `strong-aitken` and `strong-constant` (a case edit beside the coupling.yaml edit).
- `plot.py`: `coupling_iterations_strong.png`, and variant summaries with max and unconverged steps.
- `README.md`: new numbers, and a strong-coupling section.

**Tests**
- **NeoFOAM:**
  - `framework/coupling`, `solver/multiRun`, `foam`, `io` and `test_fsi_wall.py`: **707 passed, 1 xfail**.
  - `solver/incompressibleFluid` (not slow): 142 passed, 3 skipped. All failures are environmental and unrelated:
    - 29 errors: MPI tests, `MPI_Init` crashes in this env;
    - `test_heated_plate` (2): the git-ignored controlDict, known since loop 7;
    - `test_input_validation` (1): a stale path to the `feat+postprocessing` worktree in its subprocess.
  - ruff and format: clean on the touched files.
  - mypy strict: only errors that predate this loop (`types-PyYAML`; `patch_points`/`resolve_solver` in `_fsi_wall_worker.py`, lines from loop 7).
- **neofoam_mechanics:** 57 passed, 1 skipped; lint and type-check clean.

**Open**

| Topic | Recommendation |
|---|---|
| The final iteration's near-zero secant (loop 6) is still added at `converged()` | Keep it. QR filters it, and it was not the cause. preCICE closes with the converging iteration's pair; matching that needs the leader to call `converged` before the final pass and not accelerate it. |
| The strong variant reaches a static state in 0.25 s | For a longer strongly coupled transient, lower ν (higher Re) or use an oscillating inflow. |

## Step 5: cleanup

- `a0e8033`: drop neofoam_mechanics' local VTKHDF fallback (`vtkhdf.py`) and the shims for an older neofoam; the framework writer is the only path.
- `3c48da3`: the solid sends NeoFOAM's `WallDisplacement` (`PointData`) instead of a local `FaceData` model. `SolidGeometry.patch_points` gives the coupled patch's dofs, the same rows as its face centres: the dofs are the patch points, the displacement their values. The fluid still sends traction as faces and receives displacement as points, so the solid side needs no face-to-point mapping; `coupling.yaml` keeps nearest-neighbour.
- The flap reruns bitwise identical (`results/probes.csv`: max |Δ tip x| = 0, iterations identical in all 500 steps):

  | | before | after |
  |---|---|---|
  | Tip x at 0.75 s (preCICE 0.1986) | 0.1947 m | 0.1947 m |
  | First-mode period | 1.628 s | 1.628 s |
  | Coupling passes per step | 2.93 | 2.93 |
  | Fluid flap top vs solid tip | 5.4e-6 m | 5.37e-6 m |
  | Wall | 51.0 s | 51.6 s |

## Step 6: typing and point data across processes

- `d5bb7ed` (neofoam_mechanics): mypy strict on the package; `pixi run type-check` clean; 56 passed, 1 skipped. neofoam has no `py.typed`, so its imports carry targeted `type: ignore`s.
- `4e1fb4210` (NeoFOAM): point data of a region on several processes. The root gathers each process's patch points, deduplicates shared points by coordinate (`unique_points`, within 1e-9 of the points' extent), holds each once, and scatters what it receives back to every process that holds the point.
- `ee64e6c4e` (NeoFOAM): point data through preCICE. A port's `meshes` entry is a name, or one per entity (`{face: A-Faces, point: A-Points}`); each process is a rank of the participant with its part of the meshes.
- **mpirun works in this environment.** The loop 8 note "`MPI_Init` crashes in this env" no longer holds: `test_mpi.py` and `test_precice_two_processes.py` run their `mpirun -np 2` workers (25 passed).

## Limitations

- Shared patch points are deduplicated by coordinates (tolerance 1e-9 of the extent), not by global point ids.
- No decomposed OpenFOAM run: the fluid has not run on several processes in an FSI or CHT case.
- A parallel preCICE participant launched by `multiRun` is untested; only the two-process test workers are.
- NeoFOAM's mypy pre-commit hook fails on 9 errors in files these commits do not touch, among them `pointScalarField`/`pointVectorField` missing from the pybFoam stubs.

## Open items

- Bump NeoFOAM's CPM pybFoam pin once `feat/point-fields-and-mesh-motion` is released.
- Upstream: a one-line fix for the `.gitignore` `loop/` entry that drops a package from the wheel (committed on `feat/coupling-state` as `0a43264e7`).
- Fix pybFoam's `np.array(field)` view bug.
- An MPI test for the state registry. The VTKHDF parts are tested with `mpirun -np 2`.
- Add `pointScalarField`/`pointVectorField` to the pybFoam stubs.
