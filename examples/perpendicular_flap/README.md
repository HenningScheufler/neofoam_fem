# perpendicular_flap — fluid-structure interaction, native NeoFOAM coupling

Laminar channel flow around an elastic flap fixed to the channel floor, after preCICE's
[perpendicular-flap](https://github.com/precice/tutorials/tree/develop/perpendicular-flap)
tutorial and NeoFOAM `feat/fsi`'s `tutorials/perpendicularFlap`. That tutorial used C++
bindings (`fluidStructure.cpp`) and NeoFOAM's `linearElasticity`. Here:

- the fluid (`fluid/`) is NeoFOAM's `incompressibleFluid` on a moving mesh, through
  pybFoam only;
- the flap (`solid/`) is neofoam_mechanics' `fenicsxSolid`: dynamic linear elasticity with
  generalized-alpha;
- `multiRun` couples them in one process, each region on a thread of its own.

```sh
./Allrun               # about 55 s for the 5 s
./Allcompare           # then Aitken and a tighter convergence (about 3 min)
./Allcompare --strong  # or the strongly coupled variants (about 3 min)
./Allclean
```

All options are in the case files:

| Option | File | Entry |
|---|---|---|
| end time | `system/controlDict.yaml` | `endTime: 1.0` |
| fluid on n processes | `system/controlDict.yaml` | `fluid: {solver: incompressibleFluid, processes: 2}` |
| flap on m processes | `system/controlDict.yaml` | `solid: {solver: fenicsxSolid, processes: 2}` |
| flap output | `solid/constant/solid.yaml` | `output: {writer: files, group: node}` |

Needs neofoam built with the local pybFoam (`pixi run install-neofoam-local`) and
`neofoam.precice_algorithms` for IQN-ILS (`pixi run install-precice-algorithms`).

## The coupling

| | fluid (`fluid/0.orig/pointDisplacement`) | flap (`solid/constant/solid.yaml`) |
|---|---|---|
| patch | `flap`: `fixedValue`, `coupled coupledDisplacement;` | `flap` = `{xmin, ymax, xmax}` (a `groups` entry), `coupledForce` |
| receives | `WallDisplacement{D}` at the patch points (`PatchPoints`), into `pointDisplacement` | `WallTraction{traction}` at its P2 dofs |
| sends | `WallTraction{traction}` at the face centres, `rho (p n - nuEff devTwoSymm(grad U) n)` | `WallDisplacement{D}` at its P2 dofs, its patch points (`PointData`) |

- `system/coupling.yaml`:
  - serial, the fluid first;
  - nearest-neighbour mapping both ways;
  - IQN-ILS on `D` with preCICE's settings (initial relaxation 0.5, 100 iterations, 15
    windows reused, QR2 filter 1e-2);
  - relative convergence 5e-3 on `D`, at most 50 iterations.
- The loop wraps the fluid's `inner_loop` and the flap's `solve_solid`. The fluid's mesh
  update is the head of `inner_loop`, so every pass moves the mesh with the pass's
  displacement.
- Before every repeated pass, the fluid restores the state of the start of the time step:
  `U`, `p`, `phi`, `Uf`, the mesh points, `cellDisplacement` and `pointDisplacement`.

| | value |
|---|---|
| channel | x ∈ [-3, 3], y ∈ [0, 4], 2790 cells (preCICE's mesh); inlet 10 m/s, outlet p = 0 |
| fluid | ρ = 1 kg/m³ (`transportProperties: rho`), ν = 1 m²/s |
| flap | 0.1 × 1 m, 4 × 26 cells, triangles, P2, plane strain, clamped at y = 0; E = 4e6 Pa, ν = 0.3, ρ = 3000 kg/m³; generalized-alpha α_m = 0.2, α_f = 0.4 |
| time | Δt = 0.01 s, end 5 s, written every 0.1 s |

## Results (t = 5 s, 51 s wall, peak RSS 0.40 GB)

The flap tip's x displacement against preCICE's OpenFOAM + FEniCS watchpoint and against
`feat/fsi`. The reference values come from `feat/fsi`'s README and its
`test_perpendicular_flap.py`.

| t [s] | this case | preCICE | `feat/fsi` |
|---|---|---|---|
| 0.25 | 0.0715 | 0.0715 | |
| 0.50 | 0.1633 | 0.1654 | |
| 0.75 (first peak) | 0.1947 | 0.1986 | 0.195 |
| 1.00 | 0.1402 | 0.1452 | |

- All 500 time steps converge.
- Coupling iterations per step, the final pass included:

  | acceleration | relative 5e-3 | relative 1e-5 |
  |---|---|---|
  | IQN-ILS | 2.93 | 3.02 |
  | Aitken (0.5) | 3.86 | 4.84 |

- The fluid mesh's flap top follows the solid tip to 5e-6 m.

Figures (`plot.py`):

- `figures/tip_displacement.png`: the tip displacement over time, with the reference
  values;
- `figures/coupling_iterations.png`: the coupling iterations per time step;
- `figures/coupling_iterations_strong.png`: the same for the strongly coupled variant;
- `figures/flow_0p7s.png` and `figures/flow_1p5s.png`: |U| on the moving mesh around the
  deformed flap.

## Strong coupling: the flap as dense as the fluid

`compare_acceleration.py strong-iqn strong-aitken strong-constant` runs 1 s of the case with the
flap's density lowered from 3000 to 1 kg/m³, the fluid's. Nothing else changes: the
Reynolds number, the load and the flap's stiffness stay the same. Only the density ratio
ρ_s/ρ_f goes from 3000 to 1, as for a heart valve in blood (about 1.1).

- The fluid's added mass is then several times the flap's own mass (about π/4 ρ_f L² against
  ρ_s t L, so about 8 here). That is the regime in which serial Dirichlet-Neumann coupling
  needs strong under-relaxation.
- With the original initial relaxation of 0.5, IQN-ILS and Aitken diverge in the first time
  step, and the fluid's mesh tangles. The variants therefore use 0.1, and constant relaxation
  uses 0.2.
- After about 0.25 s, the flap, damped by the viscous fluid, rests at its static deflection
  (tip x 0.094 m).

| 1 s, relative 5e-3 | mean iterations | 0 to 0.1 s | 0 to 0.3 s | max | not converged |
|---|---|---|---|---|---|
| IQN-ILS (initial relaxation 0.1) | 2.40 | 4.1 | 3.17 | 6 | 0 |
| Aitken (0.1) | 3.51 | 6.7 | 4.70 | 10 | 0 |
| constant (0.2) | 2.83 | 8.0 | 4.77 | 13 | 0 |

The iterations include the final one. From 0 to 0.3 s, IQN-ILS needs about two thirds of the
iterations of Aitken and of constant relaxation. In the first 0.1 s, it needs half of
constant relaxation's.

## The fluid on several processes

With `fluid: {solver: incompressibleFluid, processes: n}` in `system/controlDict.yaml`,
`./Allrun` decomposes the fluid into n parts (`decomposePar` with a copy of
`fluid/system/decomposeParDict`, numberOfSubdomains n) and runs multiRun under `mpirun` on
n + 1 processes: the fluid on n, the flap on one. The coupling stays native: the fluid's root process gathers
the flap patch from its processes, a patch point that processes share once (by its
coordinates), and scatters the displacement it receives back to each. `run.py` merges the
processes' probes on rank 0; `reconstructPar` gives `plot.py` the fluid's times.

| 5 s | serial | fluid on 2 | fluid on 4 |
|---|---|---|---|
| tip x at 0.75 s [m] | 0.194697 | 0.194705 | 0.194697 |
| period (peaks and troughs) [s] | 1.6206 | 1.6206 | 1.6206 |
| coupling passes per step | 2.93 | 2.93 | 2.93 |
| fluid mesh's flap top vs solid tip [m] | 5.37e-6 | 5.37e-6 | 5.37e-6 |
| max \|tip x - serial\| over 5 s [m] | | 1.6e-4 (at 4.61 s) | 2.2e-4 (at 4.63 s) |
| wall [s] | 52.9 | 47.5 | 39.1 |

Every time step takes the same number of passes in all three runs. The flap patch spans two
of the fluid's processes in both decompositions (17 + 16 faces), so shared points are
merged in every pass. The differences stem from the decomposed pressure solve
(processor-local DIC, solved to the same tolerance): they grow over the 5 s and stay below
0.12 % of the tip's maximum, far below the coupling's convergence of 5e-3 on `D`.

## The flap on several processes too

`solid: {solver: fenicsxSolid, processes: m}` also puts the flap on m processes (mpirun on
n + m). dolfinx partitions the flap's mesh over the region's communicator (multiRun's
split of the world, not `MPI_COMM_WORLD`); each process sends the flap-patch dofs it owns, no
ghost, so no point reaches the fluid twice (NeoFOAM's coordinate dedup finds nothing to
merge). The fluid's root gets the solid root's gathered patch. Each process writes its own
part of `solid/results/solid.vtkhdf`; `run.py` takes the tip from the process that owns it.

| 5 s | serial | fluid on 2, flap on 2 |
|---|---|---|
| tip x at 0.75 s [m] | 0.194697 | 0.194705 |
| period (peaks and troughs) [s] | 1.6206 | 1.6206 |
| coupling passes per step | 2.93 | 2.93 |
| fluid mesh's flap top vs solid tip [m] | 5.37e-6 | 5.37e-6 |
| max \|tip x - serial\| over 5 s [m] | | 1.6e-4 (at 4.61 s) |
| wall [s] | 53.5 | 54.6 |

The results are those of the fluid on 2 (the solid's partition changes nothing visible; the
differences come from the fluid's decomposed pressure solve). The flap (4 x 26 P2 cells) is
too small to gain from two processes: the run takes as long as the serial one, longer than
the fluid on 2 alone (47.5 s).

## Deviations from preCICE's case

The same as `feat/fsi`'s:

- **Serial instead of parallel-implicit coupling.** Only the displacement is accelerated.
- **Traction with nearest-neighbour mapping instead of forces with conservative RBF.**
- **No SIMPLEC (`consistent`).**

## Files

- `run.py`: multiRun with an execution observer that writes `results/probes.csv` (tip,
  fluid tip, force, iterations per step).
- `plot.py`: the figures and the numbers above.
- `compare_acceleration.py`: the Aitken, tight-convergence and strongly coupled variants, in
  `results/variants/`.
