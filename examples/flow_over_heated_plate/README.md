# Flow over a heated plate: fenicsxSolid in NeoFOAM's multiRun (CHT)

NeoFOAM's `flowOverHeatedPlate` tutorial (`coupling/9-heated-plate`; after preCICE's
flow-over-heated-plate) with the plate as a **neofoam_mechanics `fenicsxSolid` region**
instead of NeoFOAM's `heatConductionNeoN`. Each region is a case of its own; only the
plate's files change:

| | NeoFOAM tutorial | here |
|---|---|---|
| `system/controlDict.yaml` | `solid: heatConductionNeoN` | `solid: fenicsxSolid` |
| solid case | `solid/` (blockMesh, `0.orig/T`, `constant/thermalProperties`, `system/*`) | `solid/constant/solid.yaml` (a `SolidCase`; times from `system/controlDict.yaml`) |
| coupled patch | `top { type calculated; coupled coupledHeatFlux; }` | `ymax: {type: coupledHeatFlux}` |
| `system/coupling.yaml` | `ports: {fluid: interface, solid: top}`, wraps `solid: [solve_T]` | `ports: {fluid: interface, solid: ymax}`, wraps `solid: [solve_solid]` |

The fluid (`fluid/`: NeoFOAM's `incompressibleFluid` on OpenFOAM, Boussinesq, the Dirichlet
side `coupledTemperature`) and the coupling loop (serial, Aitken 0.1, nearest-neighbour,
Dirichlet-Neumann, relative convergence of `T` and `q` to 1e-5) are the tutorial's,
unchanged.

```sh
./Allrun          # ~2 min; runs the unchanged tutorial once into reference/ for the comparison
./Allclean
```

Result (t = 1 s; `log.compare`):

| | fenicsxSolid | heatConductionNeoN | preCICE |
|---|---|---|---|
| mean fluid wall temperature | 303.729 K | 303.751 K | 303.77 K |
| mean plate top temperature | 303.857 K | 303.869 K | |
| plate top, fenicsxSolid − heatConductionNeoN | max 0.107 K, RMS 0.026 K | | |

Every time step converges within 30 iterations in both runs (no
`CouplingNotConvergedWarning`); the coupled run takes 115 s. The plates are different
discretizations (P2 triangles, 100 x 25 x 2, against 100 x 25 finite-volume cells, whose
wall temperature is extrapolated from the cell next to the wall), so they agree to a tenth
of a kelvin, not to round-off.
