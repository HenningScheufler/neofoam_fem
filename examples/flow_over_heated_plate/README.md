# Flow over a heated plate: fenicsxSolid in NeoFOAM's multiRun (CHT)

NeoFOAM's `flowOverHeatedPlate` tutorial (NeoFOAM 0.4, `pr04/9-precice-fsi`; after preCICE's
flow-over-heated-plate) with the plate as a **neofoam_mechanics `fenicsxSolid` region**
instead of NeoFOAM's `heatConductionNeoN`:

| | NeoFOAM tutorial | here |
|---|---|---|
| `system/controlDict.yaml` | `solid: heatConductionNeoN` | `solid: fenicsxSolid` |
| solid case | `constant/solid/thermalProperties`, `0/solid/T`, blockMesh | `constant/solid/solid.yaml` (a `SolidCase`) |
| fluid | `incompressibleFluid` (OpenFOAM), Boussinesq with gravity | `incompressibleFluidNeoN` (NeoN), Boussinesq without gravity (`g = 0`) |
| coupled patches | `interface`: `coupledTemperature`, `top`: `coupledHeatFlux` (Dirichlet-Neumann) | `interface`: `coupledMixed`, `ymax`: `coupledConduction` (Robin-Robin) |
| `system/coupling.yaml` | Aitken, `ports: {fluid: interface, solid: top}` | IQN-ILS, `ports: {fluid: interface, solid: ymax}` |

The coupling loop (serial, nearest-neighbour) and everything else are NeoFOAM's. The case has
OpenFOAM's multi-region layout (`0/fluid`, `constant/<region>`, `system/<region>`, one
`system/controlDict`). `./Allrun incompressibleFluid` selects the OpenFOAM fluid, which on
`pr04/9` has no Robin (`coupledMixed`) side.

```sh
./Allrun          # ~3 min; runs the unchanged tutorial once into reference/ for the comparison
```

Result (t = 1 s, plate top, 101 points; `log.compare`):

| | value |
|---|---|
| fenicsxSolid vs NeoFOAM's tutorial | max abs dT = 0.16 K, RMS 0.04 K |
| mean wall temperature | fenicsxSolid 303.880 K, tutorial (`heatConductionNeoN`) 303.869 K; preCICE reference 303.77 K |

The mean wall temperature is the one fenicsxSolid gave against NeoFOAM's FEniCSx plate on
the multiphysics branch (`feat/fsi`). The tutorial's plate differs in its fluid solver,
coupling (Dirichlet-Neumann) and discretization (finite volumes, 100 faces on the top), hence
the local differences.
