# Flow over a heated plate: fenicsxSolid in NeoFOAM's multiRun (CHT)

NeoFOAM's `flowOverHeatedPlate` tutorial (multiphysics stack, `feat/fsi`; after preCICE's
flow-over-heated-plate) with the plate as a **neofoam_mechanics `fenicsxSolid` region**
instead of NeoFOAM's built-in `heatConduction`. Only the solid's files change:

| | NeoFOAM tutorial | here |
|---|---|---|
| `system/controlDict.yaml` | `solid: heatConduction` | `solid: fenicsxSolid` |
| solid case | `constant/solid/{mesh,thermalProperties}.yaml`, `0/solid/T.yaml` | `constant/solid/solid.yaml` (a `SolidCase`) |
| coupled patch | `top: {type: coupledConduction}` | `ymax: {type: coupledConduction}` |
| `system/regionCoupling.yaml` | `solid: {patch: top}` | `solid: {patch: ymax}` |

The fluid (NeoN `incompressibleFluidNeoN`, or OpenFOAM through pybFoam with
`./Allrun incompressibleFluid`), the coupling loop (serial, IQN-ILS, nearest-neighbour,
Robin-Robin `coupledConduction`) and everything else are NeoFOAM's.

```sh
./Allrun          # ~45 s; runs the unchanged tutorial once into reference/ for the comparison
```

Result (t = 1 s, plate top, 101 points; `log.compare`):

| | value |
|---|---|
| fenicsxSolid vs NeoFOAM heatConduction | max abs dT = 7.0e-11 K, RMS 5.9e-11 K |
| mean wall temperature | 303.880 K (both); preCICE reference 303.77 K |

Same mesh (100 x 25 triangles, P2), same Robin data (`h = k / cell height`), so the two solid
solvers agree to round-off: the external region plugs into the coupling loop exactly like the
built-in one.
