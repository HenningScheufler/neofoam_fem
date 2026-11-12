# Battery cold plate: max temperature and von Mises stress (FEniCSx + NeoFOAM)

An aluminium (6061-T6) plate, 120 × 80 × 10 mm, with two straight cooling channels
(8 × 4 mm, water, 0.2 m/s, 25 °C in) carries two battery cells (60 W each on 45 × 60 mm
footprints, 22.2 kW/m²). It sits on four bolt pads (held down, sliding in-plane) and is located
by two 2 mm pins (one fixed, one sliding along x), so it expands freely. Coolant pressure
1.5 bar on the channel walls; stress-free at 20 °C.

```bash
pixi run cold-plate     # all steps, each under a 6 GB memory cap (peak RSS printed)
```

| Step | What | Peak RSS |
|---|---|---|
| `geometry.py` | gmsh/OCC: 3D plate (59 k tets; patches cell1, cell2, top, bolts, pin_fixed, pin_slide, bottom, channel, ends, sides), 2D section | – |
| `run_standalone.py` | 3D FEM, channel `h` from a laminar correlation (Nu = 4.12, h = 464 W/m²K) | 0.76 GB |
| `run_coupled.py` | **coupled 2D CHT in NeoFOAM's multiRun** (`coupling/9-heated-plate`): channel (`incompressibleFluid` on OpenFOAM, energy equation through Boussinesq with `beta 0`, 120 × 20 cells) under the plate section (`fenicsxSolid`, pseudo-transient), Dirichlet-Neumann (`coupledTemperature` / `coupledHeatFlux`), Aitken; 500 steps, 1 s | 0.46 GB |
| `run_one_way.py` | CFD → 3D FEM: `h(x)` from the coupled run on the channel walls of the 3D plate | 0.77 GB |
| `study.py` | GEMSEO DOE (9 samples, each in a fresh process) over cell power and `h` | 0.75 GB per sample |

Thermal model: heat flux on the footprints, Robin `q = h(x) (T_b(x) - T)` on the channel walls
(per vertex, through the `coupledConduction` interface of the solid), coolant bulk
temperature `T_b(x)` from the energy balance along the channels, everything else adiabatic.
Mechanical: P2 tets, CG + GAMG.

## Results

| | correlation h | CFD h (one-way) |
|---|---|---|
| channel h | 464 W/m²K (developed) | 1109–5803, mean 1918 W/m²K (developing flow) |
| **max temperature** | **346.1 K** (73.0 °C) | **314.8 K** (41.7 °C) |
| **max von Mises** (at the fixed pin: singular) | 132.5 MPa | 39.4 MPa |
| max von Mises away from the supports | 2.8 MPa | 4.3 MPa |
| coolant outlet / heat to coolant | 300.40 K / 120.0 W | 300.40 K / 120.0 W |

The coupled run (82 s, 7.6 coupling iterations per step on average, max 11) takes 1997.3 W per
m depth out through the interface for the 2000.0 W in: nearest-neighbour mapping between the
fluid's faces and the plate's dofs does not conserve heat (0.13 %; NeoFOAM's own tutorial
reports 0.21 %). The plate's heat capacity is scaled down (`CP_PLATE`) so that it reaches its
steady state within the 1 s of flow: as the Neumann side, with no other temperature
condition, a steady plate would be singular. It gives
`h(x) = q(x) / (T_wall - T_b)` falling from 5.8 kW/m²K at the inlet to ~1.2 kW/m²K: the
thermal entrance length (0.05 Re Pr D_h ≈ 2 m) is far longer than the plate, so the developed
correlation underestimates `h` four-fold and overestimates the plate temperature by 31 K.

The stress is low because the plate can expand freely: the 3.6 K temperature spread drives
only a few MPa; the largest values are local to the rigid 2 mm pin (it restrains the
expansion of its footprint, ≈ E α ΔT / (1 − ν)) and grow with mesh refinement. With the pads
clamped instead (one fully, one in y and z, two in z), the restrained expansion gave 265 MPa
at the pad edges (correlation h).

DOE (`results/doe.json`): T_max from 307 K (30 W, 3 × h) to 484 K (120 W, 0.5 × h);
von Mises away from the supports 1.9–10.3 MPa.

## Limitations

* The 2D CFD section (channel ceiling only, insulated floor, upwind convection of T) gives
  `h(x)` for the ceiling; it is applied to all channel walls of the 3D plate.
* `T_b(x)` assumes the cells' heat reaches the coolant below the footprint (exact at the
  outlet; the energy balance closes to 1e-12).
* A fully coupled 3D CHT run needs a 3D fluid region and the solid's 3D channel patch in one
  exchange; the coupling itself is dimension-agnostic (points are padded to 3D), it was not
  run here.
