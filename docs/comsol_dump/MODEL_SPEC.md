# COMSOL thrombosis models: complete specification for an open-source rebuild

Extracted 2026-12-06 from the `.mph` files themselves, read-only. No COMSOL licence was available, so
there is **no `.java` dump**: every fact below comes from the files COMSOL stores inside the `.mph`
zip (`dmodel.xml` is the full model tree with every expression; `smodel.json` is the GUI's view of
the same tree). The `.mph` files were never opened in COMSOL, saved or modified (size and mtime
checked before and after).

## 0. Sources and how to cite them

| Model | Role here | Dump folder |
|---|---|---|
| `phase2_nowound_011.mph` | Primary reference (stands in for `phase2_nowound_007.mph`, which is not in `comsol_models/`) | `phase2_nowound_011/` |
| `phase2_wound_001.mph` | Wound model | `phase2_wound_001/` |
| `phase1_template.mph` | Flow-only (kinematics) template | `phase1_template/` |

**The dump folders are not in the repository.** They contain the full model content and local file
paths, and `docs/PUBLISHING.md` keeps COMSOL models off the public repo. They live only on the
training machine, untracked, under `docs/comsol_dump/<stem>/`, and can be regenerated from the
`.mph` files with the read-only recipe in §14. Every line citation below refers to those local files.

Each folder holds:

- `dmodel.xml`: COMSOL's model tree, re-indented one element per line (content unchanged). **This is
  the citeable source.**
- `model_listing.txt`: a readable digest of `dmodel.xml`, one line per node or setting. Each line
  starts with the `dmodel.xml` line it came from. Result, plot, report and view nodes are omitted.
- `smodel.json` and `model_tree.txt`: the GUI tree with each setting's description and, for settings
  left at their defaults, the default value. Cite these for defaults that `dmodel.xml` does not store.
- `model.xml`, `modelinfo.xml`, `fileids.xml`, `auxiliarydatainfo.json`, `fileversion`,
  `usedlicenses.txt`, `zip_listing.txt`: archive metadata. Mesh and solution binaries
  (`*.mphbin`) are not copied.

**Citation format.** `N:1746` means `phase2_nowound_011/dmodel.xml` line 1746. `W:` is the wound
model, `P1:` is phase1_template, and `NT:` is `phase2_nowound_011/model_tree.txt`. The same number is
the first column of each `model_listing.txt`, so you can search either file for it.

**Is nowound_011 representative?** Yes for the physics. Comparing the parameters, physics, functions
and materials of `phase2_nowound_011` with `phase2_nowound_012` gives **no difference**. The only
differences are the mesh (vessel-specific) and the boundary mesh-size feature `size1`, whose values
are generated per vessel. The physics should be identical across every `phase2_nowound_*` (8 checked
for solve range, 2 diffed in full).

**Warning about nowound_011's stored solution.** Its Study 1 solution is a **failed run**: it stops
at t = 6486 s with "Nonlinear solver did not converge ... Last time step is not converged"
(`N:6654`). The other seven no-wound models all store 0–30000 s (201 outputs). The definitions below
are unaffected, but do not use 011's fields as a reference beyond 6450 s. The wound models stop
early by design: `phase2_wound_001` was **stopped by hand** at 10428.9 s, after 3 days 15 h of
compute (log at `W:6876`ff.).

---

## 1. Global settings that change how every number reads

**The unit system is `None`.** `<baseSystem> none` (`N:12`), and the solver log reports
`baseSystemCompute none`. COMSOL therefore **does not convert units**: every `[unit]` bracket is
ignored and each expression is evaluated as the raw number written. The GUI confirms this: `rho_b =
1.106[g/cm^3]` stores `scalarReal = 1.106`, not 1106 (`NT:19`).

The working system is therefore raw **CGS + µM + nmol + platelets**: lengths in cm (mesh coordinates
in the same raw units), time in s, viscosity in Poise, concentrations in µM (= nmol/ml), and
platelets per ml or per cm². **A FEniCSx rebuild should use these raw numbers verbatim.** Converting
to SI is safe for the bulk kinetics, but not for `Da` and the surface terms, whose stated units are
not dimensionally consistent (see Q1).

`phase1_template` is different: `<baseSystem> SI` (`P1:13`), with its parameters in SI.

---

## 2. Global parameters (`phase2_nowound_011`, `N:71`–`N:127`)

Verbatim COMSOL text. "Raw value" is what COMSOL uses (unit system None). "Used?" is checked against
every active feature.

| Name | COMSOL expression | Raw value | Description (verbatim) | Used? |
|---|---|---|---|---|
| rho_b | `1.106[g/cm^3]` | 1.106 | blood density | spf density |
| mu_b | `3.5e-2[g/(cm*s)]` | 0.035 | blood viscosity | Carreau mu_inf, U_inlet |
| D_RP | `1.58e-9[cm^2/s]` | 1.58e-9 | Diffusion coef activated platelets | rp |
| D_AP | `1.58e-9[cm^2/s]` | 1.58e-9 | Diffusion coef activated platelets | ap |
| D_APR | `2.57e-6[cm^2/s]` | 2.57e-6 | Diffusion coef adp agonist | apr |
| D_APS | `2.14e-6[cm^2/s]` | 2.14e-6 | Diffusion coef TxA2 agonist | aps |
| D_PT | `3.32e-7[cm^2/s]` | 3.32e-7 | Diffusion coef prothrombin agonist | PT |
| D_T | `4.16e-7[cm^2/s]` | 4.16e-7 | Diffusion coef thrombin agonist | th |
| D_AT | `3.49e-7[cm^2/s]` | 3.49e-7 | Diffusion coef antithrombin | at |
| c_RP0 | `2.5e8[plt/ml]` | 2.5e8 | Initial RP concentration | IC, inlet |
| c_AP0 | `0.05*c_RP0 [plt/ml]` | 1.25e7 | Initial AP concentration | IC, inlet |
| c_adp0 | `0[uM]` | 0 | Initial adp concentration | IC |
| c_txa20 | `0[uM]` | 0 | Initial TxA2 concentration | IC |
| c_pT0 | `1.2[uM]` | 1.2 | Initial prothrombin concentration | IC, inlet |
| c_T0 | `0[U/ml]` | 0 | Initial thrombin concentration | IC |
| c_aT0 | `2.84 [uM]` | 2.84 | Initial antithrombin concentration | IC, inlet |
| w_adp, w_txa2, w_t | `1` | 1 | act weight ... | **unused** |
| APRcrit | `2[uM]` | 2 | adp concentration for activation | Omega |
| APScrit | `0.6[uM]` | 0.6 | thromboxane concentration for activation | Omega |
| Tcrit | `0.0005[uM]` | 5e-4 | thrombin concentration for activation | Omega |
| t_act | `1[s]` | 1 | activation time | kpa_chem |
| lambda | `2.4e-8[nmol/plt]` | 2.4e-8 | released adp/plt AP | R_apr, wall apr flux |
| s_t | `9.5e-12[nmol/(s*plt)]` | 9.5e-12 | rate of synthesis of txa2 | R_aps, wall aps flux |
| k_i | `0.0161[1/s]` | 0.0161 | rate of txa2 inactivation | R_aps |
| phi_at | `3.69e-9[U/(plt*s*uM)]` | 3.69e-9 | thrombin generation rate at the surface of AP | R_PT, R_th, wall |
| phi_rt | `6.5e-10[U/(plt*s*uM)]` | 6.5e-10 | thrombin generation rate at the surface of RP | R_PT, R_th |
| c_H | `0.25[uM]` | 0.25 | heparin concentration [U/ml] | Gamma |
| k_1t | `13.33[1/s]` | 13.33 | rate constant for aT | Gamma |
| K_at | `.1[uM]` | 0.1 | dissociation constant heparin-T | Gamma |
| K_T | `3.5e-2[uM]` | 0.035 | dissociation constant heparin-aT | Gamma |
| M_inf | `7e6[plt/cm^2]` | 7e6 | Total deposition capacity | Sat, Mas/M_inf |
| k_rs | `0.0037[cm/s]` | 0.0037 | adhesion rate | wall |
| k_as | `0.045 [cm/s]` | 0.045 | adhesion rate | wall |
| k_aa | `0.045[cm/s]` | 0.045 | adhesion rate | wall (J0_Mat only) |
| beta | `9.11e-3[nmol/U]` | 9.11e-3 | Conversion factor for thrombin concentration | R_PT, R_th, wall |
| beta2 | `9.11e-3` | 9.11e-3 | (none) | **unused** |
| tau_max | `2000[1/s]` | 2000 | Max shear rate | Ds (Keller) |
| dRBC | `5.5e-4[cm]` | 5.5e-4 | Keller diff coef | Ds |
| tacc, theta, Lb, Vplt, omega | `1e-3`, `1`, `0.0035`, `4.18*10^-12[cm^3]`, `2*pi[1/s]` | | | **unused** |
| shear_crit | `10000[1/s]` | 1e4 | (none) | kpa_mech |
| gamma_m | `150 [1/s]` | 150 | (none) | wall shear-gradient gate |
| lss | `25 [1/s]` | 25 | low shear rate treshold | wall low-shear gate |
| sgt | `-750 [1/(cm*s)]` | -750 | (none) | wall shear-gradient gate |
| L | `0.075[cm]` | 0.075 | (none) | wall shear-gradient gate |
| Da | `0.0001 [s/cm^2]` | 1e-4 | (none) | J0 of M, Mas, Mat |
| kmfi | `3.16 [uM]` | 3.16 | Rate constant fibrin reaction | R_fg, R_fi |
| kfi | `59 [1/s]` | 59 | Reaction rate fibrinogen | R_fg, R_fi |
| D_FI | `2.47*10^(-7) [cm^2/s]` | 2.47e-7 | Fibrin diffusion coefficient | fi |
| D_FG | `3.10*10^(-7) [cm^2/s]` | 3.1e-7 | Fibrinogen diffusion coefficient | fg |
| c_Fg0 | `7[uM]` | 7 | Initial fibrinogen concentration | IC, inlet |
| Re_target | `450` | 450 | (none) | U_inlet |

`phase2_wound_001` has the same parameter list (the parameter diff against nowound_011 is empty).

---

## 3. Definitions

### 3.1 Variables

| Node | Scope | Expression (verbatim) | Cite |
|---|---|---|---|
| var1 `Ds` | global | `0.18*dRBC^2*(tau_max)/4`, a **constant** of 2.7225e-5 | `N:3754` |
| var2 `biochem` | comp1 | `T = if(th<0,eps,th)`, `FI = if(fi<0,eps,fi)`, `RP = if(rp<0,eps,rp)`, `AP = if(ap<0,eps,ap)`, `APR = if(apr<0,eps,apr)`, `APS = if(aps<0,eps,aps)`, `FG = if(fg<0,eps,fg)`, `AT = if(at<0,eps,at)` | `N:3768`–`3775` |
| var6 `domain` | comp1 domain | `is_inlet = sel1(x,y)`, `is_outlet = sel2(x,y)`, `is_wall = sel3(x,y)`. Referenced nowhere; `sel1..3` are not defined functions in nowound_011 | `N:3790`–`3792` |
| var7 `inlet` | comp1 | `L_inlet = intop1(1)`, `U_inlet = (Re_target * mu_b) / (rho_b * L_inlet)` | `N:3806`–`3807` |
| (wound only) var1 `U` | global | `(tau_max*H/2)*(1-((H-y)^2/H^2))`. `H` is not defined anywhere and `U` is referenced nowhere, so it is dead | `W:3987` |

`eps` is COMSOL's machine epsilon (2.22e-16). **Only the bulk species are clipped; `PT`, `M`, `Mas`
and `Mat` are not.** Lower-case names (`rp`, `th`, ...) are the dependent variables. The rate
expressions use the upper-case clipped versions, except `PT`, which is the raw dependent variable
itself.

### 3.2 Coupling operator

`intop1` (label `int_inlet`): integration over named selection `box1` (inlet), integration order 4,
spatial frame (`N:3384`–`3399`). `intop1(1)` is the **length of the inlet segment**.

### 3.3 Functions

COMSOL functions are called positionally. The argument names are the *formal* parameter names,
which matters for `Gamma` (see Q7).

| Tag / name | Type | Arguments | Definition (verbatim) | Cite |
|---|---|---|---|---|
| an1 `Omega` | Analytic | `T, APR, APS` | `(APS/APScrit)+(APR/APRcrit)+(T/Tcrit)` | `N:3426`–`3430` |
| an2 `kpa_chem` | Analytic | `Omega` | `if(Omega<500,(Omega/t_act)*Act_step(Omega),500)` | `N:3455`–`3459` |
| an3 `Gamma` | Analytic | `T, AT` | `(k_1t*c_H*AT)/(K_at*K_T+T*K_at+AT*T)` | `N:3480`–`3484` |
| an4 `Sat` | Analytic | `M` | `1-M/M_inf` | `N:3507`–`3511` |
| an6 `kpa_mech` | Analytic | `spf.sr` | `if(spf.sr>shear_crit, spf.sr/shear_crit, 0)` | `N:3582`–`3586` |
| an7 `k_pa` | Analytic | `kpa_chem, kpa_mech` | `kpa_chem+kpa_mech` | `N:3607`–`3611` |
| step1 `Act_step` | Step | x | location 1, from 0, to 1, transition width 0.1, centred, 2 continuous derivatives | `N:3530`–`3532`, `NT:114`–`120` |
| step2 `stept` | Step | t | location 5.5, 0 to 1, width 10, centred, C2 | `N:3555`–`3559`, `NT:125`–`131` |
| step3 `mu1` | Step | Mat | location 2e7, from 1, to 80, width 7e6, centred, C2 | `N:3663`–`3671`, `NT:163`–`169` |
| step4 `step2t` | Step | t | location 12, 0 to 1, width 2.5, centred, C2 | `N:3692`–`3696`, `NT:174`–`180` |
| step5 `mu2` | Step | FI | location 0.6, from 0, to 80, width 0.1, centred, C2 | `N:3719`–`3723`, `NT:185`–`191` |
| pw1 `pw` | Piecewise in `y` | y | pieces `[0,2.2)→0`, `[2.2,2.8)→1`, `[2.8,5]→0`, C2 smoothing, relative zone 0.45, constant extrapolation | `N:3636`–`3646`, `NT:152`–`159` |

**Unused functions:** `stept` appears only in the inactive inlet field `p0 = 800*stept(t)` (see §5.1),
and `pw` is referenced nowhere.

**Step function maths.** A COMSOL Step with "location definition = middle", location `a`, transition
width `w`, values `from → to` and 2 continuous derivatives is
`from + (to−from)·H2((x−a)/(w/2))`. The smoothed Heaviside `H2(ξ)` is 0 for ξ ≤ −1 and 1 for ξ ≥ 1.
Its transition polynomial is **not stored in the file**. It is believed to be COMSOL's `flc2hs`
quintic, `H2(ξ) = 1/2 + (15/16)ξ − (5/8)ξ³ + (3/16)ξ⁵`. Verify it against an exported curve before
relying on it. Concretely:

- `step2t(t)`: 0 for t ≤ 10.75 s, 1 for t ≥ 13.25 s.
- `mu1(Mat)`: 1 for Mat ≤ 1.65e7, 80 for Mat ≥ 2.35e7.
- `mu2(FI)`: 0 for FI ≤ 0.55, 80 for FI ≥ 0.65.
- `Act_step(Ω)`: 0 for Ω ≤ 0.95, 1 for Ω ≥ 1.05.

### 3.4 Selections (nowound_011)

The geometry has 4 boundaries and 1 domain (`numEntities 4,4,1`, `N:5099`).

| Tag | Label | Rule | Resolved boundaries | Cite |
|---|---|---|---|---|
| box1 | inlet | boundaries entirely inside x ∈ [−10, 2], y unbounded | {1} | `N:3983`–`4006` |
| box2 | outlet | boundaries entirely inside x ≥ 3 | {4} | `N:4009`–`4030` |
| dif1 | wall | Difference, boundary level (the add/subtract lists are empty in the file) | {2, 3} | `N:4033`–`4050` |

`dif1`'s stored input lists are empty, but its resolved entity list is `-4,-1,2,3`, meaning
boundaries 2 and 3. That is consistent with "all boundaries minus inlet minus outlet". In
COMSOL's encoding, the leading `-N,-1` gives the total entity count, and the indices follow.

Wound model (8 boundaries): box1 = {1}, box2 = {8}, `sel1` "wound" (Explicit) = {4, 5}
(`W:4272`–`4280`), dif1 "wall" = {2, 3, 6, 7} (`W:4284`–`4294`), and `uni1` "wallandwound" (Union) =
{2, 3, 4, 5, 6, 7} (`W:4528`–`4536`).

---

## 4. Physics interfaces

The file has **no Boundary ODE/DAE, Domain ODE/DAE or General Form PDE interface**
(`[OdeList]` is empty, `N:3206`). The only physics are:

| Interface | Tag | Dependent variables | Selection | Discretization | Cite |
|---|---|---|---|---|---|
| Laminar Flow | spf | u, v (velocity), p | all domains | **P2+P1** (`order_fluid = 2`) | `N:148`, `N:1091` |
| Transport of Diluted Species | tds ("...Species 9") | `rp, ap, apr, aps, PT, th, at, fg, fi` | all domains | **Linear (P1)** (`order_concentration = 1`) | `N:1371`, `N:1396`, `N:1960` |
| Transport of Diluted Species | tds2 ("...Species 2") | `M, Mas, Mat` | all domains | **Quadratic (P2)** (`order_concentration = 2`) | `N:2065`, `N:2088`, `N:2466` |
| Multiphysics: Reacting Flow, Diluted Species | rfd1 | couples spf ↔ tds2 | all domains | | `N:43719`–`43753` |

The geometry shape order is "Automatic" (`NT:244`), which is quadratic for a P2 component.

### 4.1 Stabilization, per interface

| Interface | Streamline diffusion | Crosswind diffusion | Isotropic diffusion (inconsistent) | Residual | Cite |
|---|---|---|---|---|---|
| spf | **on** | **on** (`ck = 1`, new form) | **on**, `delid = 0.25` | (n/a) | `N:1298`–`1299`, `N:1303`, `N:1317`–`1318` |
| tds | **on** | **on**, type **Codina** | **on**, `delid_mass = 0.25` | Full residual | `N:2009`–`2013`, `N:2023`–`2024` |
| tds2 | on | on, type **Do Carmo and Galeão** | **off** | Approximate residual | `N:2515`–`2519`, `N:2527` |

spf also has `useDynamicSubgridTimescale = 1` and `limitTimeStepInStabilization = 0` (`N:1306`–`1307`).
The `glim_mass` crosswind limits are `0.1[mol/m^3]/tds.helem` and `0.1[mol/m^3]/tds2.helem`.

**Isotropic diffusion is inconsistent: it adds artificial diffusion and changes the equations being
solved, for both the flow and the 9 bulk species.** A faithful rebuild has to reproduce it, or else
accept a known difference. The COMSOL form is roughly an added diffusivity of `delid·h·|u|/2`. The
exact expression is not stored in the `.mph` and is not determined here.

---

## 5. Laminar Flow (spf)

Physical model: incompressible, no gravity, no turbulence, Stokes flow off (Navier–Stokes kept),
`Tref = 293.15 K`, `pref = 1 atm` (`N:1116`–`1127`).

### 5.1 Features

| Feature | Selection | Settings (verbatim) | Cite |
|---|---|---|---|
| fp1 Fluid Properties | all domains | `rho = rho_b`, `Constitutiverelation = InelasticNonNewtonian`, `nonNewtonianModels = Carreau`, `mu0 = 0.56*(mu2(FI)+mu1(Mat))`, `mu_inf = mu_b*(mu2(FI)+mu1(Mat))`, `lam_car = 3.313`, `n_car = 0.3568`, `sr_lowlimit = 0.01[1/s]` | `N:407`, `N:413`–`418`, `N:456` |
| init1 Initial Values | all domains | `u_init = (0,0)`, `p_init = 0` | `N:587`–`588` |
| wallbc1 Wall | all boundaries not claimed by inlet/outlet, so {2, 3} | `BoundaryCondition = NoSlip` | `N:649` |
| inl1 Inlet | box1 | `BoundaryCondition = FullyDevelopedFlow`, `FullyDevelopedFlowOption = Uav`, `Uavfdf = U_inlet`, constraint symmetric / elemental / pointwise | `N:834`, `N:853`–`854`, `N:885`–`897` |
| out1 Outlet | box2 | `BoundaryCondition = Pressure`, `p0 = 0`, `PressureType = StaticPressure`, `NormalFlow = 0`, `SuppressBackflow = 1` | `N:945`–`948`, `N:976` |

**Inactive leftovers you must not implement:**

- `fp1: mu = mu_b*mu(Mat)` (`N:423`) is the Newtonian field. It is unused because the constitutive
  relation is Carreau, and `mu()` is not defined anyway.
- `inl1: U0in = inlet(x)`, `p0 = 800*stept(t)` (`N:836`, `N:838`) are inactive because the boundary
  condition is `FullyDevelopedFlow`.
- The Material node `mat1` also carries `dynamicviscosity = mu_b*(mu1(Mat)+mu2(FI))` and a Carreau
  sub-node with the same `mu0`, `mu_inf`, `lam_car` and `n_car` (`N:4441`–`4486`). fp1 overrides it
  with `userdef` values (`mu0_mat = userdef`, ...), so the fp1 values are the ones used.

### 5.2 Viscosity (exact)

The COMSOL Carreau model, in the raw unit system (Poise):

```
mu_app = mu_inf + (mu0 - mu_inf) * (1 + (lam_car*spf.sr)^2)^((n_car-1)/2)
mu0    = 0.56   * (mu2(FI) + mu1(Mat))        <- NOT multiplied by mu_b
mu_inf = 0.035  * (mu2(FI) + mu1(Mat))        (mu_b = 0.035)
lam_car = 3.313 s, n_car = 0.3568, spf.sr = sqrt(2 S:S), S = (grad u + grad u^T)/2
```

The gelation coupling is the factor `G = mu1(Mat) + mu2(FI)`, which multiplies both plateaus.

- Clean blood: Mat = 0 and FI = 0, so G = 1, giving mu0 = 0.56 P and mu_inf = 0.035 P.
- Platelet clot: Mat ≥ 2.35e7, so G ≥ 80.
- Fibrin: FI ≥ 0.65 adds another 80 on top.
- Maximum: G = 160.

The clot is therefore a 80–160× viscosity scaling, not a porous (Brinkman) term:
`EnablePorousMediaDomains = 0` (`N:1120`).

**Not determinable from the file:** whether `sr_lowlimit = 0.01` clamps `spf.sr` inside the Carreau
law. It is a property of the fp1 node; COMSOL documents it for the power law.

### 5.3 Inlet and Re = 450 (Q6)

- `L_inlet = intop1(1)` is the length of boundary 1 (the inlet width W).
- `U_inlet = Re_target·mu_b/(rho_b·L_inlet) = 450·0.035/(1.106·W)`. That is a **mean** velocity,
  which defines Re = ρ·U_mean·W/μ_b with the high-shear viscosity `mu_b` = 0.035 P, not the Carreau
  apparent viscosity.
- The profile is COMSOL's **"Fully developed flow, average velocity"**, not a prescribed parabola.
  COMSOL solves an auxiliary fully-developed-flow problem on the inlet boundary with the same
  (Carreau, gelation-dependent) viscosity. The solver lists an extra state variable, "Help Ode
  Variable for Fully Developed Flow (comp1.spf.inl1.Pinlfdf)" (`N:6356`), which is the inlet
  pressure-level Lagrange variable enforcing the mean velocity. **For a Carreau fluid the inlet
  profile is blunter than a parabola.** A FEniCSx rebuild needs the 1-D fully developed Carreau
  profile with mean U_inlet; a Poiseuille parabola is an approximation.
- Outlet: static pressure p = 0 with backflow suppression (`SuppressBackflow = 1`), normal flow not
  imposed.

---

## 6. Bulk species (tds): 9 species

Equation form: nonconservative convection (`ConvectiveTerm = noncons`, `N:2033`). Convection on, with
velocity from spf (`u_src = root.comp1.u`, `N:1483`). Migration off.

```
∂c_i/∂t + u·∇c_i = ∇·(D_i ∇c_i) + R_i        (in Ω, plus the stabilization of §4.1)
```

### 6.1 Diffusivities (`N:1512`–`1544`)

All isotropic.

| Species | D (verbatim) | Raw value |
|---|---|---|
| rp | `D_RP+Ds` | 1.58e-9 + 2.7225e-5 |
| ap | `D_AP+Ds` | 1.58e-9 + 2.7225e-5 |
| apr | `D_APR` | 2.57e-6 |
| aps | `D_APS` | 2.14e-6 |
| PT | `D_PT+Ds` | 3.32e-7 + 2.7225e-5 |
| th | `D_T+Ds` | 4.16e-7 + 2.7225e-5 |
| at | `D_AT+Ds` | 3.49e-7 + 2.7225e-5 |
| fg | `D_FG` | 3.1e-7 |
| fi | `D_FI` | 2.47e-7 |

### 6.2 Reactions (`reac1`, all domains, `N:1788`–`1812`)

Verbatim:

```
R_rp  = -k_pa(kpa_chem(Omega(T,APR,APS)),kpa_mech(spf.sr))*RP
R_ap  =  k_pa(kpa_chem(Omega(T,APR,APS)),kpa_mech(spf.sr))*RP
R_apr =  lambda*k_pa(kpa_chem(Omega(T,APR,APS)),kpa_mech(spf.sr))*RP
R_aps =  s_t*AP-k_i*APS
R_PT  = -beta*PT*(phi_rt*RP+phi_at*AP)
R_th  =  PT*(phi_at*AP+phi_rt*RP)*beta-Gamma(T,AT)*T
R_at  = -Gamma(AT,T)*T
R_fg  = -(kfi*FG*T)/(kmfi+FG)
R_fi  =  (kfi*FG*T)/(kmfi+FG)
```

Maths, with Ω = APS/0.6 + APR/2 + T/5e-4:

- k_pa = kpa_chem(Ω) + kpa_mech(γ̇), where
  - kpa_chem = (Ω/t_act)·Act_step(Ω) if Ω < 500, else 500;
  - kpa_mech = γ̇/1e4 if γ̇ > 1e4, else 0, with γ̇ = `spf.sr`.
- Γ(a, b) = k_1t·c_H·b / (K_at·K_T + a·K_at + b·a), the formal function with arguments `(T, AT)`.
- **R_th uses Γ(T, AT)** = 13.33·0.25·AT/(0.0035 + 0.1·T + AT·T).
- **R_at uses Γ(AT, T)** = 13.33·0.25·**T**/(0.0035 + 0.1·**AT** + T·AT), because the arguments are
  swapped. This is what COMSOL computes. It is almost certainly a typo in the model, but it is the
  ground truth the exports were generated with. Reproduce it exactly.

### 6.3 Boundary conditions

| Feature | Selection | What it imposes | Cite |
|---|---|---|---|
| nflx1 No Flux (default) | all boundaries (overridden below) | zero total flux | `N:1597`–`1608` |
| init1 Initial values | all domains | `rp=c_RP0, ap=c_AP0, apr=c_adp0, aps=c_txa20, PT=c_pT0, th=c_T0, at=c_aT0, fg=c_Fg0, fi=0` | `N:1656` |
| in1 Inflow | box1 | **Flux (Danckwerts)**, `c0 = [c_RP0, c_AP0, 0, 0, c_pT0, 0, c_aT0, c_Fg0, 0]` | `N:1853`–`1858` |
| out1 Outflow | box2 | Outflow: zero diffusive flux, `−n·D∇c = 0` | `N:1894`–`1902` |
| fl1 Flux, "WallFlux_9spec" | **dif1 (wall)** | General inward flux `−n·(−D∇c) = J0`, active for **rp, ap, apr, aps, PT, th** (`species = 1,1,1,1,1,1,0,0,0`). `at`, `fg` and `fi` get zero flux. | `N:1739`–`1748` |

Danckwerts at the inlet means `n·(−D∇c + u c) = n·u c0`, a total-flux condition, not Dirichlet.

The wall fluxes are given in full under Q3.

---

## 7. Surface fields (tds2): M, Mas, Mat

- Convection **off** (`Transport Mechanisms: Convection = 0`, `N:2551`; `u_src = userdef`,
  `u = (0,0)`, `N:2175`–`2176`).
- Diffusivity **0** for all three (`D_M = D_Mas = D_Mat = 0`, `N:2204`, `N:2208`, `N:2212`).
- No domain reaction feature.
- Initial value 0 for all three (`N:2320`).
- nflx1 (default, all boundaries, `IncludeConvection = 0`, `N:2259`–`2272`): zero flux.
- **srf1 Surface Reactions** (op `SurfaceReactionsFlux`) on **dif1 (wall)** (`N:2396`–`2412`). It
  imposes the inward flux `J0_c` on each of the three species. The full expressions are under Q1.

The rfd1 multiphysics coupling links spf and tds2 (`N:43737`–`43738`). Because tds2 has
`Convection = 0` and `D = 0`, the coupling cannot move M, Mas or Mat. The influence runs the other
way: spf's viscosity reads `Mat` through `mu1(Mat)`. Whether rfd1 adds anything else (it is meant
for concentrated-species density coupling) **cannot be checked without COMSOL's equation view**. For
diluted species with constant `rho_b` it should be inert.

---

## 8. Mesh

| Item | nowound_011 | wound_001 | Cite |
|---|---|---|---|
| Geometry | Imported from mesh part `mpart1`, which imports a NASTRAN file (stored path `...\data\raw\biochem_anchors\vessel_2.nas`); "Form Union" | Same pattern | `N:2614`, `NT:198`–`211` |
| Mesh sequence | user-controlled `mesh1` (remeshes the imported geometry) | same | `N:4878` |
| `size` (global, "Fluid dynamics", custom) | hmax 0.075, hmin 5e-4, hcurve 0.2, hnarrow 1, hgrad 1.05 | identical | `N:4937`–`4945` |
| `size1` (boundaries, "Fine" predefined + custom) | hmax 0.2, hmin 0.00571, hcurve 0.3, hnarrow 1, hgrad 1.13 | hmax 0.0457, hmin 0.00131 | `N:4977`–`4985`, `W:5452`–`5454` |
| Corner refinement | min angle 240°, element size scaling 0.25 | same | `NT:621`–`624` |
| Free triangular | remaining entities, smoothing 4 iterations / depth 4, method auto | same | `N:5040`–`5061` |
| Boundary layers | **none** (no BL feature) | none | (absence) |
| Result | 4798 triangles, min quality 0.664, avg 0.940 | 4826, 0.690, 0.948 | `N:4910`, `W:5385` |
| Bounding box | x −0.0105..5.698, y −7.172..0.533 | x 0..10, y −0.664..0.643 | `N:5111`, `W:5586` |

The element order follows the physics: P2 velocity, P1 pressure, P1 bulk species, P2 surface fields.

`size1`'s selection is stored as `entities='-4,-1'`. Read with the encoding in §3.4 that is an empty
list, but more likely it means "all boundaries" (it is the boundary-size node). **Not certain.** The
per-vessel `size1` values come from the Python generator (`src/data_gen/lib/anchor_generator.py`),
not from a fixed template.

---

## 9. Studies and solver

### 9.1 Study 1 "fluid + biochemistry" (`std1`)

| Setting | Value | Cite |
|---|---|---|
| Step | Time Dependent | `N:5190` |
| Output times | `range(0,150,30000)`, i.e. 201 outputs | `N:5202` |
| Relative tolerance | 0.005 | `N:5204` |
| Physics solved | spf, tds, tds2 all on; rfd1 on | `N:5218`, `N:5230` |
| Initial values | `useinitsol = on`, `initmethod = sol`, `initstudy = zero`, `initsol = current`, `solnum = last` | `N:5232`–`5250` |

What the initial-value settings mean is **ambiguous**: "Solution" method, but the study is
"Zero solution". The most likely reading is that the physics initial-value nodes are used (§5.1,
§6.3, §7), i.e. **flow starting from rest**. COMSOL's GUI would settle it.

### 9.2 Time-dependent solver `t1` (`N:6395`–`6451`)

- BDF (log: "Time-dependent solver (BDF)").
- Solver control = user. `rtol = 0.005`, global absolute tolerance factor 0.05.
- Per-variable atol method "global", factor 0.1, except pressure: "scaled", factor 1.
- `consistent = off` (no consistent initialization), `estrat = exclude` (algebraic variables
  excluded from the error estimate), `stabcntrl = on`.
- Number of degrees of freedom solved for: 74,946 (+66,863 internal), in the log.

These settings are left at their defaults in the file, which records only that they are defaults:
time-step selection, max and min BDF order, initial step and max step. The cached build key at
`N:6403` (a signature from an earlier configuration) records `tstepsbdf free`, `initialstepbdf
0.001 (inactive → automatic)`, `maxstepconstraintbdf auto`, `maxorder 2`, `minorder 1`, `eventtol
0.01`, `masssingular maybe`, `consistent bweuler`, `bwinitstepfrac 0.01`. The 6486 s log ran at
**BDF order 1 throughout** and took steps up to 1728 s.

**Treat max order 2 and free stepping as the most likely values, not verified ones.**

### 9.3 Nonlinear and linear solver

- **Fully coupled** (no segregated groups) `fc1` (`N:6500`–`6586`): `dtech = hnlin` (highly nonlinear
  Newton), `maxiter = 50`, `ntolfact = 0.6`, `jtech = once` (Jacobian updated once per step),
  `damp = 0.9`, Anderson acceleration (`stabacc = aacc`, dim 5, mixing 0.9, delay 1).
- Direct linear solver `d1` (MUMPS per the cached key): pivot threshold 0.1, pivot perturbation 1e-13
  (`N:6615`–`6629`).

**No events, no stop condition** (`EventList` empty, `stopcond` off).

### 9.4 Study 2 "only fluid" (`std2`)

Time Dependent, `range(0,0.1,15)`, `rtol 0.005`. spf on, tds and tds2 **off**, rfd1 off
(`N:5409`–`5439`). It is a separate 15 s flow-only solve. Study 1 does not start from it (see §9.1).

---

## 10. Diff: wound model vs no-wound (`phase2_wound_001` vs `phase2_nowound_011`)

The diff covers parameters, physics, functions, materials, selections and studies. Apart from the
mesh and timestamps, the only differences are:

1. **The wall-law selection widens.** fl1 (bulk wall flux) and srf1 (surface fields) apply to `uni1`
   = wall ∪ wound = {2–7} instead of `dif1` (`W:1760`, `W:2491`). Their expressions are unchanged.
2. **New `fl2` "WoundFlux_9spec"** on `sel1` = wound {4, 5} (`W:1965`–`1979`), species
   rp, ap, apr, aps, PT, th. Verbatim J0:
   ```
   rp : -(Sat(M)*k_rs*RP)*step2t(t)
   ap : -((Sat(M)*k_as*AP)+(Mas/M_inf*k_as*AP))*step2t(t)
   apr:  (lambda*Sat(M)*k_rs*RP)*step2t(t)
   aps:  Mat*s_t*step2t(t)
   PT : -beta*(phi_at*Mat)*PT*step2t(t)
   th :  beta*(phi_at*Mat)*PT*step2t(t)
   ```
   This is the wall law with **both shear gates removed**: no `d(spf.sr,x)<sgt` branch and no
   `spf.sr<lss` condition.
3. **New `srf2` "SfcRxn_3spec"** on `sel1` (`W:2534`–`2550`):
   ```
   J0_M   = Da*(Sat(M)*(k_rs*RP+k_as*AP))*step2t(t)
   J0_Mas = Da*(Sat(M)*(k_rs*RP+k_as*AP))*step2t(t)
   J0_Mat = Da*(Sat(M)*k_rs*RP+Sat(M)*k_as*AP+(Mas/M_inf)*k_aa*AP)*step2t(t)
   ```
4. A dead global variable `U` (§3.1). Cosmetic changes to plot limits only.

**Open question: overlap on the wound edges.** Boundaries 4 and 5 are in *both* `uni1` (fl1, srf1)
and `sel1` (fl2, srf2). Whether COMSOL **adds** the two fluxes there or lets the later node
(fl2/srf2) **override** fl1/srf1 depends on whether these feature types are "contributing". That is
not recorded in the `.mph`.

- If they override, the wound edge carries only the ungated law.
- If they contribute, it carries the ungated law plus the gated law. The gated part only adds where
  its gates fire, which is mostly never at t = 0.

**Resolve this before claiming exact wound reproduction.** It can be done by checking `J0`-type
exports on wound nodes where `spf.sr < 25`.

---

## 11. Diff: phase1_template vs phase2

| Item | phase1_template | phase2 (nowound_011) |
|---|---|---|
| Unit system | **SI** (`P1:13`) | **None** (raw CGS) |
| Physics | spf only | spf + tds + tds2 + rfd1 |
| Velocity/pressure order | **`order_fluid = 2`, P2+P1** (`P1:1018`) | P2+P1 |
| Viscosity | Carreau, `mu0 = 0.056[Pa*s]`, `mu_inf = 0.0035[Pa*s]`, `lam_car = 3.313[s]`, `n_car = 0.3568`; no gelation factor (`P1:363`–`369`) | Same blood at G = 1 (0.56 P / 0.035 P), times gelation |
| Density | `rho_fluid = 1050 [kg/m^3]` (`P1:43`) | 1.106 (g/cm³) |
| Inlet | Fully developed flow, `Uavfdf = U_inlet`, where `U_inlet = 0.1 [m/s]` is a placeholder "overwritten by python" (`P1:52`, `P1:787`) | Fully developed flow, `U_inlet` from Re = 450 |
| Re | `Re_target = 75`, not wired to U_inlet in the template (`P1:44`) | 450, wired through `U_inlet` |
| Outlet | Pressure 0, suppress backflow (`P1:872`–`876`) | same |
| Stabilization | streamline + crosswind + isotropic (delid 0.25), identical to phase2 spf (`P1:1225`–`1245`) | same |
| Studies | Std1 **Stationary** (`P1:2457`); Std2 Time Dependent `range(0,0.1,15)` (`P1:2606`) | Time Dependent 0–30000 s |
| Mesh | Imported NASTRAN as-is (`vessel_2960.nas`, 5547 triangles), **no remeshing** (`P1:2126`–`2146`) | Imported geometry **remeshed** by COMSOL (§8) |
| Dead variable | `mu_final = mu_inf + (mu_0 - mu_inf)*(1+(lambda_cy*spf.sr)^a_yasuda)^((n_index-1)/a_yasuda)` with a = 2 (equal to Carreau), unused because `mu = mu_final` sits on the inactive Newtonian slot (`P1:1421`, `P1:344`) | (n/a) |

**The P1+P1 vs P2+P1 question.** The phase1_template `.mph` *on disk* (saved 2026-08-29) is
**P2+P1**. The repository says the kinematics corpus was solved P1+P1 (AGENTS.md;
`anchor_generator.py:288`–`316` sets `order_fluid` from `PhysicsConfig.comsol_order_fluid` at
generation time). The file cannot tell us which order a given corpus vessel used. That was decided
by the Python generator when the vessel was solved, not by this template.

---

## 12. Answers to the open questions

### Q1. The full ODE for M, Mas and Mat

**There is no ODE node.** M, Mas and Mat are **domain** dependent variables of a second Transport of
Diluted Species interface (`tds2`, `N:2065`, components `M, Mas, Mat` at `N:2088`), on quadratic
Lagrange elements (`N:2466`). Each has diffusivity 0 (`N:2204`/`2208`/`2212`), no convection
(`N:2551`), no domain source, initial value 0 (`N:2320`), and zero flux everywhere except the wall.
On the wall, the Surface Reactions feature srf1 imposes an inward flux `J0` (`N:2396`–`2412`). In
weak form, for every test function v of the P2 space:

```
∫_Ω (∂c/∂t) v dΩ = ∫_wall J0_c v ds          c ∈ {M, Mas, Mat}
```

The flux expressions are verbatim from `N:2408`, `N:2410` and `N:2412`:

```
J0_M   = Da*((if(d(spf.sr,x)<sgt, (L/gamma_m)*abs(d(spf.sr,x))*Sat(M)*k_rs*RP, 0)
              +if(d(spf.sr,x)<sgt, (L/gamma_m)*abs(d(spf.sr,x))*Sat(M)*k_as*AP, 0)
              +if(spf.sr<lss,Sat(M)*(k_rs*RP+k_as*AP),0)))*step2t(t)
J0_Mas = (identical to J0_M)
J0_Mat = Da*((if(d(spf.sr,x)<sgt, (L/gamma_m)*abs(d(spf.sr,x))*Sat(M)*k_rs*RP, 0)
              +if(d(spf.sr,x)<sgt, (L/gamma_m)*abs(d(spf.sr,x))*Sat(M)*k_as*AP, 0)
              +if(d(spf.sr,x)<sgt, (L/gamma_m)*abs(d(spf.sr,x))*Mas/M_inf*k_aa*AP, 0)
              +if(spf.sr<lss, Sat(M)*k_rs*RP+Sat(M)*k_as*AP+(Mas/M_inf)*k_aa*AP,0)))*step2t(t)
```

In maths, with g_sep = 1[∂_x γ̇ < −750], γ̇ = `spf.sr`, g_ls = 1[γ̇ < 25], and
G = (0.075/150)·|∂_x γ̇| = 5e-4·|∂_x γ̇|:

```
J0_M = J0_Mas = Da · step2t(t) · Sat(M) · (k_rs·RP + k_as·AP) · (g_sep·G + g_ls)
J0_Mat        = J0_M + Da · step2t(t) · (Mas/M_inf) · k_aa · AP · (g_sep·G + g_ls)
```

Raw values: Da = 1e-4, k_rs = 0.0037, k_as = k_aa = 0.045, M_inf = 7e6.

Three things to note:

- `d(spf.sr,x)` is the derivative along the **global x axis**, not along the wall or the flow. That
  makes the separation gate depend on the vessel's orientation. With P2 velocity it is a
  second-derivative quantity, and with P1 velocity it is identically zero (see
  `anchor_generator.py:668`–`691`).
- RP, AP and Mat are evaluated at the wall from the bulk fields. The wall itself is no-slip.
- The gates are hard `if`s, and the time switch-on `step2t` is a C2 step from 10.75 s to 13.25 s.

**The term you fitted.** Your fit, "6.3e-4 cm/s × G × (Mas/Minf) × ap", matches the Mat-only
contribution `Da·k_aa·(Mas/M_inf)·AP·(g_sep·G + g_ls)`, whose coefficient is
Da·k_aa = 1e-4 × 0.045 = **4.5e-6**. 6.3e-4 / 4.5e-6 = **140**, which falls inside your observed
40–150× band.

**Why d(Mat)/dt is 40–150× J0_Mat.** This is an inference from the weak form above, not a stored
expression. A boundary flux on a field with D = 0 is not a pointwise ODE. With FE basis functions,
`dMat/dt` at a wall node is `J0 × (boundary load)/(element mass)`, roughly **J0 / h_n**, where h_n is
the wall-normal element size. For h_n ≈ 0.007–0.025 (boundary `size1` hmin 0.00571 to a few times
that) this gives about 40–150 per unit length. So the 40–150× factor is the inverse wall-element
thickness, and it varies from node to node with the mesh. The consequence is that **M, Mas and Mat,
and therefore Sat(M), `mu1(Mat)` and the clot, are mesh-dependent by construction**. A FEniCSx
rebuild reproduces COMSOL only with the same element (P2), the same weak form and a consistent
(not lumped) mass matrix. Matching the mesh's wall-normal size matters as well.

### Q2. How Mat exists in the domain

Mat is a **genuine domain field**: a tds2 concentration on all domains (`N:2070`–`2071`), P2
(`N:2466`). It is **not** an extrusion, projection or boundary variable; the model contains no
general-extrusion, projection or boundary-ODE operator (the `CplList` has only `intop1`, and
`OdeList` is empty).

Its only source is the wall flux, so why is it nonzero 2–3 hops into the domain? There is no
diffusion and no convection to carry it, so the spread has to come from the discretization. In the
weak form ∫ ∂_t Mat v = ∫_wall J0 v, the consistent P2 mass matrix couples every node of a wall
element to the boundary load. Solving M_h·dMat/dt = F puts nonzero rates on the interior corner and
midside nodes of the wall-adjacent elements, and weaker values on the next layer. On the quadratic
pack graph, "2–3 hops" (corner → midside → corner) is exactly the first one or two element layers.

tds2's consistent stabilization (streamline plus Do Carmo–Galeão crosswind, `N:2515`–`2518`) is built
from the velocity and the residual. With u = 0 it should not act, but **that cannot be confirmed
without COMSOL**.

To reproduce it, solve the same P2 weak form with a consistent mass matrix. A lumped mass matrix would
confine Mat to the boundary nodes and would *not* reproduce the off-wall mu1(Mat) ≈ 79.

### Q3. Wall boundary conditions for each bulk species

fl1, "General inward flux" on wall `dif1`; verbatim J0 at `N:1746`. Define:

```
GATE_rp = (if(d(spf.sr,x)<sgt,(L/gamma_m)*abs(d(spf.sr,x)),0) + if(spf.sr<lss,1,0))
```

as shorthand for the paired `if`s in the file (the file writes each term out).

| Species | Inward flux J0 (verbatim, then maths) |
|---|---|
| rp (platelet uptake, resting) | `(-if(d(spf.sr,x)<sgt, (L/gamma_m)*abs(d(spf.sr,x))*Sat(M)*k_rs*RP, 0)-if(spf.sr<lss, Sat(M)*k_rs*RP, 0))*step2t(t)` → **−step2t·Sat(M)·k_rs·RP·(g_sep·G + g_ls)** |
| ap (platelet uptake, activated) | `(-((if(...<sgt, (L/gamma_m)*abs(...)*Sat(M)*k_as*AP, 0)+if(...<sgt, (L/gamma_m)*abs(...)*Mas/M_inf*k_as*AP, 0)))-((if(spf.sr<lss, Sat(M)*k_as*AP, 0)+if(spf.sr<lss, Mas/M_inf*k_as*AP, 0))))*step2t(t)` → **−step2t·(Sat(M) + Mas/M_inf)·k_as·AP·(g_sep·G + g_ls)**. Uses **k_as** (not k_aa) on the Mas term. |
| apr (ADP release) | `((if(...<sgt, lambda*(L/gamma_m)*abs(...)*Sat(M)*k_rs*RP, 0)+if(spf.sr<lss,lambda*Sat(M)*k_rs*RP, 0)))*step2t(t)` → **+λ·step2t·Sat(M)·k_rs·RP·(g_sep·G + g_ls)**, released only on *resting*-platelet adhesion |
| aps (TxA2 release) | `Mat*s_t*step2t(t)` → **+s_t·Mat·step2t** |
| PT (prothrombin consumption) | `-beta*(phi_at*Mat)*PT*step2t(t)` → **−β·φ_at·Mat·PT·step2t** |
| th (thrombin source) | `beta*(phi_at*Mat)*PT*step2t(t)` → **+β·φ_at·Mat·PT·step2t** |
| at, fg, fi | none (species flag 0, J0 = 0): zero flux |

Bulk fluxes are **not** multiplied by `Da`; the M, Mas and Mat surface fluxes are. Bulk uptake
therefore does not equal surface gain (mass is not conserved between the bulk and the surface
fields). That is how the model is written.

Inlet: Danckwerts flux with c0 (§6.3). Outlet: Outflow. Everything else: no flux.

### Q4. Is Sat(M) = 1 − Mas/Minf? Is M identical to Mas?

- `Sat(M) = 1-M/M_inf`, with argument `M` (`N:3507`–`3511`). It is called as `Sat(M)` everywhere.
  So literally it is 1 − **M**/M_inf.
- **M ≡ Mas.** `J0_M` and `J0_Mas` are the same expression (`N:2408` vs `N:2410`; the only difference
  is one space). They have the same initial value 0, D = 0, the same element and the same tolerances
  (both atol "global", factor 0.1). They are two copies of one equation in one fully coupled solve,
  so they are identical up to solver round-off. That is why `1 − Mas/Minf` matches your exports to
  2e-10. Neither is clipped; `Sat` can go negative if M > M_inf.

### Q5. Keller diffusion: which species, and is tau_max fixed?

- `Ds = 0.18*dRBC^2*(tau_max)/4` (`N:3754`), with `tau_max = 2000[1/s]` a **fixed global parameter**
  (`N:109`). That gives Ds = 2.7225e-5 cm²/s, uniform in space and time. It does **not** use the
  local shear `spf.sr`.
- Added to **rp, ap, PT, th, at** (`N:1512`–`1536`). **Not** added to apr, aps, fg or fi, nor to
  M/Mas/Mat (D = 0).

### Q6. Inlet profile, Re = 450 and the outlet

See §5.3.

- `U_inlet = Re_target·mu_b/(rho_b·L_inlet)` (`N:3807`), with `L_inlet = intop1(1)`, the inlet
  length (`N:3806`, `N:3384`–`3399`).
- Imposed as **fully developed flow at that average velocity** (`N:834`, `N:853`–`854`). COMSOL
  computes the profile for the actual Carreau-plus-gelation viscosity, so it is **not a parabola**.
- Outlet: static pressure 0 with backflow suppression (`N:945`–`948`).
- No time ramp on the flow (the `p0 = 800*stept(t)` ramp is inactive).
- Initial velocity 0 (§5.1, but see the initial-value ambiguity in §9.1).

### Q7. Do the bulk reactions match the repo kernels?

`src/oss_cfd/kinetics.py` **does not exist**, in this checkout or in any commit
(`git log --all -- 'src/oss_cfd/*'` is empty). Only `src/core_physics/biochem_physics_kernels.py`
(`.Kinetics`, `biochem_adr_residual`, `biochem_wall_residual`) was compared. Its SI constants
(`src/config.py:562`–`624`) convert correctly from COMSOL's raw CGS/µM values; every number checked
matches after conversion.

Discrepancies, most consequential first:

1. **Wall availability uses the wrong argument.** The kernel uses
   `availability = 1 − (M + Mas + Mat)/Minf` (`biochem_physics_kernels.py:586`, `:627`). COMSOL uses
   `Sat(M) = 1 − M/M_inf`. With M ≡ Mas and Mat ≥ M, the kernel saturates at least 3× too early. The
   kernel also clamps availability to [1e-8, 1]; COMSOL does not clamp.
2. **Antithrombin uses swapped Gamma arguments.** The kernel uses `R_AT = −Γ(T, AT)·T` (`:256`).
   COMSOL computes `R_at = −Gamma(AT,T)*T` = −k_1t·c_H·**T**·T/(K_at·K_T + **AT**·K_at + T·AT)
   (`N:1808`, formal arguments `(T, AT)` at `N:3484`). R_th matches.
3. **Stabilization is missing.** COMSOL's tds and spf both have **isotropic diffusion on**
   (`delid 0.25`), plus streamline and crosswind (Codina) stabilization (§4.1). That is extra
   artificial diffusion the kernel does not model.
4. **The gates are hard in COMSOL and soft in the kernel.**
   - `kpa_mech`, `Omega<500`, `d(spf.sr,x)<sgt` and `spf.sr<lss` are hard `if`s in COMSOL. The kernel
     uses sigmoid soft steps (temperatures `soft_step_T_*`, `config.py:644`–`648`).
   - `Act_step` is a C2 polynomial step over [0.95, 1.05]; the kernel uses a sigmoid at 1.0.
   - `step2t` is a C2 step over [10.75, 13.25] s; the kernel uses `sigmoid(10·(t−12))`
     (`config.py:623`–`624`, `:40`).
5. **The time gate is applied twice to Mat.** `R_Mat = (R_M + ...)·is_active_phase`, where `R_M`
   already includes `is_active_phase` (`:692`–`699`), so the R_M part of Mat gets gate². COMSOL
   applies `step2t` once. This only differs during the 10.75–13.25 s ramp.
6. **The aps, PT and th wall fluxes have no time gate in the kernel** (`:725`–`727`); COMSOL
   multiplies them by `step2t(t)`. This has no numerical effect in practice, because Mat = 0 until
   `step2t` switches on.
7. **The AP flux's Mas term uses k_aa in the kernel** (`pathological_Mas_adhesion` / `low_shear_Mas_adhesion`,
   `:669`–`671`, `:718`–`723`); COMSOL's ap flux uses **k_as** for that term. The values are equal
   (0.045), so this is textual only.
8. **The inlet is Dirichlet in the kernel.** It treats the inlet as "Dirichlet-equivalent"
   (`:467`–`484`); COMSOL uses a Danckwerts total-flux condition.
9. **Surface fields are a pointwise ODE in the kernel.** It writes `dM/dt = Da·R` per wall node
   (`:701`–`703`); COMSOL has a P2 domain field with a boundary flux (Q1/Q2), which carries the
   mesh-dependent 1/h_n factor. The kernel's comment says `surface_damkohler` reproduces exported
   `J0_Mat` to machine precision. That is about J0, **not** about dMat/dt.
10. **Clipping differs slightly.** COMSOL evaluates every rate on clipped species (`if(c<0,eps,c)`)
    but uses raw `PT` and unclipped M/Mas/Mat. The kernel adds 1e-8 to the Gamma and fibrin
    denominators instead. Negligible.

These match: Ω, kpa_chem (other than its smoothing), R_rp, R_ap, R_apr = λ·k_pa·RP,
R_aps, R_PT, R_th, R_fg and R_fi; the Keller species set and Ds; the shear-gradient gate along the
global x axis (the default since `BIOCHEM_SEPARATION_GATE != stream`); and the wall fluxes for rp,
apr, aps, PT and th.

---

## 13. Things not determined (flagged, not guessed)

1. The exact polynomial of COMSOL's C2 Step smoothing (believed to be `flc2hs`, §3.3).
2. The exact form of COMSOL's isotropic-diffusion and crosswind terms (§4.1), and whether tds2's
   stabilization does anything with u = 0 (Q2).
3. Whether `sr_lowlimit = 0.01` enters the Carreau law (§5.2).
4. Whether Study 1 starts from the physics initial values or a stored solution (§9.1).
5. BDF max/min order, initial step and max step: defaults, inferred only from a stale cached key (§9.2).
6. Whether rfd1 contributes anything beyond what §7 describes.
7. Wound edges: whether fl1/srf1 and fl2/srf2 add or override on `sel1` (§10).
8. The `size1` boundary selection encoding `-4,-1` (§8).
9. Which `order_fluid` each kinematics-corpus vessel was solved with: decided by the Python
   generator, not the template (§11).
10. Everything about `phase2_nowound_007.mph`, which is not on disk; nowound_011 stands in. The
    physics are identical across the no-wound models checked. Geometry, mesh and solution are
    vessel-specific.

## 14. How these dumps were made (reproducible, read-only)

1. Copy the text parts out of each `.mph` (a zip) with Python's `zipfile`. Re-indent `dmodel.xml`
   and `smodel.json` so that line numbers mean something.
2. Generate `model_listing.txt` from `dmodel.xml` with an expat walker that records each element's
   source line. It decodes COMSOL's `n|m,'a','b'|...` value matrices, and skips results, plots,
   reports and views.
3. Generate `model_tree.txt` from `smodel.json`.

No COMSOL process was started. The `.mph` files' size and mtime were asserted unchanged.
