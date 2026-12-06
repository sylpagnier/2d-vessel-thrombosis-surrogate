"""COMSOL phase-2 biochem constants in COMSOL's own CGS / micromolar unit system.

Every value is DERIVED from ``BiochemConfig`` / ``PhysicsConfig`` (SI) through the unit map
validated in docs/COMSOL_PHYSICS_VALIDATION.md, so this module cannot drift from the config.
Units: length cm, time s, bulk platelets plt/cm^3, surface platelets plt/cm^2, solutes uM,
viscosity Poise, density g/cm^3.

Values marked ASSUMED are not in any saved COMSOL artifact; they are the closest reading of
the evidence and are listed in docs/OSS_CFD.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.config import BiochemConfig, PhysicsConfig

SPECIES = ("rp", "ap", "apr", "aps", "pt", "th", "at", "fg", "fi")
PLATELETS = ("rp", "ap")            # the shear-enhanced (Keller) species


@dataclass(frozen=True)
class CGSParams:
    # --- flow ---
    rho: float                  # g/cm^3
    mu_b: float                 # Poise, blood baseline = Carreau mu_inf at mu1=1
    mu0: float                  # Poise, Carreau zero-shear at mu1=1
    lam: float                  # s
    n: float
    a: float                    # Yasuda exponent (COMSOL Carreau == a=2)
    re: float                   # Reynolds on inlet width with mu_b
    # --- bulk inlet / initial ---
    c0: dict
    # --- diffusion [cm^2/s] ---
    D: dict
    keller_shear: float         # 1/s, COMSOL's global tau_max for shear-enhanced diffusion
    a_rbc: float                # cm, RBC radius
    # --- activation ---
    aps_crit: float             # uM
    apr_crit: float             # uM
    t_crit: float               # uM
    t_act: float                # s
    shear_crit: float           # 1/s
    # --- thrombin ---
    k1t: float                  # 1/s
    c_h: float                  # uM
    k_at: float                 # uM
    k_t: float                  # uM
    bphi_at: float              # cm^3/(plt s): R_T = bphi*ap*PT  [uM/s]
    bphi_rt: float
    lam_adp: float              # uM per (plt/cm^3)
    s_t: float                  # uM cm^3/(plt s)
    k_i: float                  # 1/s
    kfi: float                  # 1/s
    kmfi: float                 # uM
    # --- surface ---
    da: float                   # Damkohler prefactor (dimensionless)
    k_rs: float                 # cm/s
    k_as: float
    k_aa: float
    minf: float                 # plt/cm^2
    lss: float                  # 1/s
    sgt: float                  # 1/(s cm)
    L: float                    # cm
    gamma_m: float              # 1/s
    t_gate: float               # s, step2t
    # --- gelation ---
    mat_crit: float             # plt/cm^2
    mat_band: float             # plt/cm^2, full width of the smoothed mu1 step
    mu_ratio_max: float
    # ASSUMED: autocatalytic Mat aggregation coefficient [cm/s], fitted on the committed
    # comsol007 wall fixture (docs/OSS_CFD.md section 2).  Not in any COMSOL export.
    k_aa_eff: float = 6.3e-4
    extra: dict = field(default_factory=dict)


def cgs_params(bio: BiochemConfig | None = None, phys: PhysicsConfig | None = None) -> CGSParams:
    b = bio or BiochemConfig()
    p = phys or PhysicsConfig()
    um = 1e3          # mol/m^3 -> uM
    per_cm3 = 1e-6    # plt/m^3 -> plt/cm^3
    per_cm2 = 1e-4    # plt/m^2 -> plt/cm^2
    cms = 100.0       # m/s -> cm/s
    d_cgs = 1e4       # m^2/s -> cm^2/s
    # SI rate constants of the form R[mol/m^3/s] = k[m^3/(plt s)] * C_plt[plt/m^3] * C[mol/m^3]
    # map to R[uM/s] = 1e6 * k * C_plt[plt/cm^3] * C[uM]  (validated: J0_th ratio exactly 1e6).
    return CGSParams(
        rho=p.rho * 1e-3,
        mu_b=p.mu_inf * 10.0,
        mu0=p.mu_0 * 10.0,
        lam=p.lam, n=p.n, a=p.a,
        re=p.re_target,
        c0={"rp": b.c_RP0 * per_cm3, "ap": b.c_AP0 * per_cm3, "apr": 0.0, "aps": 0.0,
            "pt": b.c_pT0 * um, "th": 0.0, "at": b.cAT0 * um, "fg": b.c_Fg0 * um, "fi": 0.0},
        D={"rp": b.D_RP * d_cgs, "ap": b.D_AP * d_cgs, "apr": b.D_APR * d_cgs,
           "aps": b.D_APS * d_cgs, "pt": b.D_PT * d_cgs, "th": b.D_T * d_cgs,
           "at": b.D_AT * d_cgs, "fg": b.D_FG * d_cgs, "fi": b.D_FI * d_cgs},
        keller_shear=2000.0,
        a_rbc=0.5 * b.d_RBC * 100.0,
        aps_crit=b.APScrit * um, apr_crit=b.APRcrit * um, t_crit=b.Tcrit * um,
        t_act=b.t_act, shear_crit=b.shear_crit,
        k1t=b.k_1t, c_h=b.c_H * um, k_at=b.K_at * um, k_t=b.K_T * um,
        bphi_at=b.beta * b.phi_at * 1e6, bphi_rt=b.beta * b.phi_rt * 1e6,
        # per-platelet amounts [mol/plt]: R[uM/s] = 1e3 * lambda * 1e6 * R_plt[plt/cm^3/s]
        lam_adp=b.lambda_adp * 1e9,
        s_t=b.s_t * 1e9,
        k_i=b.k_i, kfi=b.kfi, kmfi=b.kmfi * um,
        da=b.surface_damkohler,
        k_rs=b.k_rs * cms, k_as=b.k_as * cms, k_aa=b.k_aa * cms,
        minf=b.Minf * per_cm2, lss=b.lss, sgt=b.sgt * 1e-2,
        L=b.L_char * 100.0, gamma_m=b.gamma_m, t_gate=b.surface_time_gate_s,
        mat_crit=b.viscosity_mat_crit, mat_band=4.3e6, mu_ratio_max=b.mu_ratio_max,
    )
