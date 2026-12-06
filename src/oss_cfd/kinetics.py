"""Bulk reactions, wall deposition law and gelation, in COMSOL CGS units (numpy only).

Bulk analytics follow COMSOL's names (checked pointwise against
``src/tests/fixtures/oracle_kinetics.csv``):  Analytic 1 = omega, 2 = kpa_chem, 3 = Gamma.
"""
from __future__ import annotations

import numpy as np

from src.oss_cfd.params import CGSParams


def omega(p: CGSParams, apr, aps, th):
    return aps / p.aps_crit + apr / p.apr_crit + th / p.t_crit


def kpa_chem(p: CGSParams, om):
    """COMSOL Analytic 2: 0 below omega=1, omega/t_act above, capped at 500."""
    om = np.asarray(om, dtype=float)
    return np.where(om < 1.0, 0.0, np.minimum(om / p.t_act, 500.0))


def kpa_mech(p: CGSParams, sr):
    sr = np.asarray(sr, dtype=float)
    return np.where(sr > p.shear_crit, sr / p.shear_crit, 0.0)


def gamma_inhib(p: CGSParams, th, at):
    """COMSOL Analytic 3: heparin-antithrombin inhibition rate of thrombin [1/s]."""
    return p.k1t * p.c_h * at / (p.k_at * p.k_t + th * p.k_at + at * th)


def fibrin_rate(p: CGSParams, th, fg):
    return p.kfi * th * fg / (p.kmfi + fg)


def bulk_rates(p: CGSParams, c: dict, sr):
    """Split each species' reaction into ``(source, linear_sink)`` so the implicit step can
    treat the sink ``-k*C`` implicitly:  R_s = source_s - k_s * C_s.  Coefficients are
    evaluated on the lagged state ``c``.
    """
    kpa = kpa_chem(p, omega(p, c["apr"], c["aps"], c["th"])) + kpa_mech(p, sr)
    gam = gamma_inhib(p, np.maximum(c["th"], 0.0), np.maximum(c["at"], 0.0))
    thr_gen = (p.bphi_at * c["ap"] + p.bphi_rt * c["rp"])          # [1/s] multiplies PT
    fib = fibrin_rate(p, np.maximum(c["th"], 0.0), np.maximum(c["fg"], 0.0))
    z = np.zeros_like(c["rp"])
    return {
        "rp": (z, kpa),
        "ap": (kpa * c["rp"], z),
        "apr": (p.lam_adp * kpa * c["rp"], z),
        "aps": (p.s_t * c["ap"], z + p.k_i),
        "pt": (z, thr_gen),
        "th": (thr_gen * c["pt"], gam),
        "at": (-gam * c["th"], z),
        "fg": (-fib, z),
        "fi": (fib, z),
    }


def step2t(p: CGSParams, t):
    """COMSOL's smoothed adhesion start-up gate (0 before ~t_gate)."""
    return 1.0 / (1.0 + np.exp(-(t - p.t_gate) * 10.0))


def wall_gate(p: CGSParams, sr, dsrx):
    """G = [dsrx<sgt]*(L/gamma_m)*|dsrx| + [sr<lss]  (hard gates, as COMSOL exports them)."""
    sep = (dsrx < p.sgt) * (p.L / p.gamma_m) * np.abs(dsrx)
    low = (sr < p.lss).astype(float)
    return sep + low


def sat(p: CGSParams, mas):
    """Exactly COMSOL's exported Sat(M) on comsol007 (max err 2e-10): 1 - Mas/Minf."""
    return 1.0 - mas / p.minf


def surface_rates(p: CGSParams, G, s2t, rp, ap, mas):
    """Wall platelet fluxes [plt/(cm^2 s)].

    Returns dict with
      ``dmas``    d(Mas)/dt = Da*G*Sat*(k_rs*rp + k_as*ap)*step2t   (M == Mas in COMSOL)
      ``j0_mat``  COMSOL's exported J0_Mat probe (validated to machine precision)
      ``dmat``    d(Mat)/dt = J0_Mat + k_aa_eff*G*(Mas/Minf)*ap*step2t   (ASSUMED closure)
      ``rp_coef`` / ``ap_coef``  wall uptake per unit bulk concentration [cm/s], for the
                  implicit Robin condition on the platelet species.
    """
    s = sat(p, mas)
    fresh_rs = p.da * G * s * p.k_rs * s2t
    fresh_as = p.da * G * s * p.k_as * s2t
    aggr = (p.da * p.k_aa + p.k_aa_eff) * G * (mas / p.minf) * s2t
    j0_mat = p.da * G * (s * (p.k_rs * rp + p.k_as * ap) + mas / p.minf * p.k_aa * ap) * s2t
    dmas = fresh_rs * rp + fresh_as * ap
    dmat = j0_mat + p.k_aa_eff * G * (mas / p.minf) * ap * s2t
    return {"dmas": dmas, "j0_mat": j0_mat, "dmat": dmat,
            "rp_coef": np.maximum(fresh_rs, 0.0), "ap_coef": np.maximum(fresh_as + aggr, 0.0)}


def mu1(p: CGSParams, mat):
    """COMSOL gelation step 1 -> mu_ratio_max around Mat = mat_crit (smoothed over mat_band)."""
    x = (np.asarray(mat, dtype=float) - p.mat_crit) / (p.mat_band / 8.0)
    return 1.0 + (p.mu_ratio_max - 1.0) / (1.0 + np.exp(-np.clip(x, -60, 60)))


def carreau(p: CGSParams, gamma_dot, gel):
    """spf.mu [Poise] = Carreau with both limits scaled by the gelation factor."""
    mu_inf = p.mu_b * gel
    mu_0 = p.mu0 * gel
    return mu_inf + (mu_0 - mu_inf) * (1.0 + (p.lam * gamma_dot) ** p.a) ** ((p.n - 1.0) / p.a)
