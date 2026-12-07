"""cw_delay_evolve_float64 against the textbook CW waveform, with its phase in exact arithmetic.

The textbook phase, (w0^(-5/3) - omega^(-5/3)) / (32 Mc^(5/3)) and its pulsar-term twin, cancels
catastrophically in float64 at small chirp mass, so ATLAS evaluates an algebraically equal
expm1/log1p form. The reference here keeps the textbook form and evaluates it in 50-digit decimal;
the rest of the waveform is written out in numpy and shares no code with ATLAS.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pytest
import jax.numpy as jnp

from ATLAS.signals.deterministic import utils
from ATLAS.signals.deterministic.det_signals import cw_delay_evolve_float64

YEAR = 365.25 * 86400.
# Measured: max |ATLAS - reference| / max |reference| is at most 1.7e-12 over the cases below
# (at 20 nHz, where the phase reaches ~240 rad). The textbook form in float64 gave 2.0 at
# log10_mc 3 and 1.4e-2 at log10_mc 5 (1 nHz), and 8.8e-12 at log10_mc 9 (20 nHz).
TOL = 1e-11


def _textbook_phase(mc, w0, t, path_delay):
    """Orbital phase accumulated since tref, (omega_start^(-5/3) - omega_now^(-5/3)) / (32 Mc^(5/3)),
    in 50-digit decimal from the exact float64 inputs. path_delay = 0 gives the Earth term."""
    with localcontext() as ctx:
        ctx.prec = 50
        mc, w0, t, path_delay = (Decimal(float(x)) for x in (mc, w0, t, path_delay))
        five_thirds, three_eighths = Decimal(5) / 3, Decimal(3) / 8
        fac1 = Decimal(256) / 5 * mc ** five_thirds * w0 ** (Decimal(8) / 3)
        # frequency at tref (w0 for the Earth term) and at the retarded time t - path_delay
        omega_start = w0 * (1 + fac1 * path_delay) ** -three_eighths
        omega_now = w0 * (1 - fac1 * (t - path_delay)) ** -three_eighths
        return float((omega_start ** -five_thirds - omega_now ** -five_thirds) / (32 * mc ** five_thirds))


def _reference_delays(toas, psr_pos, params, psr_phases, psr_dists):
    """The evolving CW delays of Ellis et al. (2012), Earth and pulsar terms, in numpy."""
    log10_mc, log10_fgw, cos_inc, psi, log10_h, cos_theta, gwphi, phase0 = params
    mc = 10 ** log10_mc * utils.Tsun            # chirp mass [s]
    w0 = np.pi * 10 ** log10_fgw                # orbital angular frequency at tref
    sin_theta, inc = np.sqrt(1 - cos_theta ** 2), np.arccos(cos_inc)

    # antenna patterns from the polarisation basis (m, n) and the propagation direction
    m_hat = np.array([np.sin(gwphi), -np.cos(gwphi), 0.])
    n_hat = np.array([-cos_theta * np.cos(gwphi), -cos_theta * np.sin(gwphi), sin_theta])
    prop_hat = -np.array([sin_theta * np.cos(gwphi), sin_theta * np.sin(gwphi), cos_theta])
    m_dot, n_dot, prop_dot = psr_pos @ m_hat, psr_pos @ n_hat, psr_pos @ prop_hat
    fplus = 0.5 * (m_dot ** 2 - n_dot ** 2) / (1 + prop_dot)
    fcross = m_dot * n_dot / (1 + prop_dot)
    # Earth-pulsar light travel time times (1 - cos mu), with cos mu = -prop_dot
    path_delays = psr_dists * utils.kpc / utils.c * (1 + prop_dot)

    mc53 = mc ** (5 / 3)
    fac1 = 256 / 5 * mc53 * w0 ** (8 / 3)
    dist = 2 * mc53 * w0 ** (2 / 3) / 10 ** log10_h
    delays = np.zeros_like(toas)
    for psr in range(len(psr_pos)):
        t = toas[psr] - utils.tref
        # Earth term enters with -1 and no path delay; pulsar term with +1 and its own phase
        for sign, path_delay, extra_phase in [(-1., 0., 0.), (1., path_delays[psr], psr_phases[psr])]:
            omega = w0 * (1 - fac1 * (t - path_delay)) ** (-3 / 8)
            phase = phase0 / 2 + extra_phase + np.array([_textbook_phase(mc, w0, ti, path_delay) for ti in t])
            a_term = -0.5 * (3 + np.cos(2 * inc)) * np.sin(2 * phase)
            b_term = 2 * np.cos(2 * phase) * cos_inc
            alpha = mc53 / (dist * omega ** (1 / 3))
            rplus = alpha * (-a_term * np.cos(2 * psi) + b_term * np.sin(2 * psi))
            rcross = alpha * (a_term * np.sin(2 * psi) + b_term * np.cos(2 * psi))
            delays[psr] += sign * (fplus[psr] * rplus + fcross[psr] * rcross)
    return delays


@pytest.mark.parametrize("log10_fgw", [np.log10(1e-9), np.log10(2e-8)], ids=["1nHz", "20nHz"])
@pytest.mark.parametrize("log10_mc", [3.0, 5.0, 9.0])
def test_cw_delays_match_textbook_phase(log10_mc, log10_fgw):
    """log10_mc 3 and 5 chirp by 1e-15 to 4e-9 over the window, where the float64 textbook form
    failed; log10_mc 9 at 20 nHz chirps by 2% and checks the expm1/log1p form away from that limit."""
    rng = np.random.default_rng(0)
    psr_pos = rng.normal(size=(3, 3))
    psr_pos /= np.linalg.norm(psr_pos, axis=1, keepdims=True)
    psr_dists = np.array([0.5, 1.5, 5.0])                 # kpc
    psr_phases = rng.uniform(0, 2 * np.pi, 3)
    # the CW FFT window at 40 yr runs from about tref - 80 yr to tref + 120 yr
    toas = np.tile(utils.tref + np.linspace(-80., 120., 41) * YEAR, (3, 1))
    params = np.array([log10_mc, log10_fgw, 0.3, 1.1, -14.0, 0.5, 4.0, 6.2])

    atlas = np.asarray(cw_delay_evolve_float64(jnp.asarray(toas), jnp.asarray(psr_pos), jnp.asarray(params),
                                               jnp.asarray(psr_phases), jnp.asarray(psr_dists)))
    reference = _reference_delays(toas, psr_pos, params, psr_phases, psr_dists)
    error = np.max(np.abs(atlas - reference)) / np.max(np.abs(reference))
    assert error < TOL, f"max relative error {error:.1e}"
