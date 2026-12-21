"""Collision probability for short-duration encounters (the 2-D "Foster" formulation).

At the time of closest approach (TCA) the relative motion is treated as a straight line,
which is accurate for the high relative speeds (km/s) of almost all LEO conjunctions. The
combined position covariance of the two objects is projected onto the encounter plane (the
plane perpendicular to the relative velocity), and Pc is the probability mass of that 2-D
Gaussian, centred on the miss vector, that falls inside a disk of radius equal to the
combined hard-body radius (HBR).

The disk integral is computed by conditioning: x ~ N(miss, Pxx), z | x is Gaussian, so the
inner integral is a difference of normal CDFs and only the outer integral is numerical
(Gauss-Legendre on x = HBR*sin(theta), which removes the square-root endpoint singularity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(96)


@dataclass(frozen=True)
class EncounterGeometry:
    miss_km: float
    rel_speed_kms: float
    plane_basis: np.ndarray        # rows: x-hat (along the miss vector), z-hat; shape (2, 3)
    miss_2d_km: np.ndarray          # miss vector in the plane, shape (2,)
    cov_2d_km2: np.ndarray          # combined covariance in the plane, shape (2, 2)


@dataclass(frozen=True)
class PcResult:
    pc: float
    pc_max: float                   # worst case over a scaling of the covariance (Alfano 2005)
    mahalanobis: float              # miss distance in standard deviations
    dilution: bool                  # True if the covariance is so large it is diluting Pc
    sigma_major_km: float
    sigma_minor_km: float
    ellipse_angle_rad: float        # orientation of the major axis in the plane


def encounter_geometry(r1, v1, r2, v2, cov1, cov2) -> EncounterGeometry:
    r_rel = np.asarray(r2, float) - np.asarray(r1, float)
    v_rel = np.asarray(v2, float) - np.asarray(v1, float)
    speed = float(np.linalg.norm(v_rel))
    if speed < 1e-9:
        raise ValueError("Relative velocity is zero; the short-encounter model does not apply")
    y_hat = v_rel / speed
    # Remove any residual along-velocity component (TCA found to finite tolerance).
    r_perp = r_rel - np.dot(r_rel, y_hat) * y_hat
    miss = float(np.linalg.norm(r_perp))
    if miss > 1e-12:
        x_hat = r_perp / miss
    else:  # direct hit: any unit vector perpendicular to v_rel will do
        trial = np.array([1.0, 0.0, 0.0]) if abs(y_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_hat = np.cross(y_hat, trial)
        x_hat /= np.linalg.norm(x_hat)
    z_hat = np.cross(x_hat, y_hat)
    basis = np.stack([x_hat, z_hat])
    cov = np.asarray(cov1, float) + np.asarray(cov2, float)
    return EncounterGeometry(
        miss_km=miss,
        rel_speed_kms=speed,
        plane_basis=basis,
        miss_2d_km=np.array([miss, 0.0]),
        cov_2d_km2=basis @ cov @ basis.T,
    )


def pc_circle(miss_2d: np.ndarray, cov_2d: np.ndarray, hbr_km: float) -> float:
    """Probability that a 2-D Gaussian N(miss_2d, cov_2d) falls in a disk of radius hbr at the origin."""
    mx, mz = float(miss_2d[0]), float(miss_2d[1])
    sxx, sxz, szz = float(cov_2d[0, 0]), float(cov_2d[0, 1]), float(cov_2d[1, 1])
    if hbr_km <= 0 or sxx <= 0 or szz <= 0:
        return 0.0
    cond_var = szz - sxz**2 / sxx
    if cond_var <= 0:
        cond_var = 1e-18
    s_cond = np.sqrt(cond_var)

    theta = _GL_NODES * (np.pi / 2)  # [-pi/2, pi/2]
    x = hbr_km * np.sin(theta)
    half = hbr_km * np.cos(theta)  # half chord of the disk at this x
    px = np.exp(-0.5 * (x - mx) ** 2 / sxx) / np.sqrt(2 * np.pi * sxx)
    mean_z = mz + sxz / sxx * (x - mx)
    inner = ndtr((half - mean_z) / s_cond) - ndtr((-half - mean_z) / s_cond)
    integrand = px * inner * hbr_km * np.cos(theta)
    pc = float(np.sum(_GL_WEIGHTS * integrand) * (np.pi / 2))
    return min(max(pc, 0.0), 1.0)


def assess(geom: EncounterGeometry, hbr_km: float) -> PcResult:
    cov = geom.cov_2d_km2
    miss = geom.miss_2d_km
    pc = pc_circle(miss, cov, hbr_km)

    inv = np.linalg.inv(cov)
    m2 = float(miss @ inv @ miss)
    det = float(np.linalg.det(cov))
    # Scaling the covariance by k^2, the small-HBR Pc is HBR^2/(2 k^2 sqrt(det)) exp(-m2/(2k^2)),
    # maximised at k^2 = m2/2. If that optimum is below k=1 we are in the dilution region:
    # a larger uncertainty would *lower* Pc, so a low Pc there is not reassuring.
    if m2 > 1e-12:
        pc_max_small = hbr_km**2 / (np.sqrt(det) * m2 * np.e)
        pc_max = float(min(max(pc_max_small, pc), 1.0))
    else:
        pc_max = pc
    eigval, eigvec = np.linalg.eigh(cov)
    major = eigvec[:, 1]
    return PcResult(
        pc=pc,
        pc_max=pc_max,
        mahalanobis=float(np.sqrt(m2)),
        dilution=m2 < 2.0,
        sigma_major_km=float(np.sqrt(eigval[1])),
        sigma_minor_km=float(np.sqrt(max(eigval[0], 0.0))),
        ellipse_angle_rad=float(np.arctan2(major[1], major[0])),
    )


# Tiers follow common operational practice: 1e-4 is the usual manoeuvre-planning threshold.
def risk_tier(pc: float) -> str:
    if pc >= 1e-4:
        return "red"
    if pc >= 1e-6:
        return "amber"
    return "green"
