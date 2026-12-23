// SGP4 helpers shared by the propagation worker and the main thread.
//
// satellite.js implements the same SGP4 (WGS-72, improved mode) as the backend's python-sgp4,
// and the elements come from the backend's own Satrec objects, so positions here match the
// screening pipeline to well under a kilometre.
//
// Scene frame: TEME with y up, in Earth radii: scene = (x, z, -y) / R_E. Earth is drawn
// rotated by GMST, so orbits are fixed ellipses and the planet turns underneath them.

import { gstime, json2satrec, sgp4, sunPos, type SatRec } from 'satellite.js';
import type { ElementColumns } from '../api';

export const EARTH_R_KM = 6378.137;
export const MU_ER3_S2 = 398600.4418 / EARTH_R_KM ** 3;
const UNIX_EPOCH_JD = 2440587.5;
const MS_PER_DAY = 86_400_000;

export function jdFromMs(ms: number): number {
  return ms / MS_PER_DAY + UNIX_EPOCH_JD;
}

export function msFromJd(jd: number): number {
  return (jd - UNIX_EPOCH_JD) * MS_PER_DAY;
}

/** Build one SGP4 model from element columns; null if the element set is unusable. */
export function satrecAt(cols: ElementColumns, i: number, satnum = i + 1): SatRec | null {
  try {
    const sat = json2satrec({
      OBJECT_NAME: '',
      OBJECT_ID: '',
      EPOCH: cols.EPOCH[i],
      MEAN_MOTION: cols.MEAN_MOTION[i],
      ECCENTRICITY: cols.ECCENTRICITY[i],
      INCLINATION: cols.INCLINATION[i],
      RA_OF_ASC_NODE: cols.RA_OF_ASC_NODE[i],
      ARG_OF_PERICENTER: cols.ARG_OF_PERICENTER[i],
      MEAN_ANOMALY: cols.MEAN_ANOMALY[i],
      NORAD_CAT_ID: satnum % 100000,
      ELEMENT_SET_NO: 999,
      BSTAR: cols.BSTAR[i],
      MEAN_MOTION_DOT: 0,
      MEAN_MOTION_DDOT: 0,
    });
    return sat.error ? null : sat;
  } catch {
    return null;
  }
}

/** Position (and optionally velocity) in scene units at ``ms``; false if SGP4 fails. */
export function stateAt(
  sat: SatRec,
  ms: number,
  pos: Float32Array | number[],
  vel?: Float32Array | number[],
  offset = 0,
  velOffset = 0,
): boolean {
  const pv = sgp4(sat, (jdFromMs(ms) - sat.jdsatepoch) * 1440);
  if (!pv) return false;
  const p = pv.position;
  const x = p.x / EARTH_R_KM;
  const y = p.z / EARTH_R_KM;
  const z = -p.y / EARTH_R_KM;
  const r2 = x * x + y * y + z * z;
  // Reject non-finite output and anything already below the surface or flung off to
  // absurd distances by a stale element set.
  if (!(r2 > 1.0 && r2 < 1e4)) return false;
  pos[offset] = x;
  pos[offset + 1] = y;
  pos[offset + 2] = z;
  if (vel) {
    const v = pv.velocity;
    vel[velOffset] = v.x / EARTH_R_KM;
    vel[velOffset + 1] = v.z / EARTH_R_KM;
    vel[velOffset + 2] = -v.y / EARTH_R_KM;
  }
  return true;
}

export function gmstAt(ms: number): number {
  return gstime(jdFromMs(ms));
}

/** Unit vector to the Sun in scene coordinates. */
export function sunDirection(ms: number): [number, number, number] {
  const { rsun } = sunPos(jdFromMs(ms));
  const n = Math.hypot(rsun.x, rsun.y, rsun.z);
  return [rsun.x / n, rsun.z / n, -rsun.y / n];
}

export interface Geodetic {
  latDeg: number;
  lonDeg: number;
  altKm: number;
}

/** Geodetic latitude/longitude/height (WGS-84) of a scene position at ``ms``. */
export function geodetic(pos: ArrayLike<number>, ms: number): Geodetic {
  // Back to TEME km, then rotate by GMST into the Earth-fixed frame.
  const x = pos[0] * EARTH_R_KM;
  const y = -pos[2] * EARTH_R_KM;
  const z = pos[1] * EARTH_R_KM;
  const g = gmstAt(ms);
  const xe = x * Math.cos(g) + y * Math.sin(g);
  const ye = -x * Math.sin(g) + y * Math.cos(g);
  const a = 6378.137;
  const f = 1 / 298.257223563;
  const e2 = f * (2 - f);
  const p = Math.hypot(xe, ye);
  let lat = Math.atan2(z, p);
  let h = 0;
  for (let k = 0; k < 5; k++) {
    const sin = Math.sin(lat);
    const n = a / Math.sqrt(1 - e2 * sin * sin);
    h = p / Math.cos(lat) - n;
    lat = Math.atan2(z, p * (1 - (e2 * n) / (n + h)));
  }
  return { latDeg: (lat * 180) / Math.PI, lonDeg: (Math.atan2(ye, xe) * 180) / Math.PI, altKm: h };
}

/** Orbital period in minutes from an element set's mean motion. */
export function periodMin(meanMotionRevDay: number): number {
  return 1440 / meanMotionRevDay;
}

/** Perigee and apogee heights (km) from mean motion and eccentricity. */
export function apsides(meanMotionRevDay: number, ecc: number): [number, number] {
  const n = (meanMotionRevDay * 2 * Math.PI) / 86400;
  const a = Math.cbrt(398600.4418 / (n * n));
  return [a * (1 - ecc) - EARTH_R_KM, a * (1 + ecc) - EARTH_R_KM];
}

/** True if a scene position is in Earth's shadow (cylindrical shadow model). */
export function inShadow(pos: ArrayLike<number>, sun: [number, number, number]): boolean {
  const along = pos[0] * sun[0] + pos[1] * sun[1] + pos[2] * sun[2];
  if (along >= 0) return false;
  const px = pos[0] - along * sun[0];
  const py = pos[1] - along * sun[1];
  const pz = pos[2] - along * sun[2];
  return px * px + py * py + pz * pz < 1;
}
