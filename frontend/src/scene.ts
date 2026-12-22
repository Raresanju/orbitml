import * as THREE from 'three';

export const EARTH_R = 6378.137;

/** TEME (z north) to three.js (y up), in Earth radii. */
export function temeToScene(x: number, y: number, z: number, scale = 1 / EARTH_R): THREE.Vector3 {
  return new THREE.Vector3(x * scale, z * scale, -y * scale);
}
