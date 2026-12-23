// A simplified ISS built from primitives: integrated truss, pressurised modules, the eight
// solar array wings (which rotate about the truss to track the Sun, like the real alpha
// joints) and the radiators. Flown in the local-vertical/local-horizontal attitude the
// station actually holds: modules along the velocity, truss across the orbit plane.
//
// Model units are metres; the caller scales it up, because at true size the station would
// be smaller than a pixel from any useful camera distance.

import * as THREE from 'three';

export const ISS_SPAN_M = 109;

export interface IssModel {
  group: THREE.Group;
  /** Orient for position ``r``, velocity ``v`` and Sun direction (all scene frame). */
  orient(r: THREE.Vector3, v: THREE.Vector3, sun: THREE.Vector3): void;
  dispose(): void;
}

export function createIssModel(): IssModel {
  const group = new THREE.Group();
  const body = new THREE.Group(); // x forward (velocity), y across (truss), z nadir
  group.add(body);
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);

  const metal = keep(new THREE.MeshStandardMaterial({ color: 0xb8bec8, metalness: 0.7, roughness: 0.35 }));
  const white = keep(new THREE.MeshStandardMaterial({ color: 0xf2f2ee, metalness: 0.1, roughness: 0.55 }));
  const panel = keep(
    new THREE.MeshStandardMaterial({
      color: 0x2a3f8f,
      metalness: 0.55,
      roughness: 0.3,
      emissive: 0x0b1440,
      emissiveIntensity: 0.6,
    }),
  );
  const gold = keep(new THREE.MeshStandardMaterial({ color: 0xc9a14a, metalness: 0.9, roughness: 0.3 }));

  const box = (w: number, h: number, d: number, m: THREE.Material) => new THREE.Mesh(keep(new THREE.BoxGeometry(w, h, d)), m);
  const cyl = (r: number, len: number, m: THREE.Material) => {
    const mesh = new THREE.Mesh(keep(new THREE.CylinderGeometry(r, r, len, 20)), m);
    mesh.rotation.z = Math.PI / 2; // along x
    return mesh;
  };

  // Integrated truss along y.
  body.add(box(4.5, ISS_SPAN_M, 4.5, metal));

  // Pressurised modules along x (US segment forward, Russian segment aft).
  const modules: [number, number, number][] = [
    // [centre x, length, radius]
    [10, 8.5, 2.2], // Destiny
    [17.5, 7.2, 2.2], // Harmony
    [0, 5.5, 2.3], // Unity
    [-7, 5.0, 1.6], // PMA/FGB link
    [-16, 12.6, 2.05], // Zarya
    [-28, 13.1, 2.1], // Zvezda
  ];
  for (const [x, len, r] of modules) {
    const m = cyl(r, len, white);
    m.position.set(x, 0, 4);
    body.add(m);
  }
  // Columbus and Kibo on Harmony, across the velocity.
  const columbus = cyl(2.2, 6.9, white);
  columbus.rotation.set(0, 0, 0); // cylinder axis is y: across the velocity
  columbus.position.set(18, 5.5, 4);
  body.add(columbus);
  const kibo = cyl(2.2, 11.2, white);
  kibo.rotation.set(0, 0, 0);
  kibo.position.set(18, -7.5, 4);
  body.add(kibo);

  // Radiators, edge-on to the Sun, pointing nadir off the inner truss.
  for (const y of [-14, 14]) {
    const rad = box(1.2, 3.0, 13.6, white);
    rad.position.set(-3, y, 10);
    body.add(rad);
  }
  // Russian segment arrays on Zvezda.
  for (const s of [-1, 1]) {
    const w = box(3.2, 14.5, 0.12, panel);
    w.position.set(-30, s * 9.5, 4);
    body.add(w);
  }

  // Eight solar array wings: four on each outboard truss, each 35 m x 11.6 m, mounted on a
  // rotating joint so they can face the Sun.
  const arrays: THREE.Group[] = [];
  for (const side of [-1, 1]) {
    const joint = new THREE.Group();
    joint.position.set(0, side * 42, 0);
    body.add(joint);
    arrays.push(joint);
    for (const dy of [-6.5, 6.5]) {
      for (const sx of [-1, 1]) {
        const wing = box(35, 11.6, 0.15, panel);
        wing.position.set(sx * 19.5, dy, 0);
        joint.add(wing);
        const mast = box(36, 0.4, 0.4, gold);
        mast.position.set(sx * 19.5, dy, 0);
        joint.add(mast);
      }
    }
  }

  const m = new THREE.Matrix4();
  const xb = new THREE.Vector3();
  const yb = new THREE.Vector3();
  const zb = new THREE.Vector3();
  const sunBody = new THREE.Vector3();
  const qInv = new THREE.Quaternion();

  return {
    group,
    orient(r, v, sun) {
      zb.copy(r).normalize().negate(); // nadir
      xb.copy(v).addScaledVector(zb, -v.dot(zb)).normalize(); // forward, horizontal
      yb.crossVectors(zb, xb);
      m.makeBasis(xb, yb, zb);
      body.quaternion.setFromRotationMatrix(m);
      // Alpha joints: rotate the wings about the truss (body y) so the panel normal (body z
      // at zero rotation) points as close to the Sun as the joint allows.
      qInv.copy(body.quaternion).invert();
      sunBody.copy(sun).applyQuaternion(qInv);
      const angle = Math.atan2(sunBody.x, sunBody.z);
      for (const a of arrays) a.rotation.y = angle;
    },
    dispose() {
      for (const d of disposables) d.dispose();
    },
  };
}
