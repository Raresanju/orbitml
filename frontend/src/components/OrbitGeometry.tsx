import { Canvas, useThree } from '@react-three/fiber';
import { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { ConjunctionDetail } from '../api';
import { temeToScene } from '../scene';

function Controls({ target }: { target: THREE.Vector3 }) {
  const { camera, gl } = useThree();
  const controls = useMemo(() => new OrbitControls(camera, gl.domElement), [camera, gl]);
  useEffect(() => {
    controls.target.copy(target);
    controls.enablePan = false;
    controls.update();
    return () => controls.dispose();
  }, [controls, target]);
  return null;
}

function Arc({ points, color }: { points: THREE.Vector3[]; color: string }) {
  const line = useMemo(
    () => new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color })),
    [points, color],
  );
  useEffect(
    () => () => {
      line.geometry.dispose();
      (line.material as THREE.Material).dispose();
    },
    [line],
  );
  return <primitive object={line} />;
}

/** Both objects' paths around TCA, with Earth for scale: shows the crossing geometry. */
export default function OrbitGeometry({ detail }: { detail: ConjunctionDetail }) {
  const traj = detail.trajectories;
  const { prim, sec, tca } = useMemo(() => {
    const conv = (arr: number[][]) => arr.map(([x, y, z]) => temeToScene(x, y, z));
    const [x, y, z] = detail.primary_state;
    return {
      prim: traj ? conv(traj.primary) : [],
      sec: traj ? conv(traj.secondary) : [],
      tca: temeToScene(x, y, z),
    };
  }, [traj, detail.primary_state]);
  if (!traj) return <div className="empty">Trajectories unavailable (object left the catalog).</div>;
  const cam = tca.clone().multiplyScalar(1.9).add(new THREE.Vector3(0.4, 0.5, 0));
  return (
    <Canvas camera={{ position: cam.toArray(), fov: 45, near: 0.01, far: 100 }} dpr={[1, 2]}>
      <color attach="background" args={['#060a12']} />
      <mesh>
        <sphereGeometry args={[1, 64, 48]} />
        <meshBasicMaterial color="#0c2236" wireframe={false} />
      </mesh>
      <mesh>
        <sphereGeometry args={[1.001, 24, 16]} />
        <meshBasicMaterial color="#38d6ff" wireframe transparent opacity={0.08} />
      </mesh>
      <Arc points={prim} color="#38d6ff" />
      <Arc points={sec} color="#ff8a5b" />
      <mesh position={tca}>
        <sphereGeometry args={[0.012, 16, 16]} />
        <meshBasicMaterial color="#ff4d5e" />
      </mesh>
      <Controls target={tca} />
    </Canvas>
  );
}
