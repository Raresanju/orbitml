import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Conjunction, Positions } from '../api';
import { gmst, TIER_COLORS, TYPE_COLORS } from '../lib';
import { temeToScene } from '../scene';

const ALL_TYPES = [true, true, true, true];

function Controls({ autoRotate }: { autoRotate: boolean }) {
  const { camera, gl } = useThree();
  const controls = useMemo(() => new OrbitControls(camera, gl.domElement), [camera, gl]);
  useEffect(() => {
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.3;
    controls.maxDistance = 14;
    controls.enablePan = false;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 0.25;
    return () => controls.dispose();
  }, [controls, autoRotate]);
  useFrame(() => controls.update());
  return null;
}

function graticuleTexture(): THREE.CanvasTexture {
  const w = 2048;
  const h = 1024;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, '#0a1a2c');
  g.addColorStop(0.5, '#0c2236');
  g.addColorStop(1, '#0a1a2c');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  ctx.lineWidth = 1;
  for (let lon = -180; lon <= 180; lon += 15) {
    const x = ((lon + 180) / 360) * w;
    ctx.strokeStyle = lon === 0 ? 'rgba(56,214,255,0.55)' : 'rgba(56,214,255,0.12)';
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let lat = -75; lat <= 75; lat += 15) {
    const y = ((90 - lat) / 180) * h;
    ctx.strokeStyle = lat === 0 ? 'rgba(56,214,255,0.45)' : 'rgba(56,214,255,0.12)';
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function Earth({ time }: { time: Date }) {
  const tex = useMemo(graticuleTexture, []);
  // Greenwich (texture centre, +x at rotation 0) must point along GMST in the inertial frame.
  const rotation = gmst(time);
  return (
    <group>
      <mesh rotation={[0, rotation, 0]}>
        <sphereGeometry args={[1, 96, 64]} />
        <meshBasicMaterial map={tex} />
      </mesh>
      <mesh scale={1.025}>
        <sphereGeometry args={[1, 64, 32]} />
        <meshBasicMaterial color="#38d6ff" transparent opacity={0.06} side={THREE.BackSide} />
      </mesh>
    </group>
  );
}

function dotTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.45, 'rgba(255,255,255,0.9)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function Objects({ positions, visibleTypes }: { positions: Positions; visibleTypes: boolean[] }) {
  const sprite = useMemo(dotTexture, []);
  const geometry = useMemo(() => {
    const n = positions.norad_ids.length;
    const pos: number[] = [];
    const col: number[] = [];
    const color = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const t = positions.type_codes[i];
      if (!visibleTypes[t]) continue;
      const v = temeToScene(positions.xyz_km[3 * i], positions.xyz_km[3 * i + 1], positions.xyz_km[3 * i + 2]);
      pos.push(v.x, v.y, v.z);
      color.set(TYPE_COLORS[t]);
      col.push(color.r, color.g, color.b);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    return geo;
  }, [positions, visibleTypes]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.018} vertexColors map={sprite} transparent depthWrite={false} alphaTest={0.05} sizeAttenuation />
    </points>
  );
}

function Hotspots({ conjunctions, onSelect }: { conjunctions: Conjunction[]; onSelect?: (c: Conjunction) => void }) {
  const ref = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    if (!ref.current) return;
    const s = 1 + 0.25 * Math.sin(clock.elapsedTime * 2.5);
    ref.current.children.forEach((m) => m.scale.setScalar(s));
  });
  return (
    <group ref={ref}>
      {conjunctions.map((c) => {
        const [x, y, z] = c.primary_state;
        const v = temeToScene(x, y, z);
        return (
          <mesh
            key={c.id}
            position={v}
            onClick={(e) => {
              e.stopPropagation();
              onSelect?.(c);
            }}
            onPointerOver={() => (document.body.style.cursor = 'pointer')}
            onPointerOut={() => (document.body.style.cursor = '')}
          >
            <sphereGeometry args={[0.018, 16, 16]} />
            <meshBasicMaterial color={TIER_COLORS[c.risk_tier]} />
          </mesh>
        );
      })}
    </group>
  );
}

export default function Globe({
  positions,
  conjunctions = [],
  visibleTypes = ALL_TYPES,
  onSelect,
}: {
  positions?: Positions;
  conjunctions?: Conjunction[];
  visibleTypes?: boolean[];
  onSelect?: (c: Conjunction) => void;
}) {
  const reduceMotion = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const time = positions ? new Date(positions.time) : new Date();
  return (
    <Canvas camera={{ position: [2.2, 1.6, 3.4], fov: 45, near: 0.01, far: 100 }} dpr={[1, 2]}>
      <color attach="background" args={['#060a12']} />
      <Earth time={time} />
      {positions && <Objects positions={positions} visibleTypes={visibleTypes} />}
      <Hotspots conjunctions={conjunctions} onSelect={onSelect} />
      <Controls autoRotate={!reduceMotion} />
    </Canvas>
  );
}
