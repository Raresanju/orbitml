import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Stars, Html, Line } from '@react-three/drei';
import { apiService } from '../services/api';
import * as THREE from 'three';

// ─── CONSTANTS ───────────────────────────────────────────────────────────────
const EARTH_RADIUS_KM = 6371;
const SCALE = 1 / EARTH_RADIUS_KM;
const HIGH_RISK = 0.7;
const MED_RISK = 0.3;

const riskColor = (r) =>
  r > HIGH_RISK ? '#ff2244' : r > MED_RISK ? '#ff8c00' : '#39ff14';

// ─── STARFIELD CANVAS ─────────────────────────────────────────────────────────
function Starfield() {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let raf;
    let w = canvas.width = window.innerWidth;
    let h = canvas.height = window.innerHeight;

    const STAR_COUNT = 350;
    const METEOR_INTERVAL = 5000;

    const stars = Array.from({ length: STAR_COUNT }, () => ({
      x: Math.random() * w,
      y: Math.random() * h,
      r: Math.random() * 1.4 + 0.2,
      speed: Math.random() * 0.15 + 0.02,
      opacity: Math.random() * 0.7 + 0.2,
      twinkleSpeed: Math.random() * 0.02 + 0.005,
      twinklePhase: Math.random() * Math.PI * 2,
    }));

    let meteors = [];
    const spawnMeteor = () => {
      meteors.push({
        x: Math.random() * w * 1.5,
        y: Math.random() * h * 0.5,
        len: Math.random() * 120 + 60,
        speed: Math.random() * 8 + 6,
        opacity: 1,
        angle: Math.PI / 4 + (Math.random() - 0.5) * 0.3,
      });
    };
    const meteorTimer = setInterval(spawnMeteor, METEOR_INTERVAL);
    spawnMeteor();

    let t = 0;
    const draw = () => {
      t += 0.016;
      ctx.clearRect(0, 0, w, h);

      // Deep space gradient
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.5, 0, w * 0.5, h * 0.5, Math.max(w, h));
      bg.addColorStop(0, '#070c18');
      bg.addColorStop(1, '#050810');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Nebula glows
      const neb = (x, y, col, r) => {
        const g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, col);
        g.addColorStop(1, 'transparent');
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, w, h);
      };
      neb(w * 0.1, h * 0.1, 'rgba(0,40,120,0.12)', w * 0.5);
      neb(w * 0.9, h * 0.85, 'rgba(60,0,120,0.08)', w * 0.4);
      neb(w * 0.5, h * 0.5, 'rgba(0,70,150,0.05)', w * 0.6);

      // Stars
      stars.forEach((s) => {
        s.y -= s.speed * 0.3;
        if (s.y < -2) { s.y = h + 2; s.x = Math.random() * w; }
        const tw = Math.sin(t * s.twinkleSpeed * 60 + s.twinklePhase) * 0.35 + 0.65;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(180,220,255,${s.opacity * tw})`;
        ctx.fill();
      });

      // Meteors
      meteors = meteors.filter((m) => m.opacity > 0.02);
      meteors.forEach((m) => {
        const dx = Math.cos(m.angle) * m.len;
        const dy = Math.sin(m.angle) * m.len;
        const grad = ctx.createLinearGradient(m.x, m.y, m.x + dx, m.y + dy);
        grad.addColorStop(0, `rgba(0,212,255,${m.opacity})`);
        grad.addColorStop(1, 'transparent');
        ctx.beginPath();
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.5;
        ctx.moveTo(m.x, m.y);
        ctx.lineTo(m.x + dx, m.y + dy);
        ctx.stroke();
        m.x += Math.cos(m.angle) * m.speed;
        m.y += Math.sin(m.angle) * m.speed;
        m.opacity -= 0.018;
      });

      raf = requestAnimationFrame(draw);
    };

    draw();
    const onResize = () => {
      w = canvas.width = window.innerWidth;
      h = canvas.height = window.innerHeight;
    };
    window.addEventListener('resize', onResize);
    return () => {
      cancelAnimationFrame(raf);
      clearInterval(meteorTimer);
      window.removeEventListener('resize', onResize);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      style={{ position: 'fixed', inset: 0, zIndex: 0, pointerEvents: 'none' }}
    />
  );
}

// ─── TICKER ───────────────────────────────────────────────────────────────────
function Ticker({ totalSats, highRisk, maxRisk, connected }) {
  const items = [
    `◈ SATELLITES TRACKED: ${totalSats || '—'}`,
    `◈ HIGH RISK OBJECTS: ${highRisk || 0}`,
    `◈ MAX RISK SCORE: ${maxRisk ? (maxRisk * 100).toFixed(1) + '%' : '—'}`,
    `◈ ISS ALTITUDE: ~410 KM`,
    `◈ ORBITAL PERIOD: ~92 MIN`,
    `◈ INCLINATION: 51.6°`,
    `◈ STATUS: ${connected ? 'NOMINAL' : 'OFFLINE'}`,
    `◈ DEBRIS CATALOG: ${totalSats || '—'} OBJECTS`,
  ];
  const text = items.join('     ');
  return (
    <div style={{ overflow: 'hidden', flex: 1, position: 'relative', height: '100%' }}>
      <div
        className="ticker-inner"
        style={{
          display: 'inline-block',
          whiteSpace: 'nowrap',
          fontFamily: "'Space Mono', monospace",
          fontSize: 10,
          color: 'rgba(0,212,255,0.6)',
          letterSpacing: 1,
          lineHeight: '28px',
        }}
      >
        {text}&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{text}
      </div>
    </div>
  );
}

// ─── HEADER ───────────────────────────────────────────────────────────────────
function Header({ connected, stats }) {
  const [utc, setUtc] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const startRef = useRef(Date.now());

  useEffect(() => {
    const t = setInterval(() => {
      setUtc(new Date().toUTCString().slice(17, 25));
      setElapsed(Math.floor((Date.now() - startRef.current) / 1000));
    }, 1000);
    return () => clearInterval(t);
  }, []);

  const fmt = (s) => {
    const h = String(Math.floor(s / 3600)).padStart(2, '0');
    const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
    const sec = String(s % 60).padStart(2, '0');
    return `${h}:${m}:${sec}`;
  };

  return (
    <div
      style={{
        height: 56,
        background: 'rgba(5,8,16,0.95)',
        borderBottom: '1px solid rgba(0,212,255,0.15)',
        display: 'flex',
        alignItems: 'center',
        gap: 0,
        position: 'relative',
        zIndex: 10,
        backdropFilter: 'blur(20px)',
      }}
    >
      {/* Logo */}
      <div
        style={{
          padding: '0 24px',
          borderRight: '1px solid rgba(0,212,255,0.1)',
          display: 'flex',
          flexDirection: 'column',
          minWidth: 160,
        }}
      >
        <span
          className="font-orbitron glow-blue"
          style={{ fontSize: 18, fontWeight: 900, letterSpacing: 4 }}
        >
          ORBIT<span style={{ color: '#fff', textShadow: 'none' }}>ML</span>
        </span>
        <span
          style={{
            fontFamily: "'Space Mono', monospace",
            fontSize: 8,
            color: 'rgba(0,212,255,0.4)',
            letterSpacing: 2,
          }}
        >
          DEBRIS RISK SYSTEM
        </span>
      </div>

      {/* Status + Clock */}
      <div
        style={{
          padding: '0 20px',
          borderRight: '1px solid rgba(0,212,255,0.1)',
          display: 'flex',
          gap: 20,
          alignItems: 'center',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <div
            className="pulse-dot"
            style={{
              width: 7,
              height: 7,
              borderRadius: '50%',
              background: connected ? '#39ff14' : '#ff2244',
              boxShadow: connected ? '0 0 8px #39ff14' : '0 0 8px #ff2244',
            }}
          />
          <span className="font-mono" style={{ fontSize: 9, color: connected ? '#39ff14' : '#ff2244', letterSpacing: 1 }}>
            {connected ? 'CONNECTED' : 'OFFLINE'}
          </span>
        </div>
        <div>
          <div className="font-mono" style={{ fontSize: 14, color: '#00d4ff', letterSpacing: 2 }}>
            {utc} UTC
          </div>
          <div className="font-mono" style={{ fontSize: 8, color: 'rgba(0,212,255,0.4)', letterSpacing: 1 }}>
            MET {fmt(elapsed)}
          </div>
        </div>
      </div>

      {/* Ticker */}
      <Ticker
        totalSats={stats?.total}
        highRisk={stats?.high_risk_count}
        maxRisk={stats?.max_risk}
        connected={connected}
      />

      {/* Right badge */}
      <div
        style={{
          padding: '0 20px',
          borderLeft: '1px solid rgba(0,212,255,0.1)',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-end',
        }}
      >
        <span className="font-mono" style={{ fontSize: 9, color: 'rgba(0,212,255,0.4)', letterSpacing: 1 }}>
          v2.0 · SGP4
        </span>
        <span className="font-mono" style={{ fontSize: 9, color: 'rgba(0,212,255,0.4)', letterSpacing: 1 }}>
          ENSEMBLE ML
        </span>
      </div>

      {/* Scanline */}
      <div
        style={{
          position: 'absolute',
          bottom: 0,
          left: 0,
          right: 0,
          height: 1,
          background: 'linear-gradient(90deg, transparent, rgba(0,212,255,0.5), transparent)',
        }}
      />
    </div>
  );
}

// ─── 3D: EARTH ───────────────────────────────────────────────────────────────
function Earth() {
  const meshRef = useRef();
  const atmoRef = useRef();

  const earthTex = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = 1024; c.height = 512;
    const ctx = c.getContext('2d');
    const g = ctx.createLinearGradient(0, 0, 0, 512);
    g.addColorStop(0, '#0d2140'); g.addColorStop(1, '#193860');
    ctx.fillStyle = g; ctx.fillRect(0, 0, 1024, 512);
    ctx.fillStyle = '#1e5c3a';
    [[200,140,120,70],[420,200,90,55],[600,180,130,60],[150,280,70,40],
     [700,320,80,45],[850,150,100,50],[300,350,60,35]].forEach(([x,y,rx,ry]) => {
      ctx.beginPath(); ctx.ellipse(x,y,rx,ry,0.3,0,Math.PI*2); ctx.fill();
    });
    ctx.fillStyle = '#155230';
    [[350,120,60,35],[500,250,40,25]].forEach(([x,y,rx,ry]) => {
      ctx.beginPath(); ctx.ellipse(x,y,rx,ry,0,0,Math.PI*2); ctx.fill();
    });
    return new THREE.CanvasTexture(c);
  }, []);

  useFrame((_, delta) => {
    if (meshRef.current) meshRef.current.rotation.y += delta * 0.05;
    if (atmoRef.current) atmoRef.current.rotation.y += delta * 0.04;
  });

  return (
    <group>
      <mesh ref={meshRef}>
        <sphereGeometry args={[1, 64, 64]} />
        <meshStandardMaterial map={earthTex} roughness={0.8} metalness={0.1} />
      </mesh>
      <mesh ref={atmoRef} scale={1.015}>
        <sphereGeometry args={[1, 32, 32]} />
        <meshStandardMaterial
          color="#4488ff" transparent opacity={0.08}
          side={THREE.BackSide}
        />
      </mesh>
      <mesh scale={1.05}>
        <sphereGeometry args={[1, 32, 32]} />
        <meshStandardMaterial
          color="#0066ff" transparent opacity={0.04}
          side={THREE.FrontSide} depthWrite={false}
        />
      </mesh>
    </group>
  );
}

// ─── 3D: SATELLITE DOT ────────────────────────────────────────────────────────
function SatDot({ pos, color, isISS, onClick, name }) {
  const mesh = useRef();
  const ring = useRef();
  useFrame(({ clock }) => {
    if (ring.current) {
      const s = 1 + Math.sin(clock.elapsedTime * 3) * 0.3;
      ring.current.scale.setScalar(s);
      ring.current.material.opacity = 0.6 - Math.sin(clock.elapsedTime * 3) * 0.4;
    }
  });
  const sz = isISS ? 0.04 : 0.012;
  return (
    <group position={pos} onClick={onClick}>
      <mesh ref={mesh}>
        <sphereGeometry args={[sz, 12, 12]} />
        <meshBasicMaterial color={color} />
      </mesh>
      {(isISS) && (
        <mesh ref={ring}>
          <sphereGeometry args={[sz * 2, 12, 12]} />
          <meshBasicMaterial color={color} transparent opacity={0.3} />
        </mesh>
      )}
      {isISS && (
        <Html distanceFactor={4}>
          <div style={{
            fontFamily: "'Orbitron',sans-serif", fontSize: 9, color: '#fff',
            background: 'rgba(0,40,100,0.85)', border: '1px solid rgba(0,212,255,0.6)',
            padding: '3px 7px', borderRadius: 3, whiteSpace: 'nowrap',
            textShadow: '0 0 6px #00d4ff', letterSpacing: 1,
            transform: 'translate(-50%,-200%)',
          }}>
            ◈ ISS
          </div>
        </Html>
      )}
    </group>
  );
}

// ─── 3D: ORBIT TRAIL ──────────────────────────────────────────────────────────
function OrbitTrail({ pts, color, opacity }) {
  const geo = useMemo(() => {
    if (!pts || pts.length < 2) return null;
    const g = new THREE.BufferGeometry();
    const arr = new Float32Array(pts.length * 3);
    pts.forEach((p, i) => { arr[i*3]=p[0]; arr[i*3+1]=p[1]; arr[i*3+2]=p[2]; });
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    return g;
  }, [pts]);
  if (!geo) return null;
  return (
    <line geometry={geo}>
      <lineBasicMaterial color={color} transparent opacity={opacity} />
    </line>
  );
}

// ─── 3D: SCENE ────────────────────────────────────────────────────────────────
function Scene({ orbits, predictions, issData, onSatClick }) {
  const riskMap = useMemo(() => {
    const m = {};
    predictions?.results?.forEach(p => { m[p.object_id] = p; });
    return m;
  }, [predictions]);

  const { satPositions, orbitTrails } = useMemo(() => {
    if (!orbits?.positions) return { satPositions: [], orbitTrails: [] };
    const byId = {};
    orbits.positions.forEach(p => {
      if (!byId[p.object_id]) byId[p.object_id] = [];
      byId[p.object_id].push(p);
    });
    const satPositions = Object.values(byId).map(arr => arr[arr.length - 1]);
    const orbitTrails = Object.values(byId).map(arr =>
      arr.map(p => [p.x * SCALE, p.z * SCALE, -p.y * SCALE])
    );
    return { satPositions, orbitTrails };
  }, [orbits]);

  const issTrail = useMemo(() => {
    if (!issData?.positions?.length) return null;
    return issData.positions.map(p => [p.x * SCALE, p.z * SCALE, -p.y * SCALE]);
  }, [issData]);

  const issPos = useMemo(() => {
    if (!issData?.positions?.length) return null;
    const p = issData.positions[0];
    return [p.x * SCALE, p.z * SCALE, -p.y * SCALE];
  }, [issData]);

  return (
    <>
      <ambientLight intensity={0.25} color="#1a3060" />
      <directionalLight position={[5, 3, 5]} intensity={1.4} color="#ffe8c0" />
      <pointLight position={[-4, 2, -4]} intensity={0.3} color="#2244aa" />

      <Earth />

      {orbitTrails.map((pts, i) => {
        const risk = riskMap[satPositions[i]?.object_id];
        const col = risk ? riskColor(risk.predicted_severity) : '#00d4ff';
        return <OrbitTrail key={i} pts={pts} color={col} opacity={0.12} />;
      })}

      {satPositions.slice(0, 800).map((s) => {
        if (s.is_iss) return null;
        const risk = riskMap[s.object_id];
        const col = risk ? riskColor(risk.predicted_severity) : '#00d4ff';
        const p = [s.x * SCALE, s.z * SCALE, -s.y * SCALE];
        return (
          <SatDot key={s.object_id} pos={p} color={col}
            name={s.name || s.sat_name}
            onClick={() => onSatClick(s, risk)} />
        );
      })}

      {issTrail && <OrbitTrail pts={issTrail} color="#ffffff" opacity={0.5} />}
      {issPos && (
        <SatDot pos={issPos} color="#ffffff" isISS name="ISS"
          onClick={() => onSatClick({ name: 'ISS (ZARYA)', object_id: 25544 }, null)} />
      )}

      <axesHelper args={[1.8]} />

      <OrbitControls autoRotate autoRotateSpeed={0.3}
        enablePan minDistance={1.3} maxDistance={12} />
    </>
  );
}

// ─── RISK GAUGE (SVG) ─────────────────────────────────────────────────────────
function RiskGauge({ value }) {
  const pct = Math.min(Math.max(value, 0), 100);
  const angle = -135 + pct * 2.7;
  const col = pct > 70 ? '#ff2244' : pct > 30 ? '#ff8c00' : '#39ff14';
  const r = 44, cx = 60, cy = 60;
  const arcPath = (start, end, color) => {
    const s = (start - 90) * Math.PI / 180;
    const e = (end - 90) * Math.PI / 180;
    const x1 = cx + r * Math.cos(s), y1 = cy + r * Math.sin(s);
    const x2 = cx + r * Math.cos(e), y2 = cy + r * Math.sin(e);
    const large = (end - start) > 180 ? 1 : 0;
    return `M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2}`;
  };
  return (
    <svg width={120} height={80} viewBox="0 0 120 80">
      <path d={arcPath(-135, -45, '#39ff14')} stroke="#39ff14" strokeWidth={5} fill="none" opacity={0.25} />
      <path d={arcPath(-45, 45, '#ff8c00')} stroke="#ff8c00" strokeWidth={5} fill="none" opacity={0.25} />
      <path d={arcPath(45, 135, '#ff2244')} stroke="#ff2244" strokeWidth={5} fill="none" opacity={0.25} />
      <path d={arcPath(-135, -135 + pct * 2.7, col)} stroke={col} strokeWidth={5} fill="none"
        style={{ filter: `drop-shadow(0 0 4px ${col})` }} />
      <line
        x1={cx} y1={cy}
        x2={cx + 38 * Math.cos((angle - 90) * Math.PI / 180)}
        y2={cy + 38 * Math.sin((angle - 90) * Math.PI / 180)}
        stroke={col} strokeWidth={2} strokeLinecap="round"
        style={{ filter: `drop-shadow(0 0 3px ${col})`, transition: 'all 0.8s ease' }}
      />
      <circle cx={cx} cy={cy} r={4} fill={col} style={{ filter: `drop-shadow(0 0 4px ${col})` }} />
      <text x={cx} y={cy + 18} textAnchor="middle"
        style={{ fontFamily: "'Space Mono',monospace", fontSize: 11, fill: col, fontWeight: 700 }}>
        {pct.toFixed(0)}%
      </text>
    </svg>
  );
}

// ─── PANEL HEADER ─────────────────────────────────────────────────────────────
function PanelHeader({ label }) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
      <div style={{ width: 2, height: 14, background: '#00d4ff', boxShadow: '0 0 6px #00d4ff' }} />
      <span className="font-orbitron" style={{ fontSize: 9, letterSpacing: 2, color: 'rgba(0,212,255,0.7)', textTransform: 'uppercase' }}>
        {label}
      </span>
    </div>
  );
}

// ─── STAT ROW ─────────────────────────────────────────────────────────────────
function StatRow({ label, value, color }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
      <span style={{ fontFamily: "'Space Mono',monospace", fontSize: 9, color: 'rgba(0,212,255,0.45)', letterSpacing: 1 }}>
        {label}
      </span>
      <span className="font-mono" style={{ fontSize: 13, color: color || '#00d4ff', fontWeight: 700 }}>
        {value}
      </span>
    </div>
  );
}

// ─── LEFT SIDEBAR ─────────────────────────────────────────────────────────────
function LeftSidebar({ hours, setHours, stepMinutes, setStepMinutes, model, setModel,
  onLoadOrbits, onTrackISS, onPredict, loading, trackingISS, predicting, issActive }) {

  const MODELS = ['transformer', 'lstm', 'rf', 'gbr', 'ensemble'];

  return (
    <div style={{
      width: 220, background: 'rgba(5,8,16,0.92)', borderRight: '1px solid rgba(0,212,255,0.1)',
      display: 'flex', flexDirection: 'column', gap: 0, zIndex: 5, overflowY: 'auto',
      backdropFilter: 'blur(20px)',
    }}>
      <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>

        {/* Parameters */}
        <div className="glass-card" style={{ padding: 14, position: 'relative' }}>
          <div className="corner-tl" /><div className="corner-tr" />
          <div className="corner-bl" /><div className="corner-br" />
          <PanelHeader label="Parameters" />

          <div style={{ marginBottom: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
              <span className="telem-label">HOURS</span>
              <span className="font-mono" style={{ fontSize: 11, color: '#00d4ff' }}>{hours}h</span>
            </div>
            <input type="range" min={1} max={48} value={hours}
              onChange={e => setHours(+e.target.value)} />
          </div>

          <div style={{ marginBottom: 4 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
              <span className="telem-label">STEP</span>
              <span className="font-mono" style={{ fontSize: 11, color: '#00d4ff' }}>{stepMinutes}m</span>
            </div>
            <input type="range" min={5} max={120} step={5} value={stepMinutes}
              onChange={e => setStepMinutes(+e.target.value)} />
          </div>
        </div>

        {/* Model Selector */}
        <div className="glass-card" style={{ padding: 14, position: 'relative' }}>
          <div className="corner-tl" /><div className="corner-tr" />
          <PanelHeader label="ML Model" />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 0 }}>
            {MODELS.map(m => (
              <button key={m} className={`model-tab ${model === m ? 'active' : ''}`}
                style={{ flex: '1 0 33%' }}
                onClick={() => setModel(m)}>
                {m.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        {/* Actions */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <button className={`btn-neon ${loading ? 'active-load' : ''}`} onClick={onLoadOrbits} disabled={loading}>
            {loading ? (
              <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}>
                <span className="radar-spin" style={{ display: 'inline-block' }}>◎</span> LOADING...
              </span>
            ) : '◎ LOAD ORBITS'}
          </button>

          <button className={`btn-neon ${issActive ? 'active-iss' : ''}`} onClick={onTrackISS} disabled={trackingISS}>
            {trackingISS ? (
              <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}>
                <span className="radar-spin" style={{ display: 'inline-block' }}>◈</span> TRACKING...
              </span>
            ) : '◈ TRACK ISS'}
          </button>

          <button className="btn-neon" onClick={onPredict} disabled={predicting}
            style={{ borderColor: predicting ? '#ff8c00' : undefined, color: predicting ? '#ff8c00' : undefined }}>
            {predicting ? (
              <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}>
                <span className="radar-spin" style={{ display: 'inline-block' }}>⬡</span> COMPUTING...
              </span>
            ) : '⬡ RUN PREDICTION'}
          </button>
        </div>

        {/* Legend */}
        <div className="glass-card" style={{ padding: 14 }}>
          <PanelHeader label="Risk Legend" />
          {[
            { col: '#39ff14', label: 'LOW RISK   < 30%' },
            { col: '#ff8c00', label: 'MED RISK   30–70%' },
            { col: '#ff2244', label: 'HIGH RISK  > 70%' },
            { col: '#ffffff', label: 'ISS  (ZARYA)' },
          ].map(({ col, label }) => (
            <div key={col} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 7 }}>
              <div style={{ width: 8, height: 8, borderRadius: '50%', background: col,
                boxShadow: `0 0 6px ${col}`, flexShrink: 0 }} />
              <span className="font-mono" style={{ fontSize: 9, color: 'rgba(0,212,255,0.5)', letterSpacing: 0.5 }}>
                {label}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

// ─── RIGHT SIDEBAR ────────────────────────────────────────────────────────────
function RightSidebar({ stats, predictions, issData, selectedSat }) {
  const high = predictions?.results?.filter(r => r.is_high_risk).length || 0;
  const total = predictions?.total_analyzed || stats?.total || 0;
  const maxRisk = predictions?.results?.[0]?.predicted_severity || 0;
  const riskPct = Math.min(Math.abs(maxRisk) * 100, 100);

  const issRisk = issData?.risk_assessment;
  const issVel = useMemo(() => {
    if (!issData?.positions?.[0]) return null;
    const p = issData.positions[0];
    return Math.sqrt(p.vx**2 + p.vy**2 + p.vz**2).toFixed(2);
  }, [issData]);
  const issAlt = useMemo(() => {
    if (!issData?.positions?.[0]) return null;
    const p = issData.positions[0];
    const r = Math.sqrt(p.x**2 + p.y**2 + p.z**2);
    return (r - EARTH_RADIUS_KM).toFixed(0);
  }, [issData]);

  return (
    <div style={{
      width: 230, background: 'rgba(5,8,16,0.92)', borderLeft: '1px solid rgba(0,212,255,0.1)',
      display: 'flex', flexDirection: 'column', gap: 0, zIndex: 5, overflowY: 'auto',
      backdropFilter: 'blur(20px)',
    }}>
      <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>

        {/* Orbital Stats */}
        <div className="glass-card" style={{ padding: 14, position: 'relative' }}>
          <div className="corner-tl" /><div className="corner-tr" />
          <PanelHeader label="Orbital Stats" />
          <StatRow label="TOTAL TRACKED" value={total || '—'} />
          <StatRow label="HIGH RISK" value={high || '—'} color={high > 0 ? '#ff2244' : '#39ff14'} />
          <StatRow label="ISS ALTITUDE" value={issAlt ? `${issAlt} km` : '~410 km'} />
          <StatRow label="MODEL" value={predictions?.model_used?.toUpperCase() || '—'} />
        </div>

        {/* Risk Gauge */}
        <div className="glass-card" style={{ padding: 14, position: 'relative' }}>
          <div className="corner-tl" /><div className="corner-tr" />
          <PanelHeader label="System Risk" />
          <div style={{ display: 'flex', justifyContent: 'center' }}>
            <RiskGauge value={riskPct} />
          </div>
          <div className="divider" />
          <StatRow label="MAX SEVERITY"
            value={maxRisk ? Math.abs(maxRisk).toFixed(4) : '—'}
            color={riskPct > 70 ? '#ff2244' : riskPct > 30 ? '#ff8c00' : '#39ff14'} />
        </div>

        {/* ISS Telemetry */}
        {issData && (
          <div className="glass-card" style={{ padding: 14, position: 'relative',
            border: '1px solid rgba(255,255,255,0.15)' }}>
            <div className="corner-tl" /><div className="corner-tr" />
            <PanelHeader label="ISS Telemetry" />
            <div style={{ display: 'flex', justifyContent: 'space-around', marginBottom: 12 }}>
              <div style={{ textAlign: 'center' }}>
                <div className="telem-val" style={{ fontSize: 16 }}>{issAlt || '410'}</div>
                <div className="telem-label">ALT km</div>
              </div>
              <div style={{ textAlign: 'center' }}>
                <div className="telem-val" style={{ fontSize: 16 }}>{issVel || '7.67'}</div>
                <div className="telem-label">km/s</div>
              </div>
            </div>
            <div className="divider" />
            <StatRow label="NORAD ID" value={issData.norad_id || 25544} />
            <StatRow label="RISK STATUS"
              value={issRisk?.is_high_risk ? 'HIGH' : 'NOMINAL'}
              color={issRisk?.is_high_risk ? '#ff2244' : '#39ff14'} />
            {issRisk && <StatRow label="MAX SEVERITY" value={Math.abs(issRisk.max_severity || 0).toFixed(4)} />}
            <StatRow label="INCLINATION" value="51.64°" />
            <StatRow label="PERIOD" value="~92 min" />
          </div>
        )}

        {/* Selected Satellite */}
        {selectedSat && (
          <div className="glass-card" style={{ padding: 14, position: 'relative',
            border: '1px solid rgba(0,212,255,0.25)' }}>
            <div className="corner-tl" /><div className="corner-tr" />
            <PanelHeader label="Selected Object" />
            <div style={{ fontFamily: "'Space Mono',monospace", fontSize: 10, color: '#00d4ff',
              marginBottom: 8, wordBreak: 'break-all' }}>
              {selectedSat.name || selectedSat.sat_name || `OBJ-${selectedSat.object_id}`}
            </div>
            <StatRow label="NORAD ID" value={selectedSat.object_id} />
            {selectedSat.risk && (
              <StatRow label="RISK SCORE"
                value={(Math.abs(selectedSat.risk.predicted_severity || 0) * 100).toFixed(1) + '%'}
                color={riskColor(selectedSat.risk.predicted_severity || 0)} />
            )}
          </div>
        )}

        {/* No data hint */}
        {!predictions && !issData && (
          <div style={{ padding: 20, textAlign: 'center' }}>
            <div style={{ fontSize: 28, marginBottom: 8, opacity: 0.3 }}>◎</div>
            <div className="font-mono" style={{ fontSize: 9, color: 'rgba(0,212,255,0.35)', letterSpacing: 1, lineHeight: 1.8 }}>
              LOAD ORBITS<br />OR<br />TRACK ISS<br />TO BEGIN
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ─── BOTTOM PANEL ─────────────────────────────────────────────────────────────
function BottomPanel({ predictions, issData, onSelect, show, onToggle }) {
  const [filter, setFilter] = useState('ALL');
  const results = predictions?.results || [];

  const filtered = useMemo(() => {
    if (filter === 'HIGH') return results.filter(r => r.predicted_severity > HIGH_RISK);
    if (filter === 'MED') return results.filter(r => r.predicted_severity > MED_RISK && r.predicted_severity <= HIGH_RISK);
    if (filter === 'LOW') return results.filter(r => r.predicted_severity <= MED_RISK);
    if (filter === 'ISS') return issData?.positions?.slice(0, 5) || [];
    return results.slice(0, 100);
  }, [filter, results, issData]);

  const FILTERS = ['ALL', 'HIGH', 'MED', 'LOW', 'ISS'];
  const filterColors = { HIGH: '#ff2244', MED: '#ff8c00', LOW: '#39ff14', ISS: '#ffffff', ALL: '#00d4ff' };

  return (
    <div style={{
      height: show ? 180 : 32,
      background: 'rgba(5,8,16,0.95)',
      borderTop: '1px solid rgba(0,212,255,0.12)',
      transition: 'height 0.3s ease',
      overflow: 'hidden',
      position: 'relative',
      zIndex: 5,
      backdropFilter: 'blur(20px)',
    }}>
      {/* Toggle bar */}
      <div
        onClick={onToggle}
        style={{
          height: 32, display: 'flex', alignItems: 'center', gap: 12,
          padding: '0 16px', cursor: 'pointer',
          borderBottom: show ? '1px solid rgba(0,212,255,0.08)' : 'none',
        }}
      >
        <span className="font-orbitron" style={{ fontSize: 9, color: 'rgba(0,212,255,0.6)', letterSpacing: 2 }}>
          SATELLITE FEED
        </span>
        <span className="font-mono" style={{ fontSize: 9, color: 'rgba(0,212,255,0.35)' }}>
          {results.length} objects
        </span>
        <div style={{ flex: 1 }} />
        {FILTERS.map(f => (
          <button key={f} onClick={e => { e.stopPropagation(); setFilter(f); }}
            style={{
              fontFamily: "'Space Mono',monospace", fontSize: 9, padding: '2px 8px',
              background: filter === f ? `rgba(${f==='HIGH'?'255,34,68':f==='MED'?'255,140,0':f==='LOW'?'57,255,20':f==='ISS'?'255,255,255':'0,212,255'},0.15)` : 'transparent',
              border: `1px solid ${filter === f ? filterColors[f] : 'rgba(0,212,255,0.12)'}`,
              color: filter === f ? filterColors[f] : 'rgba(0,212,255,0.4)',
              borderRadius: 3, cursor: 'pointer', letterSpacing: 0.5,
            }}>
            {f}
          </button>
        ))}
        <span style={{ color: 'rgba(0,212,255,0.4)', fontSize: 10 }}>{show ? '▼' : '▲'}</span>
      </div>

      {/* List */}
      {show && (
        <div style={{ height: 148, overflowY: 'auto', overflowX: 'hidden' }}>
          {filtered.length === 0 && (
            <div className="font-mono" style={{ fontSize: 9, color: 'rgba(0,212,255,0.3)',
              textAlign: 'center', padding: 20, letterSpacing: 1 }}>
              NO DATA — RUN PREDICTION FIRST
            </div>
          )}
          {filtered.map((sat, i) => {
            const risk = sat.predicted_severity || 0;
            const col = riskColor(risk);
            const pct = Math.min(Math.abs(risk) * 100, 100);
            const isHigh = risk > HIGH_RISK;
            return (
              <div key={sat.object_id || i}
                className={`sat-row ${isHigh ? 'high-risk' : ''}`}
                onClick={() => onSelect(sat)}
                style={{ display: 'flex', alignItems: 'center', gap: 10,
                  padding: '5px 16px', borderBottom: '1px solid rgba(0,212,255,0.04)' }}
              >
                <div style={{ width: 6, height: 6, borderRadius: '50%', background: col,
                  boxShadow: `0 0 5px ${col}`, flexShrink: 0 }} />
                <span className="font-mono" style={{ fontSize: 10, color: '#c8e6ff',
                  flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {sat.name || sat.sat_name || `OBJ-${sat.object_id}`}
                </span>
                <div style={{ width: 80, height: 2, background: 'rgba(0,212,255,0.1)', borderRadius: 1, flexShrink: 0 }}>
                  <div style={{ width: `${pct}%`, height: '100%', background: col,
                    borderRadius: 1, boxShadow: `0 0 4px ${col}` }} />
                </div>
                <span className="font-mono" style={{ fontSize: 10, color: col, width: 42,
                  textAlign: 'right', flexShrink: 0 }}>
                  {pct.toFixed(1)}%
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
function OrbitML() {
  const [orbits, setOrbits] = useState(null);
  const [predictions, setPredictions] = useState(null);
  const [issData, setIssData] = useState(null);
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [trackingISS, setTrackingISS] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [selectedSat, setSelectedSat] = useState(null);
  const [hours, setHours] = useState(12);
  const [stepMinutes, setStepMinutes] = useState(30);
  const [model, setModel] = useState('ensemble');
  const [showBottom, setShowBottom] = useState(false);
  const [flashRed, setFlashRed] = useState(false);
  const [error, setError] = useState(null);

  // Backend health check
  useEffect(() => {
    const check = () =>
      apiService.health()
        .then(() => setConnected(true))
        .catch(() => setConnected(false));
    check();
    const t = setInterval(check, 30000);
    return () => clearInterval(t);
  }, []);

  const handleLoadOrbits = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      const data = await apiService.getOrbits(hours, stepMinutes);
      setOrbits(data);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, [hours, stepMinutes]);

  const handleTrackISS = useCallback(async () => {
    setTrackingISS(true); setError(null);
    try {
      const data = await apiService.getISSOrbit(24, 10);
      setIssData(data);
      if (!orbits) {
        const od = await apiService.getOrbits(hours, stepMinutes);
        setOrbits(od);
      }
    } catch (e) { setError(e.message); }
    finally { setTrackingISS(false); }
  }, [hours, stepMinutes, orbits]);

  const handlePredict = useCallback(async () => {
    setPredicting(true); setError(null);
    try {
      if (!orbits) {
        const od = await apiService.getOrbits(hours, stepMinutes);
        setOrbits(od);
      }
      const data = await apiService.predictLive(model, hours, stepMinutes);
      setPredictions(data);
      setShowBottom(true);
      const hasHigh = data?.results?.some(r => r.is_high_risk);
      if (hasHigh) { setFlashRed(true); setTimeout(() => setFlashRed(false), 800); }
    } catch (e) { setError(e.message); }
    finally { setPredicting(false); }
  }, [hours, stepMinutes, model, orbits]);

  const handleSatClick = useCallback((sat, risk) => {
    setSelectedSat({ ...sat, risk });
  }, []);

  const stats = useMemo(() => ({
    total: orbits?.positions ? new Set(orbits.positions.map(p => p.object_id)).size : 0,
    high_risk_count: predictions?.results?.filter(r => r.is_high_risk).length || 0,
    max_risk: predictions?.results?.[0]?.predicted_severity || 0,
  }), [orbits, predictions]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', overflow: 'hidden', position: 'relative' }}>
      <Starfield />
      {flashRed && <div className="flash-red" />}

      <Header connected={connected} stats={stats} />

      {error && (
        <div style={{
          background: 'rgba(255,34,68,0.1)', borderBottom: '1px solid rgba(255,34,68,0.3)',
          padding: '6px 20px', fontSize: 10, color: '#ff2244', fontFamily: "'Space Mono',monospace",
          letterSpacing: 1, zIndex: 10,
        }}>
          ⚠ {error}
        </div>
      )}

      <div style={{ flex: 1, display: 'flex', overflow: 'hidden', position: 'relative', zIndex: 1 }}>
        <LeftSidebar
          hours={hours} setHours={setHours}
          stepMinutes={stepMinutes} setStepMinutes={setStepMinutes}
          model={model} setModel={setModel}
          onLoadOrbits={handleLoadOrbits}
          onTrackISS={handleTrackISS}
          onPredict={handlePredict}
          loading={loading} trackingISS={trackingISS}
          predicting={predicting} issActive={!!issData}
        />

        {/* 3D Canvas */}
        <div style={{ flex: 1, position: 'relative' }}>
          <Canvas
            camera={{ position: [0, 1.5, 3.5], fov: 50 }}
            gl={{ antialias: true, alpha: true }}
            style={{ background: 'transparent' }}
          >
            <Scene orbits={orbits} predictions={predictions}
              issData={issData} onSatClick={handleSatClick} />
          </Canvas>

          {/* Overlay corner decorations */}
          <div className="corner-tl" style={{ position: 'absolute', top: 12, left: 12 }} />
          <div className="corner-tr" style={{ position: 'absolute', top: 12, right: 12 }} />
          <div className="corner-bl" style={{ position: 'absolute', bottom: 12, left: 12 }} />
          <div className="corner-br" style={{ position: 'absolute', bottom: 12, right: 12 }} />

          {/* Center crosshair */}
          <div style={{ position: 'absolute', top: '50%', left: '50%',
            transform: 'translate(-50%,-50%)', pointerEvents: 'none', opacity: 0.15 }}>
            <div style={{ width: 20, height: 1, background: '#00d4ff', position: 'absolute', top: 0, left: -10 }} />
            <div style={{ width: 1, height: 20, background: '#00d4ff', position: 'absolute', top: -10, left: 0 }} />
          </div>

          {/* Loading overlay */}
          {(loading || trackingISS || predicting) && (
            <div style={{
              position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column',
              alignItems: 'center', justifyContent: 'center', pointerEvents: 'none',
            }}>
              <div style={{ position: 'relative', height: 2, width: 200,
                background: 'rgba(0,212,255,0.15)', borderRadius: 1, overflow: 'hidden' }}>
                <div className="loading-scan" />
              </div>
              <div className="font-orbitron" style={{ fontSize: 9, color: 'rgba(0,212,255,0.5)',
                letterSpacing: 3, marginTop: 10 }}>
                {loading ? 'FETCHING ORBITAL DATA' : trackingISS ? 'TRACKING ISS' : 'RUNNING ML INFERENCE'}
              </div>
            </div>
          )}
        </div>

        <RightSidebar stats={stats} predictions={predictions}
          issData={issData} selectedSat={selectedSat} />
      </div>

      <BottomPanel
        predictions={predictions} issData={issData}
        onSelect={handleSatClick} show={showBottom}
        onToggle={() => setShowBottom(v => !v)}
      />
    </div>
  );
}

export default OrbitML;
