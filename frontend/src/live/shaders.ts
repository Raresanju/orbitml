// GLSL for the live view. Every shader includes three's logarithmic-depth chunks, because the
// scene spans from a few kilometres (following the ISS) to tens of Earth radii (GEO, stars).

// ---------------------------------------------------------------- Earth

export const earthVertex = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec2 vUv;
varying vec3 vNormalW;
varying vec3 vPosW;
void main() {
  vUv = uv;
  vNormalW = normalize(mat3(modelMatrix) * normal);
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vPosW = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
  #include <logdepthbuf_vertex>
}`;

export const earthFragment = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>
uniform sampler2D uDay;
uniform sampler2D uNight;
uniform sampler2D uWater;
uniform vec3 uSun;
uniform float uLights;
uniform float uGrid;
varying vec2 vUv;
varying vec3 vNormalW;
varying vec3 vPosW;

float gridLine(float coord, float spacing, float width) {
  float d = abs(fract(coord / spacing + 0.5) - 0.5) * spacing;
  float w = fwidth(coord) * width;
  return 1.0 - smoothstep(0.0, w, d);
}

void main() {
  #include <logdepthbuf_fragment>
  vec3 N = normalize(vNormalW);
  vec3 V = normalize(cameraPosition - vPosW);
  float ndl = dot(N, uSun);
  float day = smoothstep(-0.10, 0.16, ndl);

  vec3 dayC = texture2D(uDay, vUv).rgb;
  vec3 nightC = texture2D(uNight, vUv).rgb;
  float water = texture2D(uWater, vUv).r;

  // Daylight: soft Lambert with a little wrap so the terminator is not a hard line.
  vec3 lit = dayC * (0.04 + 1.15 * max((ndl + 0.05) / 1.05, 0.0));
  // Sun glint on oceans.
  vec3 H = normalize(uSun + V);
  float spec = pow(max(dot(N, H), 0.0), 220.0) * water * 0.16 * day;
  // City lights on the night side, warmed and pushed into HDR so they bloom.
  vec3 lights = pow(nightC, vec3(1.8)) * vec3(1.0, 0.78, 0.48) * 3.2 * uLights;
  vec3 col = mix(lights + dayC * 0.012, lit, day);
  col += spec * vec3(1.0, 0.92, 0.78);
  // Twilight band.
  float twilight = smoothstep(-0.22, 0.0, ndl) * (1.0 - smoothstep(0.0, 0.22, ndl));
  col += twilight * vec3(0.30, 0.10, 0.03) * 0.35;
  // Aerial perspective near the limb.
  float fres = pow(1.0 - max(dot(N, V), 0.0), 2.5);
  col = mix(col, vec3(0.32, 0.58, 1.0) * (0.15 + 0.85 * day), fres * 0.55 * smoothstep(-0.35, 0.3, ndl));

  if (uGrid > 0.0) {
    float lon = vUv.x * 360.0;
    float lat = vUv.y * 180.0;
    float g = max(gridLine(lon, 15.0, 1.2), gridLine(lat, 15.0, 1.2));
    col += vec3(0.25, 0.75, 1.0) * g * 0.18 * uGrid;
  }
  gl_FragColor = vec4(col, 1.0);
}`;

// ---------------------------------------------------------------- atmosphere

// Glow from the closest approach of each view ray to the planet: strongest at the limb,
// falling off exponentially with height, blue on the day side and red at the terminator.
export const atmosphereVertex = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vPosW;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vPosW = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
  #include <logdepthbuf_vertex>
}`;

export const atmosphereFragment = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>
uniform vec3 uSun;
varying vec3 vPosW;
void main() {
  #include <logdepthbuf_fragment>
  vec3 D = normalize(vPosW - cameraPosition);
  float t = max(dot(-cameraPosition, D), 0.0);
  vec3 Q = cameraPosition + t * D;
  float b = length(Q);
  float glow = b > 1.0 ? exp(-(b - 1.0) / 0.022) : exp(-(1.0 - b) / 0.010);
  float s = dot(normalize(Q), uSun);
  vec3 dayCol = vec3(0.32, 0.62, 1.0);
  vec3 duskCol = vec3(1.0, 0.42, 0.16);
  vec3 col = mix(duskCol, dayCol, smoothstep(-0.05, 0.35, s));
  float light = smoothstep(-0.28, 0.12, s);
  gl_FragColor = vec4(col * glow * light * 1.25, 1.0);
}`;

// ---------------------------------------------------------------- satellites

// Positions arrive from the worker at time t0; extrapolate to the frame time with
// p + v dt + 0.5 a dt^2, a the two-body acceleration.
export const pointsVertex = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
attribute vec4 aPos;
attribute vec3 aVel;
attribute float aType;
uniform float uDt;
uniform float uMu;
uniform vec3 uSun;
uniform float uPixelRatio;
uniform float uScale;
uniform float uMask[8];
uniform vec3 uColors[8];
uniform float uSizes[8];
uniform float uAgeS;
varying vec3 vColor;
varying float vAlpha;
void main() {
  int k = int(aType + 0.5);
  if (aPos.w < 0.5 || uMask[k] < 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  vec3 p = aPos.xyz;
  float r = length(p);
  p += aVel * uDt - 0.5 * uMu * p / (r * r * r) * uDt * uDt;

  // Earth's shadow (cylinder): objects in eclipse are drawn dim.
  float along = dot(p, uSun);
  float perp = length(p - along * uSun);
  float lit = along > 0.0 ? 1.0 : smoothstep(0.985, 1.015, perp);

  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  #include <logdepthbuf_vertex>

  float att = clamp(3.2 / -mv.z, 0.65, 3.0);
  gl_PointSize = uSizes[k] * uScale * att * uPixelRatio;
  vec3 c = uColors[k];
  // Fresh fragments glow white-hot and cool to their layer colour over the first hours.
  if (k == 5) c = mix(vec3(1.6, 1.5, 1.3), c, smoothstep(0.0, 5400.0, uAgeS));
  vColor = c;
  vAlpha = mix(0.22, 1.0, lit);
}`;

export const pointsFragment = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>
varying vec3 vColor;
varying float vAlpha;
void main() {
  #include <logdepthbuf_fragment>
  vec2 c = gl_PointCoord - 0.5;
  float d = length(c) * 2.0;
  if (d > 1.0) discard;
  float core = 1.0 - smoothstep(0.0, 0.45, d);
  float halo = pow(1.0 - d, 2.2) * 0.55;
  float a = (core + halo) * vAlpha;
  gl_FragColor = vec4(vColor * a, a);
}`;

// ---------------------------------------------------------------- tracked-object markers

export const markerVertex = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
uniform float uSize;
uniform float uPixelRatio;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  #include <logdepthbuf_vertex>
  gl_PointSize = uSize * uPixelRatio;
}`;

export const markerFragment = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>
uniform vec3 uColor;
uniform float uPulse;
void main() {
  #include <logdepthbuf_fragment>
  float d = length(gl_PointCoord - 0.5) * 2.0;
  if (d > 1.0) discard;
  float dot_ = 1.0 - smoothstep(0.16, 0.26, d);
  float ring = smoothstep(0.62, 0.70, d) * (1.0 - smoothstep(0.80, 0.90, d));
  float glow = pow(max(1.0 - d, 0.0), 3.0) * 0.6;
  float a = max(max(dot_, ring * (0.75 + 0.25 * uPulse)), glow);
  gl_FragColor = vec4(uColor * a * 1.4, a);
}`;
