// Propagates every object of every loaded layer with SGP4, off the main thread.
//
// Each reply carries positions and velocities at one instant; the GPU extrapolates them to
// the frame's time (second order, with two-body gravity), so motion stays smooth at any
// playback speed while the worker refreshes the states as fast as it can.

import type { SatRec } from 'satellite.js';
import type { ElementColumns } from '../api';
import { jdFromMs, satrecAt, stateAt } from './sgp';

export type WorkerIn =
  | { type: 'load'; layer: string; elements: ElementColumns; bornAtEpoch?: boolean }
  | { type: 'unload'; layer: string }
  | { type: 'hide'; layer: string; indices: number[]; afterMs: number | null }
  | { type: 'tick'; id: number; timeMs: number };

export interface LayerState {
  pos: Float32Array; // x, y, z, valid
  vel: Float32Array;
}

export type WorkerOut =
  | { type: 'loaded'; layer: string; count: number; failed: number }
  | { type: 'state'; id: number; timeMs: number; layers: Record<string, LayerState> };

interface Layer {
  sats: (SatRec | null)[];
  bornAtEpoch: boolean; // fragments do not exist before the collision
  hide: number[];
  hideAfterMs: number | null;
}

const layers = new Map<string, Layer>();
// Typed minimally so the file compiles under the DOM lib the rest of the app uses.
const scope = self as unknown as {
  onmessage: ((e: MessageEvent<WorkerIn>) => void) | null;
  postMessage(message: WorkerOut, transfer?: Transferable[]): void;
};

scope.onmessage = (e: MessageEvent<WorkerIn>) => {
  const m = e.data;
  if (m.type === 'load') {
    const n = m.elements.EPOCH.length;
    const sats: (SatRec | null)[] = new Array(n);
    let failed = 0;
    for (let i = 0; i < n; i++) {
      sats[i] = satrecAt(m.elements, i);
      if (!sats[i]) failed++;
    }
    layers.set(m.layer, { sats, bornAtEpoch: !!m.bornAtEpoch, hide: [], hideAfterMs: null });
    scope.postMessage({ type: 'loaded', layer: m.layer, count: n, failed });
  } else if (m.type === 'unload') {
    layers.delete(m.layer);
  } else if (m.type === 'hide') {
    const layer = layers.get(m.layer);
    if (layer) {
      layer.hide = m.indices;
      layer.hideAfterMs = m.afterMs;
    }
  } else if (m.type === 'tick') {
    const out: Record<string, LayerState> = {};
    const transfer: ArrayBuffer[] = [];
    const jd = jdFromMs(m.timeMs);
    for (const [name, layer] of layers) {
      const n = layer.sats.length;
      const pos = new Float32Array(4 * n);
      const vel = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) {
        const sat = layer.sats[i];
        if (!sat) continue;
        if (layer.bornAtEpoch && jd < sat.jdsatepoch) continue;
        if (stateAt(sat, m.timeMs, pos, vel, 4 * i, 3 * i)) pos[4 * i + 3] = 1;
      }
      if (layer.hideAfterMs !== null && m.timeMs >= layer.hideAfterMs) {
        for (const i of layer.hide) pos[4 * i + 3] = 0;
      }
      out[name] = { pos, vel };
      transfer.push(pos.buffer, vel.buffer);
    }
    scope.postMessage({ type: 'state', id: m.id, timeMs: m.timeMs, layers: out }, transfer);
  }
};
