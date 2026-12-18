'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type * as THREE from 'three';
import { fmt, fmt0 } from '@/lib/format';
import type { Status } from '@/lib/fit';
import { SimClient } from '@/sim/client';
import type { Frame, Topology } from '@/sim/protocol';
import { BOX_FLOOR, METRIC, type EngineConfig } from '@/sim/types';
import { StageRenderer, type ParcelSpec } from '@/three/StageRenderer';
import { poseOf, toParcel, type Vec } from '@/sim/pose';

export const BAG_COLORS: Record<string, string> = { grey: '#8F969F', white: '#EEF0F2', black: '#2A2C31', pink: '#EE97B5', blue: '#5B8DEF' };

interface Props {
  /** null: no saved size */
  engineCfg: Omit<EngineConfig, 'drop'> | null;
  parcel: ParcelSpec;
  status: Status | null;
  /** Parcel weight (contents, bubble wrap, bag), in g. */
  weight: number;
  /** Film thickness, in µm. */
  film: number;
}

type Grab =
  | { kind: 'bag'; plane: THREE.Plane; id: number; want: Vec }
  | { kind: 'box'; plane: THREE.Plane; anchor: Vec; target: Vec };

export function Stage({ engineCfg, parcel, status, weight, film }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const lblW = useRef<HTMLDivElement>(null);
  const lblL = useRef<HTMLDivElement>(null);
  const lblH = useRef<HTMLDivElement>(null);
  const lblR = useRef<HTMLDivElement>(null);
  const hudStretch = useRef<HTMLElement>(null);
  const hudPeak = useRef<HTMLElement>(null);
  const hudHand = useRef<HTMLDivElement>(null);
  const hudMark = useRef<HTMLElement>(null);
  const hudSeal = useRef<HTMLDivElement>(null);

  const rendererRef = useRef<StageRenderer | null>(null);
  const clientRef = useRef<SimClient | null>(null);
  const grabRef = useRef<Grab | null>(null);
  const orbitRef = useRef<{ x: number; y: number } | null>(null);
  const lastFrame = useRef<Frame | null>(null);

  const [show, setShow] = useState({ box: true, bubble: true, bag: true, xray: true, heat: true });
  const [color, setColor] = useState('grey');
  const [mode, setMode] = useState<'bag' | 'box'>('bag');
  const [wind, setWind] = useState(false);
  const [air, setAir] = useState(0);
  const [speed, setSpeed] = useState(0.4);
  const [ready, setReady] = useState(false);
  const [replay, setReplay] = useState(0);

  // values read by the animation loop without recreating it
  const live = useRef({ show, color, wind, air, speed, engineCfg, parcel, weight, film });
  live.current = { show, color, wind, air, speed, engineCfg, parcel, weight, film };

  const reducedMotion = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ----- renderer and simulation worker setup
  useEffect(() => {
    const canvas = canvasRef.current!, stage = stageRef.current!;
    const r = new StageRenderer(canvas);
    rendererRef.current = r;
    r.autoRotate = !reducedMotion;
    const applyGrid = () => r.setGridColor(getComputedStyle(document.documentElement).getPropertyValue('--grid').trim() || '#999');
    applyGrid();
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener('change', applyGrid);
    const mo = new MutationObserver(applyGrid);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const ro = new ResizeObserver(() => r.resize(stage.clientWidth, stage.clientHeight));
    ro.observe(stage);

    const onTopology = (t: Topology) => {
      const cfg = live.current.engineCfg;
      if (!cfg) return;
      r.setFlatSize(cfg.wb, cfg.lb);
      r.setTopology(t, live.current.parcel);
      setReady(false);
    };
    const onFrame = (f: Frame) => {
      lastFrame.current = f;
      const s = live.current;
      r.updateFrame(f.positions, f.strain, f.box, s.show.heat, s.engineCfg?.stretch ?? 0.08, BAG_COLORS[s.color]);
      const isReady = f.metrics[METRIC.ready] === 1;
      setReady((prev) => (prev === isReady ? prev : isReady));
    };
    clientRef.current = new SimClient(onTopology, onFrame);

    let raf = 0;
    // simulated time follows the clock, whatever the display refresh rate (60, 120 Hz…)
    let lastSent = performance.now();
    const loop = (now: number) => {
      const s = live.current, g = grabRef.current;
      const frameDt = Math.min(1 / 20, Math.max(0, (now - lastSent) / 1000));
      const sent = clientRef.current?.step({
        frameDt, speed: s.speed, wind: s.wind, air: s.air,
        grab: g?.kind === 'bag' ? { id: g.id, ...g.want } : null,
        box: g?.kind === 'box' ? { ax: g.anchor.x, ay: g.anchor.y, az: g.anchor.z, ...g.target, len: 0 } : null,
        load: { weight: s.weight, film: s.film },
      });
      if (sent) lastSent = now;
      const f = lastFrame.current;
      const ready = f ? f.metrics[METRIC.ready] === 1 : false;
      r.autoRotate = !reducedMotion && !orbitRef.current && !grabRef.current && r.autoRotate;
      r.render(ready && f ? { x: f.box[0], y: f.box[1] - BOX_FLOOR, z: f.box[2] } : null);
      updateOverlay();
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect(); mo.disconnect(); mq.removeEventListener('change', applyGrid);
      clientRef.current?.dispose(); clientRef.current = null;
      r.dispose(); rendererRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ----- (re)start the simulation when the config changes
  const firstRun = useRef(true);
  const lastSpan = useRef(0);
  const lastReplay = useRef(replay);
  useEffect(() => {
    const r = rendererRef.current, c = clientRef.current;
    if (!r || !c) return;
    if (!engineCfg) return;
    const drop = !reducedMotion && (firstRun.current || replay !== lastReplay.current);
    firstRun.current = false;
    lastReplay.current = replay;
    grabRef.current = null;
    lastFrame.current = null;
    r.setParcel(parcel);
    const span = Math.max(engineCfg.wb, engineCfg.lb + engineCfg.flap);
    r.setShadowSpan(span);
    if (Math.abs(span - lastSpan.current) > 0.5) {
      r.cam.rt = span * 1.55 + 14;
      if (!drop) r.cam.r = r.cam.rt;
      r.cam.tx = 0; r.cam.ty = 0; r.cam.tz = 0;
      lastSpan.current = span;
    }
    c.init({ ...engineCfg, drop });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engineCfg, replay]);

  useEffect(() => { rendererRef.current?.setVisibility(show); }, [show]);
  useEffect(() => { rendererRef.current?.setXray(show.xray); }, [show.xray]);

  // ----- dimension labels and indicators (direct DOM update every frame)
  const updateOverlay = useCallback(() => {
    const r = rendererRef.current, f = lastFrame.current, s = live.current;
    if (!r) return;
    const place = (el: HTMLElement | null, x: number, y: number, z: number) => {
      if (!el) return;
      const p = r.project(x, y, z);
      el.style.display = p.visible ? 'block' : 'none';
      el.style.left = `${p.x}px`; el.style.top = `${p.y}px`;
    };
    const b = r.bagBounds();
    if (b && s.engineCfg && s.show.bag) {
      lblW.current!.textContent = `${fmt(s.engineCfg.wb)} cm flat`;
      lblL.current!.textContent = `${fmt(s.engineCfg.lb)} cm flat`;
      place(lblW.current, (b.x0 + b.x1) / 2, b.y0 + 0.3, b.z0 - 3);
      place(lblL.current, b.x1 + 4, b.y0 + 0.3, (b.z0 + b.z1) / 2);
    } else {
      if (lblW.current) lblW.current.style.display = 'none';
      if (lblL.current) lblL.current.style.display = 'none';
    }
    if (f && lblH.current) {
      const p = s.parcel;
      lblH.current.textContent = `${fmt(p.hy * 2)} cm thick`;
      place(lblH.current, f.box[0] - p.hx - 4.5, f.box[1] + p.hy, f.box[2] + p.hz);
    }
    const g = grabRef.current;
    const at = g?.kind === 'bag' && f?.metrics[METRIC.torn] === 1 ? r.particle(g.id) : null;
    if (at) place(lblR.current, at.x, at.y + 2.5, at.z);
    else if (lblR.current) lblR.current.style.display = 'none';
    if (f && s.engineCfg) {
      const girth = f.metrics[METRIC.girth], peak = f.metrics[METRIC.peak], lim = s.engineCfg.stretch;
      // the film is held at its limit; past ~15% over, the parcel is forcing it there: it won't close
      const atLimit = girth > lim * 0.95;
      const over = girth > lim * 1.15 + 0.005;
      if (hudStretch.current) {
        hudStretch.current.textContent = `${fmt(girth * 100)}% / ${fmt(lim * 100)}%${over ? ' · over' : ''}`;
        hudStretch.current.style.color = over ? 'var(--bad)' : '';
      }
      if (hudPeak.current) hudPeak.current.textContent = `${fmt(peak * 100)}%`;
      if (hudHand.current) {
        const holding = grabRef.current?.kind === 'bag';
        hudHand.current.hidden = !holding;
        if (holding) hudHand.current.textContent = `Hand ${fmt(f.metrics[METRIC.force])} N · film holds ${fmt0(f.metrics[METRIC.capacity])} N`;
      }
      if (hudMark.current) hudMark.current.style.left = `${Math.min(1, lim ? girth / lim : 0) * 100}%`;
      if (hudSeal.current) {
        const t = f.metrics[METRIC.time];
        hudSeal.current.innerHTML = t < 1.2 ? 'Sealing…'
          : over ? '<span class="seal-ko">Won’t close</span> · film past its limit'
          : atLimit ? '<span class="seal-warn">Closed, squeezed</span> · film at its limit'
          : '<span class="seal-ok">Bag closed</span>';
      }
    }
  }, []);

  // ----- pointer: pull the bag, carry the parcel, orbit the camera
  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = rendererRef.current;
    if (!r) return;
    r.autoRotate = false;
    e.currentTarget.setPointerCapture(e.pointerId);
    const canCarry = lastFrame.current?.metrics[METRIC.ready] === 1;
    const hit = r.pick(e.clientX, e.clientY, mode === 'box' && !canCarry ? 'bag' : mode);
    if (hit?.kind === 'bag') {
      grabRef.current = { kind: 'bag', plane: hit.plane, id: hit.id, want: { x: hit.point.x, y: hit.point.y, z: hit.point.z } };
      return;
    }
    const cfg = live.current.engineCfg;
    if (hit?.kind === 'box' && lastFrame.current && cfg) {
      // the fingers hold the parcel where it was clicked: it hangs from that point
      const l = toParcel(poseOf(lastFrame.current, cfg), hit.point);
      const anchor = { x: Math.max(-cfg.hx, Math.min(cfg.hx, l.x)), y: Math.max(-cfg.hy, Math.min(cfg.hy, l.y)), z: Math.max(-cfg.hz, Math.min(cfg.hz, l.z)) };
      grabRef.current = { kind: 'box', plane: hit.plane, anchor, target: { x: hit.point.x, y: hit.point.y, z: hit.point.z } };
      return;
    }
    orbitRef.current = { x: e.clientX, y: e.clientY };
  };
  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = rendererRef.current, g = grabRef.current;
    if (!r) return;
    if (g) {
      const pt = r.intersectPlane(e.clientX, e.clientY, g.plane);
      if (!pt) return;
      if (g.kind === 'bag') g.want = { x: pt.x, y: Math.max(0.05, pt.y), z: pt.z };
      else g.target = { x: pt.x, y: Math.max(0.05, pt.y), z: pt.z };
      return;
    }
    const o = orbitRef.current;
    if (!o) return;
    r.cam.th -= (e.clientX - o.x) * 0.008;
    r.cam.ph = Math.min(1.48, Math.max(0.12, r.cam.ph - (e.clientY - o.y) * 0.006));
    orbitRef.current = { x: e.clientX, y: e.clientY };
  };
  const onPointerUp = () => { grabRef.current = null; orbitRef.current = null; };
  const onWheel = useCallback((e: WheelEvent) => {
    e.preventDefault();
    const r = rendererRef.current;
    if (r) r.cam.rt = Math.min(900, Math.max(20, r.cam.rt * (1 + e.deltaY * 0.0012)));
  }, []);
  useEffect(() => {
    const c = canvasRef.current!;
    c.addEventListener('wheel', onWheel, { passive: false });
    return () => c.removeEventListener('wheel', onWheel);
  }, [onWheel]);
  /** Default angle and zoom, centered on the parcel. */
  const resetView = () => {
    const r = rendererRef.current, f = lastFrame.current;
    if (!r) return;
    Object.assign(r.cam, { th: 0.72, ph: 1.0, rt: lastSpan.current * 1.55 + 14 });
    r.cam.tx = f ? f.box[0] : 0; r.cam.ty = f ? Math.max(0, f.box[1] - BOX_FLOOR) : 0; r.cam.tz = f ? f.box[2] : 0;
    r.autoRotate = !reducedMotion;
  };
  const zoom = (k: number) => { const r = rendererRef.current; if (r) r.cam.rt = Math.min(900, Math.max(20, r.cam.rt * k)); };

  const toggle = (k: keyof typeof show) => setShow((s) => ({ ...s, [k]: !s[k] }));

  return (
    <div className="viewer">
      <div className="stage" ref={stageRef}>
        <canvas
          ref={canvasRef}
          aria-label="3D simulation of the box packed in the bag"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
        />
        <div className="lbl" ref={lblW} />
        <div className="lbl" ref={lblL} />
        <div className="lbl" ref={lblH} />
        <div className="lbl bad" ref={lblR}>Rupture point</div>

        <div className="hud">
          {status === 'small' && <div className="warn-banner">Too small, even squeezed</div>}
          <div>
            Girth stretch <b ref={hudStretch}>0%</b>
            <div className="meter" aria-hidden="true"><i ref={hudMark} style={{ left: 0 }} /></div>
            <div className="hud-sub">Corner peak <b ref={hudPeak}>0%</b></div>
            <div className="hud-sub" ref={hudHand} hidden />
          </div>
          <div ref={hudSeal}>Sealing…</div>
        </div>

        <span className="gesture">Drag empty space to rotate · grab the bag or parcel · scroll to zoom</span>
        <div className="zoom">
          <button className="btn" type="button" aria-label="Zoom out" onClick={() => zoom(1.22)}>−</button>
          <button className="btn" type="button" aria-label="Zoom in" onClick={() => zoom(0.82)}>+</button>
          <button className="btn" type="button" onClick={resetView}>Reset view</button>
        </div>
      </div>

      <div className="tools">
        <div>
          <button className="btn primary" type="button" onClick={() => setReplay((n) => n + 1)}>Pack</button>
          <div className="seg" role="group" aria-label="What dragging grabs">
            <button type="button" aria-pressed={mode === 'bag'} onClick={() => setMode('bag')}>Pull bag</button>
            <button type="button" aria-pressed={mode === 'box'} onClick={() => setMode('box')}>Carry parcel</button>
          </div>
          <button className="btn" type="button" disabled={!ready} onClick={() => clientRef.current?.drop(40)}>Drop 40 cm</button>
          <button className="btn" type="button" onClick={() => clientRef.current?.shake()}>Shake</button>
          <button className="btn" type="button" aria-pressed={wind} onClick={() => setWind((w) => !w)}>Fan</button>
          <div className="swatches" role="group" aria-label="Bag color">
            {Object.entries(BAG_COLORS).map(([k, c]) => (
              <button key={k} type="button" className="sw" style={{ background: c }} title={k}
                aria-label={`${k} bag`} aria-pressed={color === k} onClick={() => setColor(k)} />
            ))}
          </div>
        </div>
        <div>
          {([['box', 'Box'], ['bubble', 'Bubble wrap'], ['bag', 'Bag'], ['xray', 'See-through'], ['heat', 'Strain map']] as const).map(([k, label]) => (
            <label className="tg" key={k}>
              <input type="checkbox" checked={show[k]} onChange={() => toggle(k)} />
              {label}
            </label>
          ))}
          <div className="air">
            <label htmlFor="air">Air inside</label>
            <input id="air" type="range" min={0} max={1} step={0.01} value={air} onChange={(e) => setAir(+e.target.value)} />
          </div>
          <div className="air">
            <label htmlFor="speed">Speed <b>×{fmt(speed)}</b></label>
            <input id="speed" type="range" min={0.2} max={1} step={0.05} value={speed} onChange={(e) => setSpeed(+e.target.value)} />
          </div>
        </div>
      </div>
    </div>
  );
}
