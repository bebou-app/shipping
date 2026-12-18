'use client';

import { useEffect, useMemo, useState } from 'react';
import {
  BUBBLE_TYPES, DEFAULT_FORMATS, DEFAULT_SETTINGS, PRESETS, STATUS_LABEL,
  bagWeight, computeFit, simDims, type Format, type FormatFit, type Settings,
} from '@/lib/fit';
import { fmt, fmt0, pct } from '@/lib/format';
import { Stage } from './Stage';

const STORAGE_KEY = 'pochette-formats';

function NumField({ id, value, unit, min, max, step, onChange, label }: {
  id: string; value: number; unit: string; min?: number; max?: number; step?: number; label?: string; onChange: (v: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => { if (parseFloat(text) !== value) setText(String(value)); }, [value]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="num">
      <input id={id} type="number" inputMode="decimal" min={min} max={max} step={step} value={text} aria-label={label}
        onChange={(e) => { setText(e.target.value); const v = parseFloat(e.target.value); if (Number.isFinite(v) && v >= 0) onChange(v); }} />
      <span>{unit}</span>
    </div>
  );
}

function SliderRow({ id, label, value, min, max, step, unit, onChange }: {
  id: string; label: string; value: number; min: number; max: number; step: number; unit: string; onChange: (v: number) => void;
}) {
  return (
    <div className="dim">
      <label htmlFor={id}>{label}</label>
      <input type="range" min={min} max={max} step={step} value={value} aria-label={label} onChange={(e) => onChange(+e.target.value)} />
      <NumField id={id} value={value} unit={unit} min={0} step={step} onChange={onChange} />
    </div>
  );
}

export function ShippingCalculator() {
  const [S, setS] = useState<Settings>(DEFAULT_SETTINGS);
  const [formats, setFormats] = useState<Format[]>(DEFAULT_FORMATS);
  const [sel, setSel] = useState<number | null>(null); // null = automatic recommendation
  const [copied, setCopied] = useState<string | null>(null);

  useEffect(() => {
    try {
      const f = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null');
      if (Array.isArray(f) && f.length) setFormats(f);
    } catch { /* storage unavailable: default formats */ }
  }, []);
  const saveFormats = (f: Format[]) => {
    setFormats(f);
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(f)); } catch { /* ignored */ }
  };
  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setS((s) => ({ ...s, [k]: v }));

  const R = useMemo(() => computeFit(S, formats), [S, formats]);
  const auto = sel === null || !R.fits[sel];
  const current: FormatFit | null = auto
    ? R.rec ?? R.recForce ?? [...R.fits].sort((a, b) => b.area - a.area)[0] ?? null
    : R.fits[sel!];

  // simulation config (recreated only when it really changes)
  const sim = useMemo(() => {
    if (!current) return null;
    const d = simDims(S, R, current);
    return {
      engineCfg: { wb: current.bw, lb: current.bl, flap: S.flap, hx: d.hx, hy: d.hy, hz: d.hz, ix: d.ix, iy: d.iy, iz: d.iz, stretch: S.stretch / 100 },
      parcel: { box: d.box, hx: d.hx, hy: d.hy, hz: d.hz, layers: S.layers, bigBubbles: S.t > 5, dimsLabel: `${fmt(R.l)} × ${fmt(R.w)} × ${fmt(R.h)} cm` },
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current?.bw, current?.bl, current?.rot3, S.flap, S.stretch, S.squash, S.layers, S.t, R.l, R.w, R.h]);

  // short debounce so the simulation doesn't restart on every slider step
  const [simDebounced, setSimDebounced] = useState(sim);
  useEffect(() => { const t = setTimeout(() => setSimDebounced(sim), 180); return () => clearTimeout(t); }, [sim]);

  const wrapped = S.layers > 0;
  const total = S.weight + R.bubbleArea * S.gsm + (current ? bagWeight(current.bw, current.bl, S) : 0);

  const pick = (f: FormatFit) => setSel(R.rec && R.rec.i === f.i ? null : f.i);
  const copySummary = async () => {
    const txt = `Box ${fmt(R.l)}×${fmt(R.w)}×${fmt(R.h)} cm`
      + (wrapped ? ` + ${S.layers} layer${S.layers > 1 ? 's' : ''} of ${fmt(S.t)} mm bubble wrap → ${fmt(R.l2)}×${fmt(R.w2)}×${fmt(R.h2)} cm` : '')
      + `. Bag ${current ? `${fmt(current.bw)}×${fmt(current.bl)} cm (${STATUS_LABEL[current.status].toLowerCase()})` : 'custom'}`
      + `, minimum with room ${fmt(R.needW)}×${fmt(R.needL)} cm. Weight ≈ ${fmt0(total)} g.`;
    try { await navigator.clipboard.writeText(txt); setCopied('Copied'); }
    catch { setCopied('Browser blocked copying'); }
    setTimeout(() => setCopied(null), 1800);
  };

  const [addW, setAddW] = useState(''); const [addL, setAddL] = useState('');
  const k = 44 / Math.max(...formats.flat(), R.needL, R.needW);

  return (
    <main className="app">
      <aside className="controls" aria-label="Settings">
        <section>
          <h2>Box</h2>
          <div className="chips">
            {PRESETS.map((p) => (
              <button key={p.name} type="button" className="btn"
                onClick={() => setS((s) => ({ ...s, L: p.dims[0], W: p.dims[1], H: p.dims[2] }))}>
                {p.name} · {p.dims.map(fmt).join('×')}
              </button>
            ))}
          </div>
          <SliderRow id="nL" label="Length" value={S.L} min={5} max={80} step={0.5} unit="cm" onChange={(v) => v > 0 && set('L', v)} />
          <SliderRow id="nW" label="Width" value={S.W} min={5} max={80} step={0.5} unit="cm" onChange={(v) => v > 0 && set('W', v)} />
          <SliderRow id="nH" label="Height" value={S.H} min={1} max={30} step={0.5} unit="cm" onChange={(v) => v > 0 && set('H', v)} />
          <div className="row"><label htmlFor="nWeight">Contents weight</label><NumField id="nWeight" value={S.weight} unit="g" step={50} onChange={(v) => set('weight', v)} /></div>
        </section>

        <section>
          <h2>Bubble wrap</h2>
          <div className="seg" role="group" aria-label="Bubble wrap type">
            {BUBBLE_TYPES.map((b) => (
              <button key={b.t} type="button" aria-pressed={S.t === b.t && S.layers > 0}
                onClick={() => setS((s) => ({ ...s, t: b.t, gsm: b.gsm, layers: s.layers || 1 }))}>
                {b.label}<small>{b.t} mm</small>
              </button>
            ))}
          </div>
          <div className="row"><label htmlFor="nT">Layer thickness</label>
            <NumField id="nT" value={S.t} unit="mm" step={0.5} onChange={(v) => v > 0 && setS((s) => ({ ...s, t: v, layers: s.layers || 1 }))} /></div>
          <div className="row"><span className="row-label">Layers</span>
            <div className="seg seg-layers" role="group" aria-label="Layers">
              {[0, 1, 2, 3].map((n) => (
                <button key={n} type="button" aria-pressed={S.layers === n} onClick={() => set('layers', n)}>{n === 0 ? 'None' : n}</button>
              ))}
            </div>
          </div>
        </section>

        <section>
          <h2>Give when squeezed</h2>
          <SliderRow id="nStretch" label="Film stretch" value={S.stretch} min={0} max={20} step={0.5} unit="%" onChange={(v) => set('stretch', v)} />
          <SliderRow id="nSquash" label="Bubble squash" value={S.squash} min={0} max={70} step={5} unit="%" onChange={(v) => set('squash', Math.min(90, v))} />
          <p className="hint">Polyethylene stretches a few percent without tearing; past about 10–15% it turns white and the seams weaken. When squeezed, the calculation drops the ease, cuts the seal margin to 1 cm and compresses the bubble wrap.</p>
        </section>

        <details>
          <summary>Advanced</summary>
          <div className="adv">
            <div className="row"><label htmlFor="nEase">Ease (clearance)</label><NumField id="nEase" value={S.ease} unit="cm" step={0.5} onChange={(v) => set('ease', v)} /></div>
            <div className="row"><label htmlFor="nClosure">Seal margin</label><NumField id="nClosure" value={S.closure} unit="cm" step={0.5} onChange={(v) => set('closure', v)} /></div>
            <div className="row"><label htmlFor="nFlap">Adhesive flap</label><NumField id="nFlap" value={S.flap} unit="cm" step={0.5} onChange={(v) => set('flap', v)} /></div>
            <div className="row"><label htmlFor="nFilm">Film thickness</label><NumField id="nFilm" value={S.film} unit="µm" step={5} onChange={(v) => set('film', v)} /></div>
            <div className="row"><label htmlFor="nGsm">Bubble wrap weight</label><NumField id="nGsm" value={S.gsm} unit="g/m²" step={5} onChange={(v) => set('gsm', v)} /></div>
            <p className="hint">With room: bag width ≥ width + height + ease, bag length ≥ length + height + ease + seal margin. Sizes exclude the flap.</p>
          </div>
        </details>
      </aside>

      <section className="stage-col">
        {simDebounced && <Stage engineCfg={simDebounced.engineCfg} parcel={simDebounced.parcel} status={current?.status ?? null} weight={total} film={S.film} />}

        <div className="results">
          <div className="ticket">
            {current ? (
              <>
                <div className="ticket-head">
                  <h2>
                    {!auto ? 'Selected bag' : current.ok ? 'Recommended bag' : current.status === 'force' ? 'Fits only when squeezed' : 'No size fits'}
                  </h2>
                  <span className={`status ${current.status}`}>{STATUS_LABEL[current.status]}</span>
                </div>
                <div className="size">{fmt(current.bw)} × {fmt(current.bl)} <small>cm</small></div>
                <p className="hint">
                  {current.ok
                    ? <>Width × length, without flap. {fmt(current.sW)} cm to spare in width and {fmt(current.sL)} cm in length, ease included{current.rot ? '; box turned the other way' : ''}.</>
                    : current.status === 'force'
                      ? <>With room it would need {fmt(R.needW)} × {fmt(R.needL)} cm. With the bubble wrap squashed, the film stretches about {pct(current.stretch)} (limit: {fmt(S.stretch)}%).</>
                      : <>The film would have to stretch about {pct(current.stretch)}, past the {fmt(S.stretch)}% limit. Minimum with room: {fmt(R.needW)} × {fmt(R.needL)} cm.</>}
                </p>
                {R.recForce && R.recForce.status === 'force' && R.recForce.area < current.area && (
                  <div className="force-line">
                    <span>Smallest when squeezed: <b>{fmt(R.recForce.bw)} × {fmt(R.recForce.bl)} cm</b>, stretch ≈ {pct(R.recForce.stretch)}</span>
                    <button className="btn" type="button" onClick={() => setSel(R.recForce!.i)}>Simulate</button>
                  </div>
                )}
              </>
            ) : (
              <>
                <div className="ticket-head"><h2>No saved sizes</h2></div>
                <div className="size">{fmt(R.needW)} × {fmt(R.needL)} <small>cm</small></div>
                <p className="hint">Minimum custom size, without flap.</p>
              </>
            )}
            <dl className="specs">
              <dt>Box</dt><dd>{fmt(R.l)} × {fmt(R.w)} × {fmt(R.h)} cm</dd>
              <dt>With bubble wrap</dt><dd>{wrapped ? `${fmt(R.l2)} × ${fmt(R.w2)} × ${fmt(R.h2)} cm` : <em>none</em>}</dd>
              <dt>Smallest bag with room</dt><dd>{fmt(R.needW)} × {fmt(R.needL)} cm</dd>
              <dt>Smallest bag squeezed</dt><dd>{fmt(R.needWt / (1 + S.stretch / 100))} × {fmt(R.needLt / (1 + S.stretch / 100))} cm</dd>
              <dt>Bubble wrap to cut</dt><dd>{wrapped ? <>{fmt0(R.sheetW)} × {fmt0(R.sheetL)} cm <em>({fmt(R.bubbleArea)} m²)</em></> : <em>none</em>}</dd>
              <dt>Parcel weight</dt><dd>≈ {fmt0(total)} g</dd>
            </dl>
            <div className="ticket-actions">
              {!auto && <button className="btn" type="button" onClick={() => setSel(null)}>Back to recommendation</button>}
              <button className="btn" type="button" onClick={copySummary}>{copied ?? 'Copy summary'}</button>
            </div>
          </div>

          <div className="formats">
            <div className="formats-head">
              <h2>Bag sizes</h2>
              <button className="btn" type="button" onClick={() => { saveFormats(DEFAULT_FORMATS); setSel(null); }}>Reset</button>
            </div>
            <p className="hint">Width × length, without flap. Click a size to simulate it.</p>
            <ul className="flist">
              {R.fits.map((f) => {
                const cw = (f.rot3 ? R.l2 : R.w2) * k, cl = (f.rot3 ? R.w2 : R.l2) * k, bw = f.bw * k, bl = f.bl * k;
                const col = f.ok ? 'var(--ok)' : f.status === 'force' ? 'var(--accent)' : 'var(--bad)';
                return (
                  <li key={`${f.bw}x${f.bl}-${f.i}`}>
                    <div className="frow" role="button" tabIndex={0} aria-pressed={current?.i === f.i}
                      onClick={() => pick(f)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(f); } }}>
                      <svg width="62" height="48" viewBox="0 0 62 48" aria-hidden="true">
                        <rect x={31 - bw / 2} y={24 - bl / 2} width={bw} height={bl} rx="1.5" fill="none" stroke="var(--muted)" strokeWidth="1.2" />
                        <rect x={31 - cw / 2} y={24 - cl / 2} width={cw} height={cl} rx="1" fill={col} fillOpacity=".28" stroke={col} strokeWidth="1" />
                      </svg>
                      <span className="fname">{fmt(f.bw)} × {fmt(f.bl)}
                        <small>{f.ok ? `+${fmt(f.sW)} / +${fmt(f.sL)} cm` : `stretch ≈ ${pct(f.stretch)}`}{R.rec?.i === f.i && <> · <span className="rec">recommended</span></>}</small>
                      </span>
                      <span className={`status ${f.status}`}>{STATUS_LABEL[f.status]}</span>
                      <button className="del" type="button" aria-label={`Remove size ${fmt(f.bw)} × ${fmt(f.bl)}`}
                        onClick={(e) => { e.stopPropagation(); saveFormats(formats.filter((_, j) => j !== f.i)); setSel(null); }}>×</button>
                    </div>
                  </li>
                );
              })}
            </ul>
            <form className="addf" onSubmit={(e) => {
              e.preventDefault();
              const a = parseFloat(addW), b = parseFloat(addL);
              if (!(a > 0 && b > 0)) return;
              saveFormats([...formats, [a, b] as Format].sort((x, y) => x[0] * x[1] - y[0] * y[1]));
              setAddW(''); setAddL('');
            }}>
              <div className="num"><input type="number" min={5} max={200} step={0.5} placeholder="width" aria-label="New size width" value={addW} onChange={(e) => setAddW(e.target.value)} /><span>cm</span></div>
              <span>×</span>
              <div className="num"><input type="number" min={5} max={200} step={0.5} placeholder="length" aria-label="New size length" value={addL} onChange={(e) => setAddL(e.target.value)} /><span>cm</span></div>
              <button className="btn" type="submit">Add</button>
            </form>
          </div>
        </div>
      </section>
    </main>
  );
}
