/**
 * Bag sizing: which poly mailer fits which box.
 *
 * With room: width ≥ w + h + ease; length ≥ l + h + ease + seal margin.
 * Squeezed: bubble wrap compressed, no ease, seal margin cut to 1 cm,
 * and the film may stretch up to the set limit.
 */

export type Format = [width: number, length: number];
export type Status = 'ideal' | 'snug' | 'big' | 'force' | 'small';

export interface Settings {
  L: number; W: number; H: number;
  /** thickness of one bubble wrap layer, in mm */
  t: number;
  /** bubble wrap weight, g/m² */
  gsm: number;
  layers: number;
  ease: number;
  closure: number;
  flap: number;
  /** film thickness, in µm */
  film: number;
  /** contents weight, in g */
  weight: number;
  /** maximum film stretch, in % */
  stretch: number;
  /** bubble wrap compression, in % */
  squash: number;
}

export interface FormatFit {
  i: number;
  bw: number;
  bl: number;
  area: number;
  rot: boolean;
  sW: number;
  sL: number;
  ok: boolean;
  status: Status;
  /** stretch needed when squeezed (fraction) */
  stretch: number;
  /** orientation used for the simulation */
  rot3: boolean;
}

export interface FitResult {
  l: number; w: number; h: number;
  l2: number; w2: number; h2: number;
  needW: number; needL: number;
  needWt: number; needLt: number;
  fits: FormatFit[];
  rec: FormatFit | null;
  recForce: FormatFit | null;
  sheetW: number; sheetL: number; bubbleArea: number;
}

export const DEFAULT_FORMATS: Format[] = [[17.5, 25], [25, 35], [32.5, 42.5], [35, 45], [40, 52.5], [42.5, 55], [50, 60], [60, 70]];

export const PRESETS: { name: string; dims: [number, number, number] }[] = [
  { name: 'Flat square', dims: [29.5, 29.5, 7] },
  { name: 'Large', dims: [40, 30, 10] },
  { name: 'Medium', dims: [25, 25, 7] },
  { name: 'Small', dims: [20, 13, 5] },
  { name: 'Mini', dims: [12, 9, 3] },
];

export const BUBBLE_TYPES = [
  { label: 'Small', t: 3, gsm: 35 },
  { label: 'Standard', t: 4, gsm: 45 },
  { label: 'Large', t: 9, gsm: 80 },
];

export const DEFAULT_SETTINGS: Settings = {
  L: 29.5, W: 29.5, H: 7, t: 4, gsm: 45, layers: 1, ease: 1, closure: 2, flap: 4, film: 60, weight: 1200, stretch: 8, squash: 30,
};

export const STATUS_LABEL: Record<Status, string> = {
  ideal: 'Ideal', snug: 'Snug', big: 'Too big', small: 'Too small', force: 'Squeezed',
};

export function computeFit(S: Settings, formats: Format[]): FitResult {
  const [l, w, h] = [S.L, S.W, S.H].map(Number).sort((a, b) => b - a);
  const add = (2 * S.layers * S.t) / 10;
  const addT = add * (1 - S.squash / 100);
  const l2 = l + add, w2 = w + add, h2 = h + add;
  const lt = l + addT, wt = w + addT, ht = h + addT;
  const needW = w2 + h2 + S.ease, needL = l2 + h2 + S.ease + S.closure;
  const needWt = wt + ht, needLt = lt + ht + 1;
  const emax = S.stretch / 100;

  const fits = formats.map(([bw, bl], i): FormatFit => {
    const o1 = { rot: false, sW: bw - needW, sL: bl - needL };
    const o2 = { rot: true, sW: bw - (l2 + h2 + S.ease), sL: bl - (w2 + h2 + S.ease + S.closure) };
    const ok1 = o1.sW >= 0 && o1.sL >= 0, ok2 = o2.sW >= 0 && o2.sL >= 0;
    let o;
    if (ok1 && ok2) o = Math.max(o1.sW, o1.sL) <= Math.max(o2.sW, o2.sL) ? o1 : o2;
    else if (ok1) o = o1;
    else if (ok2) o = o2;
    else o = Math.min(o1.sW, o1.sL) >= Math.min(o2.sW, o2.sL) ? o1 : o2;
    const ok = o.sW >= 0 && o.sL >= 0;
    const st1 = Math.max(needWt / bw, needLt / bl) - 1;
    const st2 = Math.max((lt + ht) / bw, (wt + ht + 1) / bl) - 1;
    const stretch = Math.min(st1, st2), frot = st2 < st1;
    let status: Status;
    if (ok) status = Math.max(o.sW, o.sL) > 15 ? 'big' : Math.min(o.sW, o.sL) < 2 ? 'snug' : 'ideal';
    else status = stretch <= emax ? 'force' : 'small';
    return { i, bw, bl, area: bw * bl, ...o, ok, status, stretch: Math.max(0, stretch), rot3: ok ? o.rot : frot };
  });

  const byArea = (a: FormatFit, b: FormatFit) => a.area - b.area;
  const rec = fits.filter((f) => f.ok).sort(byArea)[0] ?? null;
  const recForce = fits.filter((f) => f.status !== 'small').sort(byArea)[0] ?? null;
  const sheetW = S.layers ? l + 1.5 * h : 0;
  const sheetL = S.layers ? S.layers * 2 * (w + h) + 5 : 0;
  return { l, w, h, l2, w2, h2, needW, needL, needWt, needLt, fits, rec, recForce, sheetW, sheetL, bubbleArea: (sheetW * sheetL) / 1e4 };
}

/** Weight of a low-density polyethylene bag (0.92 g/cm³), two sides + flap. */
export const bagWeight = (bw: number, bl: number, S: Settings) => ((2 * bw * (bl + S.flap)) / 1e4) * S.film * 1e-6 * 920 * 1000;

/** Parcel dimensions for the simulation, in the orientation chosen for the format. */
export function simDims(S: Settings, R: FitResult, f: FormatFit) {
  const add = (2 * S.layers * S.t) / 10, comp = 1 - S.squash / 100;
  const bx = f.rot3 ? R.l : R.w, bz = f.rot3 ? R.w : R.l, bh = R.h;
  return {
    box: { x: bx, y: bh, z: bz },
    hx: (bx + add) / 2, hy: (bh + add) / 2, hz: (bz + add) / 2,
    ix: bx / 2 + (add * comp) / 2, iy: bh / 2 + (add * comp) / 2, iz: bz / 2 + (add * comp) / 2,
  };
}
