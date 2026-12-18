import { describe, expect, it } from 'vitest';
import { DEFAULT_FORMATS, DEFAULT_SETTINGS, computeFit } from './fit';

describe('computeFit', () => {
  const R = computeFit(DEFAULT_SETTINGS, DEFAULT_FORMATS);

  it('computes the minimum poly mailer with room to spare', () => {
    // 29.5 × 29.5 × 7 + 1 layer of 4 mm → 30.3 × 30.3 × 7.8; +1 cm of ease, +2 cm for closing
    expect(R.needW).toBeCloseTo(39.1, 5);
    expect(R.needL).toBeCloseTo(41.1, 5);
  });

  it('recommends the smallest poly mailer that fits with room to spare', () => {
    expect(R.rec?.bw).toBe(40);
    expect(R.rec?.bl).toBe(52.5);
  });

  it('accepts the 35 × 45 when squeezed (stretch ≈ 7.5%)', () => {
    const f = R.fits.find((x) => x.bw === 35 && x.bl === 45)!;
    expect(f.status).toBe('force');
    expect(f.stretch).toBeGreaterThan(0.07);
    expect(f.stretch).toBeLessThan(0.08);
    expect(R.recForce?.bw).toBe(35);
  });

  it('rejects the 35 × 45 if the film cannot stretch', () => {
    const r = computeFit({ ...DEFAULT_SETTINGS, stretch: 5 }, DEFAULT_FORMATS);
    expect(r.fits.find((x) => x.bw === 35)!.status).toBe('small');
  });

  it('rotates the box if that is the only orientation that fits', () => {
    const r = computeFit({ ...DEFAULT_SETTINGS, L: 40, W: 10, H: 3, layers: 0 }, [[50, 20]]);
    expect(r.fits[0].ok).toBe(true);
    expect(r.fits[0].rot).toBe(true);
  });
});
