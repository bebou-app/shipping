const nf1 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });
const nf0 = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

/** At most 1 decimal: 52.5 */
export const fmt = (v: number) => nf1.format(Math.round(v * 10) / 10);
/** Integer: 1,239 */
export const fmt0 = (v: number) => nf0.format(Math.round(v));
/** Fraction → percentage: 0.075 → "7.5%" */
export const pct = (v: number) => `${fmt(v * 100)}%`;
