import * as THREE from 'three';

export function canvasTexture(w: number, h: number, draw: (g: CanvasRenderingContext2D, w: number, h: number) => void) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  draw(c.getContext('2d')!, w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

export function rng(seed: number) {
  let s = seed;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

function kraft(g: CanvasRenderingContext2D, w: number, h: number, seed: number) {
  g.fillStyle = '#B98B5B';
  g.fillRect(0, 0, w, h);
  const r = rng(seed);
  for (let k = 0; k < (w * h) / 18; k++) {
    g.fillStyle = r() < 0.5 ? 'rgba(92,60,28,.10)' : 'rgba(235,205,160,.10)';
    g.fillRect(r() * w, r() * h, 1 + r() * 3, 1);
  }
}

export const kraftSideTexture = () => canvasTexture(256, 128, (g, w, h) => kraft(g, w, h, 3));

/** Box top: kraft, tape, "this side up" arrows and printed dimensions. */
export function boxTopTexture(bx: number, bz: number, dimsLabel: string) {
  const W = 512, H = Math.round(Math.min(1400, Math.max(160, (512 * bz) / bx)));
  return canvasTexture(W, H, (g, w, h) => {
    kraft(g, w, h, 7);
    const tw = w * 0.17;
    g.fillStyle = 'rgba(214,176,124,.85)'; g.fillRect(w / 2 - tw / 2, 0, tw, h);
    g.fillStyle = 'rgba(255,255,255,.18)'; g.fillRect(w / 2 - tw / 2, 0, tw * 0.3, h);
    g.strokeStyle = 'rgba(110,74,38,.35)'; g.lineWidth = 2; g.strokeRect(w / 2 - tw / 2, -2, tw, h + 4);
    g.strokeStyle = 'rgba(80,50,22,.55)'; g.lineWidth = 3; g.strokeRect(10, 10, w - 20, h - 20);
    g.fillStyle = 'rgba(70,44,20,.75)';
    g.font = `600 ${Math.round(w * 0.04)}px ui-monospace, Menlo, monospace`;
    g.fillText(dimsLabel, 26, h - 30);
    g.save(); g.translate(w - 70, 70); g.strokeStyle = 'rgba(70,44,20,.7)'; g.lineWidth = 5;
    for (const dx of [-14, 14]) {
      g.beginPath(); g.moveTo(dx, 26); g.lineTo(dx, -22); g.moveTo(dx - 11, -10); g.lineTo(dx, -24); g.lineTo(dx + 11, -10); g.stroke();
    }
    g.restore();
  });
}

export function bubbleTexture(repX: number, repY: number, big: boolean) {
  const t = canvasTexture(128, 128, (g, w, h) => {
    g.fillStyle = 'rgba(210,232,255,0.20)'; g.fillRect(0, 0, w, h);
    const rad = big ? 27 : 24;
    for (const [x, y] of [[32, 32], [96, 32], [0, 96], [64, 96], [128, 96]]) {
      const gr = g.createRadialGradient(x - rad * 0.35, y - rad * 0.35, 1, x, y, rad);
      gr.addColorStop(0, 'rgba(255,255,255,0.95)'); gr.addColorStop(0.25, 'rgba(235,245,255,0.55)');
      gr.addColorStop(0.85, 'rgba(190,220,250,0.35)'); gr.addColorStop(1, 'rgba(150,190,230,0.75)');
      g.fillStyle = gr; g.beginPath(); g.arc(x, y, rad, 0, Math.PI * 2); g.fill();
    }
  });
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repX, repY);
  return t;
}

/** Generic shipping label stuck on the bag. */
export function shippingLabelTexture(dimsLabel: string) {
  return canvasTexture(300, 420, (g, w, h) => {
    g.fillStyle = '#FBFBF8'; g.fillRect(0, 0, w, h);
    g.strokeStyle = '#111'; g.lineWidth = 6; g.strokeRect(8, 8, w - 16, h - 16);
    g.fillStyle = '#111'; g.font = '700 26px system-ui, Arial, sans-serif'; g.fillText('PARCEL', 24, 50);
    g.fillStyle = '#E4520F'; g.fillRect(170, 26, 108, 34);
    g.fillStyle = '#fff'; g.font = '700 18px system-ui, Arial'; g.fillText('FRAGILE', 184, 50);
    g.fillStyle = '#C9CCD1';
    [90, 112, 134, 186, 208, 230].forEach((y, i) => g.fillRect(24, y, i % 3 === 2 ? 150 : 240, 10));
    g.fillStyle = '#111';
    const r = rng(11);
    let x = 24;
    while (x < 276) { const bw = 2 + Math.floor(r() * 5); g.fillRect(x, 280, bw, 90); x += bw + 2 + Math.floor(r() * 3); }
    g.font = '600 14px ui-monospace, Menlo, monospace'; g.fillText(dimsLabel, 24, 395);
  });
}
