import * as THREE from 'three';
import type { Topology } from '../sim/protocol';
import { boxTopTexture, bubbleTexture, kraftSideTexture, shippingLabelTexture } from './textures';

export interface ParcelSpec {
  box: { x: number; y: number; z: number };
  hx: number; hy: number; hz: number;
  layers: number;
  bigBubbles: boolean;
  dimsLabel: string;
}

export type Pick =
  | { kind: 'bag'; id: number; point: THREE.Vector3; plane: THREE.Plane }
  | { kind: 'box'; point: THREE.Vector3; plane: THREE.Plane };

const HOT1 = new THREE.Color('#F2C14E');
const HOT2 = new THREE.Color('#E3402B');

function disposeGroup(g: THREE.Object3D) {
  g.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.geometry) m.geometry.dispose();
    const mats = m.material ? (Array.isArray(m.material) ? m.material : [m.material]) : [];
    mats.forEach((mat) => { const mm = mat as THREE.MeshStandardMaterial; mm.map?.dispose(); mm.dispose(); });
  });
  while (g.children.length) g.remove(g.children[0]);
}

/** Three.js scene: ground, parcel, poly mailer (mesh updated every frame by the simulation thread). */
export class StageRenderer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(32, 1, 1, 3000);
  private sun: THREE.DirectionalLight;
  private grid: THREE.GridHelper | null = null;
  private parcel = new THREE.Group();
  private gBox = new THREE.Group();
  private gBubble = new THREE.Group();
  private proxy: THREE.Mesh | null = null;
  private bag = new THREE.Group();
  private topMesh: THREE.Mesh | null = null;
  private botMesh: THREE.Mesh | null = null;
  private labelMesh: THREE.Mesh | null = null;
  private seam: THREE.LineLoop | null = null;
  private bagMat: THREE.MeshPhysicalMaterial;
  private topo: Topology | null = null;
  private positions: Float32Array | null = null;
  private ray = new THREE.Raycaster();
  private ndc = new THREE.Vector2();
  private baseCol = new THREE.Color();
  private tmpCol = new THREE.Color();
  private halfY = 4;
  readonly cam = { th: 0.72, ph: 1.0, r: 100, rt: 100, tx: 0, ty: 0, tz: 0 };
  autoRotate = true;

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a96a6, 2.1));
    this.sun = new THREE.DirectionalLight(0xffffff, 2.4);
    this.sun.position.set(45, 90, 35);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0008;
    this.scene.add(this.sun);
    const rim = new THREE.DirectionalLight(0xffe2cc, 0.9);
    rim.position.set(-60, 40, -50);
    this.scene.add(rim);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), new THREE.ShadowMaterial({ opacity: 0.18 }));
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.scene.add(ground);
    this.parcel.add(this.gBox, this.gBubble);
    this.scene.add(this.parcel, this.bag);
    this.bagMat = new THREE.MeshPhysicalMaterial({
      vertexColors: true, color: 0xffffff, roughness: 0.42, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.3, side: THREE.DoubleSide,
    });
    this.setXray(true);
  }

  setGridColor(color: string) {
    if (this.grid) { this.scene.remove(this.grid); this.grid.geometry.dispose(); (this.grid.material as THREE.Material).dispose(); }
    this.grid = new THREE.GridHelper(300, 30, color, color);
    const m = this.grid.material as THREE.LineBasicMaterial;
    m.transparent = true; m.opacity = 0.35;
    this.grid.position.y = 0.005;
    this.scene.add(this.grid);
  }

  setParcel(p: ParcelSpec) {
    disposeGroup(this.gBox); disposeGroup(this.gBubble);
    if (this.proxy) { this.parcel.remove(this.proxy); this.proxy.geometry.dispose(); (this.proxy.material as THREE.Material).dispose(); }
    this.halfY = p.hy;
    const side = new THREE.MeshStandardMaterial({ map: kraftSideTexture(), roughness: 0.85 });
    const top = new THREE.MeshStandardMaterial({ map: boxTopTexture(p.box.x, p.box.z, p.dimsLabel), roughness: 0.8 });
    const box = new THREE.Mesh(new THREE.BoxGeometry(p.box.x, p.box.y, p.box.z), [side, side, top, side, side, side]);
    box.castShadow = true;
    this.gBox.add(box);
    if (p.layers > 0) {
      const wx = p.hx * 2, wh = p.hy * 2, wz = p.hz * 2, tile = p.bigBubbles ? 5 : 2.2;
      const mk = (u: number, v: number) => new THREE.MeshStandardMaterial({
        map: bubbleTexture(u / tile, v / tile, p.bigBubbles), transparent: true, depthWrite: false, roughness: 0.12, opacity: 0.95,
      });
      const bub = new THREE.Mesh(new THREE.BoxGeometry(wx, wh, wz), [mk(wz, wh), mk(wz, wh), mk(wx, wz), mk(wx, wz), mk(wx, wh), mk(wx, wh)]);
      bub.renderOrder = 1;
      this.gBubble.add(bub);
    }
    this.proxy = new THREE.Mesh(new THREE.BoxGeometry(p.hx * 2 + 0.8, p.hy * 2 + 0.8, p.hz * 2 + 0.8), new THREE.MeshBasicMaterial({ visible: false }));
    this.parcel.add(this.proxy);
    this.labelTexture = shippingLabelTexture(p.dimsLabel);
  }
  private labelTexture: THREE.Texture | null = null;

  setTopology(t: Topology, parcel: ParcelSpec) {
    disposeGroup(this.bag);
    this.topo = t;
    this.positions = null;
    const N = t.cols, M = t.rows, F = t.flapRows;
    const makeMesh = (idx: Int32Array, rows: number, flip: boolean) => {
      const g = new THREE.BufferGeometry(), cnt = N * rows;
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(cnt * 3), 3));
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(cnt * 3), 3));
      const ix: number[] = [];
      for (let j = 0; j < rows - 1; j++) for (let i = 0; i < N - 1; i++) {
        const a = j * N + i, b = a + 1, c = a + N, d = c + 1;
        if (!flip) ix.push(a, c, b, b, c, d); else ix.push(a, b, c, b, d, c);
      }
      g.setIndex(ix);
      g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e4);
      const m = new THREE.Mesh(g, this.bagMat);
      m.castShadow = true;
      m.renderOrder = 2;
      m.userData.idx = idx;
      return m;
    };
    this.topMesh = makeMesh(t.top, M + F, false);
    this.botMesh = makeMesh(t.bottom, M, true);
    this.bag.add(this.topMesh, this.botMesh);

    // shipping label: a piece of the top mesh, centered on the parcel
    const sp = { sx: this.flatW / (N - 1), sz: this.flatL / (M - 1) };
    const lw = Math.min(10, parcel.hx * 1.1), lh = Math.min(lw * 1.4, parcel.hz * 1.2);
    const ni = Math.max(2, Math.round(lw / sp.sx)), nj = Math.max(2, Math.round(lh / sp.sz));
    const i0 = Math.max(1, Math.round((N - 1) / 2 - ni / 2 + 1));
    const j0 = Math.min(M - 1 - nj, Math.max(1, Math.round((M - 1) / 2) - Math.round(nj / 2)));
    const lv: number[] = [], luv: number[] = [], lix: number[] = [];
    for (let j = 0; j <= nj; j++) for (let i = 0; i <= ni; i++) { lv.push((j0 + j) * N + i0 + i); luv.push(i / ni, 1 - j / nj); }
    for (let j = 0; j < nj; j++) for (let i = 0; i < ni; i++) {
      const a = j * (ni + 1) + i, b = a + 1, c = a + ni + 1, d = c + 1;
      lix.push(a, c, b, b, c, d);
    }
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(lv.length * 3), 3));
    lg.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(luv), 2));
    lg.setIndex(lix);
    this.labelMesh = new THREE.Mesh(lg, new THREE.MeshStandardMaterial({ map: this.labelTexture, roughness: 0.8, side: THREE.DoubleSide }));
    this.labelMesh.userData.v = lv;
    this.labelMesh.renderOrder = 3;
    this.bag.add(this.labelMesh);

    // welds
    const per: number[] = [];
    for (let i = 0; i < N; i++) per.push(i);
    for (let j = 1; j < M; j++) per.push(j * N + N - 1);
    for (let i = N - 2; i >= 0; i--) per.push((M - 1) * N + i);
    for (let j = M - 2; j > 0; j--) per.push(j * N);
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(per.length * 3), 3));
    this.seam = new THREE.LineLoop(sg, new THREE.LineBasicMaterial({ color: 0x50565e, transparent: true, opacity: 0.6 }));
    this.seam.userData.v = per;
    this.bag.add(this.seam);
  }

  private flatW = 40;
  private flatL = 52.5;
  /** Flat dimensions of the poly mailer (to size the label). Call before setTopology. */
  setFlatSize(w: number, l: number) { this.flatW = w; this.flatL = l; }

  setXray(on: boolean) {
    const m = this.bagMat;
    m.transparent = on; m.opacity = on ? 0.5 : 1; m.depthWrite = !on; m.needsUpdate = true;
  }
  setVisibility(v: { box: boolean; bubble: boolean; bag: boolean }) {
    this.gBox.visible = v.box; this.gBubble.visible = v.bubble; this.bag.visible = v.bag;
  }
  get bagVisible() { return this.bag.visible; }

  setShadowSpan(span: number) {
    const sc = this.sun.shadow.camera;
    sc.left = sc.bottom = -span * 1.3; sc.right = sc.top = span * 1.3; sc.near = 1; sc.far = 400;
    sc.updateProjectionMatrix();
  }

  /** Applies one simulation frame. */
  updateFrame(positions: Float32Array | undefined, strain: Float32Array | undefined, box: Float32Array, heat: boolean, stretchLimit: number, bagColor: string) {
    this.parcel.position.set(box[0], box[1] + this.halfY, box[2]);
    if (box.length >= 10) this.parcel.quaternion.set(box[6], box[7], box[8], box[9]);
    if (!this.topo || !this.topMesh || !this.botMesh) return;
    if (positions) this.positions = positions;
    const p = this.positions;
    if (!p) return;
    this.baseCol.set(bagColor);
    const emax = Math.max(0.005, stretchLimit);
    for (const m of [this.topMesh, this.botMesh]) {
      const idx = m.userData.idx as Int32Array;
      const pos = (m.geometry.attributes.position as THREE.BufferAttribute).array as Float32Array;
      const col = (m.geometry.attributes.color as THREE.BufferAttribute).array as Float32Array;
      for (let v = 0; v < idx.length; v++) {
        const id = idx[v] * 3;
        pos[v * 3] = p[id]; pos[v * 3 + 1] = p[id + 1]; pos[v * 3 + 2] = p[id + 2];
        const c = this.tmpCol.copy(this.baseCol);
        if (heat && strain) {
          const t = Math.min(1.2, Math.max(0, strain[idx[v]] / emax));
          if (t > 0.3) {
            const u = Math.min(1, (t - 0.3) / 0.7);
            if (u < 0.5) c.lerp(HOT1, u / 0.5); else c.copy(HOT1).lerp(HOT2, (u - 0.5) / 0.5);
          }
        }
        col[v * 3] = c.r; col[v * 3 + 1] = c.g; col[v * 3 + 2] = c.b;
      }
      m.geometry.attributes.position.needsUpdate = true;
      m.geometry.attributes.color.needsUpdate = true;
      m.geometry.computeVertexNormals();
    }
    const tn = (this.topMesh.geometry.attributes.normal as THREE.BufferAttribute).array as Float32Array;
    const topIdx = this.topo.top;
    if (this.labelMesh) {
      const lv = this.labelMesh.userData.v as number[];
      const la = (this.labelMesh.geometry.attributes.position as THREE.BufferAttribute).array as Float32Array;
      for (let k = 0; k < lv.length; k++) {
        const v = lv[k], id = topIdx[v] * 3;
        la[k * 3] = p[id] + tn[v * 3] * 0.08; la[k * 3 + 1] = p[id + 1] + tn[v * 3 + 1] * 0.08; la[k * 3 + 2] = p[id + 2] + tn[v * 3 + 2] * 0.08;
      }
      this.labelMesh.geometry.attributes.position.needsUpdate = true;
      this.labelMesh.geometry.computeVertexNormals();
      this.labelMesh.geometry.computeBoundingSphere();
    }
    if (this.seam) {
      const sv = this.seam.userData.v as number[];
      const sa = (this.seam.geometry.attributes.position as THREE.BufferAttribute).array as Float32Array;
      for (let k = 0; k < sv.length; k++) { const id = topIdx[sv[k]] * 3; sa[k * 3] = p[id]; sa[k * 3 + 1] = p[id + 1]; sa[k * 3 + 2] = p[id + 2]; }
      this.seam.geometry.attributes.position.needsUpdate = true;
      this.seam.geometry.computeBoundingSphere();
    }
  }

  /** Ground footprint of the poly mailer, to place the dimension lines. */
  bagBounds() {
    const p = this.positions;
    if (!p) return null;
    let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9, y0 = 1e9;
    for (let i = 0; i < p.length; i += 3) {
      const x = p[i], y = p[i + 1], z = p[i + 2];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; if (y < y0) y0 = y;
    }
    return { x0, x1, z0, z1, y0 };
  }

  private setRay(clientX: number, clientY: number) {
    const r = this.canvas.getBoundingClientRect();
    this.ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.ray.setFromCamera(this.ndc, this.camera);
  }

  /** Last known position of a film particle. */
  particle(id: number) {
    const p = this.positions;
    return p && id >= 0 && id * 3 + 2 < p.length ? { x: p[id * 3], y: p[id * 3 + 1], z: p[id * 3 + 2] } : null;
  }

  pick(clientX: number, clientY: number, mode: 'bag' | 'box'): Pick | null {
    this.setRay(clientX, clientY);
    const dir = new THREE.Vector3();
    this.camera.getWorldDirection(dir);
    const planeAt = (pt: THREE.Vector3) => new THREE.Plane().setFromNormalAndCoplanarPoint(dir.clone().negate(), pt);
    if (mode === 'box' && this.proxy) {
      this.proxy.updateMatrixWorld();
      const h = this.ray.intersectObject(this.proxy)[0];
      if (h) return { kind: 'box', point: h.point.clone(), plane: planeAt(h.point) };
      return null;
    }
    if (mode === 'bag' && this.topMesh && this.botMesh && this.bag.visible && this.positions) {
      const h = this.ray.intersectObjects([this.topMesh, this.botMesh])[0];
      if (h && h.face) {
        const idx = h.object.userData.idx as Int32Array, p = this.positions;
        let best = -1, bd = 1e9;
        for (const v of [h.face.a, h.face.b, h.face.c]) {
          const id = idx[v];
          const d = Math.hypot(p[id * 3] - h.point.x, p[id * 3 + 1] - h.point.y, p[id * 3 + 2] - h.point.z);
          if (d < bd) { bd = d; best = id; }
        }
        return { kind: 'bag', id: best, point: h.point.clone(), plane: planeAt(h.point) };
      }
    }
    return null;
  }

  intersectPlane(clientX: number, clientY: number, plane: THREE.Plane) {
    this.setRay(clientX, clientY);
    const out = new THREE.Vector3();
    return this.ray.ray.intersectPlane(plane, out) ? out : null;
  }

  project(x: number, y: number, z: number) {
    const v = new THREE.Vector3(x, y, z).project(this.camera);
    const r = this.canvas.getBoundingClientRect();
    return { x: ((v.x + 1) / 2) * r.width, y: ((1 - v.y) / 2) * r.height, visible: v.z <= 1 };
  }

  resize(w: number, h: number) {
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  /** `follow`: parcel position (bottom center) the camera drifts toward, or null to stay put. */
  render(follow: { x: number; y: number; z: number } | null) {
    const c = this.cam;
    if (this.autoRotate) c.th += 0.0012;
    c.r += (c.rt - c.r) * 0.12;
    if (follow) {
      c.tx += (follow.x - c.tx) * 0.04; c.tz += (follow.z - c.tz) * 0.04;
      c.ty += (Math.max(0, follow.y) - c.ty) * 0.04;
    }
    const ty = this.halfY * 1.2 + c.ty;
    this.camera.position.set(
      c.tx + c.r * Math.sin(c.ph) * Math.sin(c.th),
      ty + c.r * Math.cos(c.ph),
      c.tz + c.r * Math.sin(c.ph) * Math.cos(c.th),
    );
    this.camera.lookAt(c.tx, ty, c.tz);
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    disposeGroup(this.gBox); disposeGroup(this.gBubble); disposeGroup(this.bag);
    this.bagMat.dispose();
    this.renderer.dispose();
  }
}
