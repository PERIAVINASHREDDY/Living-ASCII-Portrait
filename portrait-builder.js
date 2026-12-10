// portrait-builder.js
// Browser port of tools/build_portrait_data.py.
// window.buildPortraitData(img, { invert: 'auto' | true | false }) -> Promise<portrait data>
// The returned object has the same shape as portrait-data.js (plus `generic: true`).
(() => {
  'use strict';

  const RAMP = ' .,:;-~=+*!?#%@08&$';
  const R_HAIR = 1, R_FACE = 2, R_EYE_L = 3, R_EYE_R = 4, R_BODY = 7;
  const MAX_CELLS = 22000;      // keeps 60 FPS on normal laptops/phones
  const CELL_ASPECT = 1.35;     // glyph cell height / width (matches the original 4.65 x 6.26 cell)

  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

  // ---------------------------------------------------------------------------
  // Face detection (best effort, every step is optional)
  //   1. Native Shape Detection API (Chrome / Android)
  //   2. MediaPipe Face Landmarker from a CDN (any modern browser)
  //   3. nothing found -> a sensible centered guess, eyes are not animated
  // ---------------------------------------------------------------------------
  function withTimeout(promise, ms) {
    return Promise.race([promise, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), ms))]);
  }

  function eyeFromCorners(a, b, top, bottom) {
    const [l, r] = a.x <= b.x ? [a, b] : [b, a];
    const cx = (l.x + r.x) / 2, cy = (l.y + r.y) / 2;
    const rx = Math.hypot(r.x - l.x, r.y - l.y) / 2 * 1.18;
    const open = Math.hypot(top.x - bottom.x, top.y - bottom.y) / 2;
    const ry = Math.max(open * 1.5, rx * 0.4);
    return { cx, cy, rx, ry, tilt: Math.atan2(r.y - l.y, r.x - l.x) };
  }

  async function detectNative(canvas) {
    if (!('FaceDetector' in window)) return null;
    const fd = new window.FaceDetector({ fastMode: false, maxDetectedFaces: 1 });
    const faces = await fd.detect(canvas);
    if (!faces.length) return null;
    const f = faces[0], b = f.boundingBox;
    const pts = (f.landmarks || []).filter((l) => l.type === 'eye' && l.locations && l.locations.length)
      .map((l) => ({
        x: l.locations.reduce((s, p) => s + p.x, 0) / l.locations.length,
        y: l.locations.reduce((s, p) => s + p.y, 0) / l.locations.length,
      }))
      .sort((p, q) => p.x - q.x);
    let eyes = null;
    if (pts.length >= 2) {
      const tilt = Math.atan2(pts[1].y - pts[0].y, pts[1].x - pts[0].x);
      const rx = b.width * 0.13;
      eyes = pts.slice(0, 2).map((p) => ({ cx: p.x, cy: p.y, rx, ry: rx * 0.42, tilt }));
    }
    return { box: { x: b.x, y: b.y, w: b.width, h: b.height }, eyes };
  }

  let landmarkerPromise = null;
  function getLandmarker() {
    if (!landmarkerPromise) {
      landmarkerPromise = (async () => {
        const V = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
        const mod = await import(V + '/vision_bundle.mjs');
        const fileset = await mod.FilesetResolver.forVisionTasks(V + '/wasm');
        return mod.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
          },
          runningMode: 'IMAGE',
          numFaces: 1,
        });
      })();
      landmarkerPromise.catch(() => { landmarkerPromise = null; });
    }
    return landmarkerPromise;
  }

  async function detectMediaPipe(canvas) {
    const lmr = await withTimeout(getLandmarker(), 15000);
    const res = lmr.detect(canvas);
    const L = res && res.faceLandmarks && res.faceLandmarks[0];
    if (!L) return null;
    const W = canvas.width, H = canvas.height;
    const P = (i) => ({ x: L[i].x * W, y: L[i].y * H });
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const p of L) {
      x0 = Math.min(x0, p.x * W); x1 = Math.max(x1, p.x * W);
      y0 = Math.min(y0, p.y * H); y1 = Math.max(y1, p.y * H);
    }
    const h = y1 - y0;
    // landmarks stop at the hairline: lift the box a little so it covers the forehead
    const box = { x: x0, y: y0 - h * 0.08, w: x1 - x0, h: h * 1.08 };
    const eyes = [
      eyeFromCorners(P(33), P(133), P(159), P(145)),
      eyeFromCorners(P(362), P(263), P(386), P(374)),
    ];
    return { box, eyes };
  }

  async function detectFace(canvas) {
    try { const r = await detectNative(canvas); if (r) return r; } catch (e) { /* fall through */ }
    try { const r = await detectMediaPipe(canvas); if (r) return r; } catch (e) { /* fall through */ }
    return null;
  }

  // ---------------------------------------------------------------------------
  // Eye helper (same maths as the Python script)
  // ---------------------------------------------------------------------------
  function eyeLocal(x, y, e) {
    const dx = x - e.cx, dy = y - e.cy;
    const ct = Math.cos(e.tilt), st = Math.sin(e.tilt);
    const u = (dx * ct + dy * st) / e.rx;
    const v = (-dx * st + dy * ct) / e.ry;
    if (Math.abs(u) >= 1) return null;
    const maxV = Math.pow(1 - u * u, 0.7);
    if (Math.abs(v) <= maxV) return [u, v / (maxV + 1e-6)];
    return null;
  }

  // ---------------------------------------------------------------------------
  // Main
  // ---------------------------------------------------------------------------
  async function buildPortraitData(img, opts) {
    opts = opts || {};
    const nw = img.naturalWidth || img.width, nh = img.naturalHeight || img.height;
    if (!nw || !nh) throw new Error('Empty image');

    // Working resolution (source units used by the engine)
    let srcW, srcH;
    if (nh / nw > 1.5) { srcH = 1536; srcW = Math.max(300, Math.round(1536 * nw / nh)); }
    else { srcW = 1024; srcH = Math.max(260, Math.round(1024 * nh / nw)); }

    const work = document.createElement('canvas');
    work.width = srcW; work.height = srcH;
    const wctx = work.getContext('2d', { willReadFrequently: true });
    wctx.imageSmoothingQuality = 'high';
    wctx.fillStyle = '#000';
    wctx.fillRect(0, 0, srcW, srcH);
    wctx.drawImage(img, 0, 0, srcW, srcH);

    // Grid size
    const cols = Math.max(60, Math.min(220, Math.floor(Math.sqrt(MAX_CELLS * CELL_ASPECT * srcW / srcH))));
    const cellW0 = srcW / cols;
    const rows = Math.max(30, Math.round(srcH / (cellW0 * CELL_ASPECT)));
    const CW = srcW / cols, CH = srcH / rows;

    // Face
    let face = await detectFace(work);
    const faceFound = !!face;
    if (!face) {
      const fw = Math.min(srcW, srcH * 0.75) * 0.34;
      face = { box: { x: srcW / 2 - fw / 2, y: srcH * 0.38 - fw * 0.65, w: fw, h: fw * 1.3 }, eyes: null };
    }
    const fb = face.box;
    const fx = fb.x + fb.w / 2, fy = fb.y + fb.h / 2;
    const ex = fb.w * 0.54, ey = fb.h * 0.57;                 // face ellipse radii
    const eyes = (face.eyes && face.eyes.every((e) => e.rx > CW * 2.4)) ? face.eyes : null;

    // Luminance: 3x3 samples per cell, smoothed + raw
    const S = 3;
    const gw = cols * S, gh = rows * S;
    const g1 = document.createElement('canvas'); g1.width = gw; g1.height = gh;
    const c1 = g1.getContext('2d', { willReadFrequently: true });
    c1.imageSmoothingQuality = 'high';
    c1.drawImage(work, 0, 0, gw, gh);
    const raw = c1.getImageData(0, 0, gw, gh).data;

    const g2 = document.createElement('canvas'); g2.width = gw; g2.height = gh;
    const c2 = g2.getContext('2d', { willReadFrequently: true });
    if ('filter' in c2) c2.filter = 'blur(1.6px)';
    c2.drawImage(g1, 0, 0);
    const blur = c2.getImageData(0, 0, gw, gh).data;

    const lumAt = (d, i) => 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
    const val = new Float32Array(cols * rows);
    const tmp = new Float32Array(9);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let mean = 0, sm = 0, k = 0;
        for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
          const o = ((r * S + j) * gw + (c * S + i)) * 4;
          const l = lumAt(raw, o);
          tmp[k++] = l; mean += l; sm += lumAt(blur, o);
        }
        mean /= 9; sm /= 9;
        const sorted = Array.from(tmp).sort((a, b) => a - b);
        val[r * cols + c] = 0.5 * sm + 0.35 * mean + 0.15 * sorted[7];
      }
    }

    // Auto levels (stretch to the full range so every photo has black shadows + bright highlights)
    const sortedAll = Float32Array.from(val).sort();
    const lo = sortedAll[Math.floor(sortedAll.length * 0.04)];
    const hi = sortedAll[Math.floor(sortedAll.length * 0.998)];
    const span = Math.max(30, hi - lo);
    for (let i = 0; i < val.length; i++) val[i] = Math.pow(clamp((val[i] - lo) / span, 0, 1), 1.3) * 255;

    // Light background -> invert so the art still sits on black
    const border = [];
    for (let c = 0; c < cols; c++) { border.push(val[c], val[(rows - 1) * cols + c]); }
    for (let r = 0; r < rows; r++) { border.push(val[r * cols], val[r * cols + cols - 1]); }
    border.sort((a, b) => a - b);
    const bgMedian = border[border.length >> 1];
    const invert = opts.invert === true || (opts.invert !== false && bgMedian > 135);
    if (invert) for (let i = 0; i < val.length; i++) val[i] = 255 - val[i];

    // Soft vignette around the face so busy backgrounds melt into black
    const vigR = Math.max(srcW, srcH) * 0.62;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const d = Math.hypot(((c + 0.5) * CW - fx) * 0.85, ((r + 0.5) * CH - fy)) / vigR;
        val[r * cols + c] *= 1 - 0.8 * smooth(0.6, 1.15, d);
      }
    }

    // Classify + pack cells
    const u = srcW / 1024;
    const cells = [];
    for (let r = 0; r < rows; r++) {
      const cy = (r + 0.5) * CH;
      for (let c = 0; c < cols; c++) {
        const cx = (c + 0.5) * CW;
        const raw_v = val[r * cols + c];

        let region = R_HAIR;
        let eu = 0, ev = 0;
        const eL = eyes ? eyeLocal(cx, cy, eyes[0]) : null;
        const eR = !eL && eyes ? eyeLocal(cx, cy, eyes[1]) : null;
        const dxn = (cx - fx) / ex, dyn = (cy - fy) / ey;
        const rEll = Math.hypot(dxn, dyn);

        if (eL) { region = R_EYE_L; eu = eL[0]; ev = eL[1]; }
        else if (eR) { region = R_EYE_R; eu = eR[0]; ev = eR[1]; }
        else if (rEll <= 1) region = R_FACE;
        else if (cy > fy + ey * 0.9 && Math.abs(cx - fx) < ex * 1.3) region = R_BODY;
        else region = R_HAIR;

        let v, threshold;
        if (region === R_HAIR) {
          v = Math.max(0, (raw_v - 4) * 1.48);
          v = v > 0 ? Math.min(255, Math.pow(v / 255, 0.84) * 255) : 0;
          threshold = 10.5;
        } else if (region === R_EYE_L || region === R_EYE_R) {
          v = clamp((raw_v - 6) * 1.34, 0, 255);
          threshold = -1;
        } else {
          v = clamp((raw_v - 6) * 1.32, 0, 255);
          threshold = 12;
        }
        if (v < threshold) continue;

        let hw = 0, hs = 0, hz = 0, edge = 0;
        if (region === R_HAIR) {
          const dEll = Math.max(0, (rEll - 1) * Math.min(ex, ey));
          const wDist = Math.min(1, dEll / (fb.h * 0.9));
          const wVert = clamp((cy - (fy - fb.h)) / (fb.h * 2.6), 0, 1);
          hw = Math.max(0.08, Math.min(1, 0.25 * wDist + 0.75 * Math.pow(wDist, 0.65) * (0.38 + 0.62 * wVert)));
          if (cy > fy + fb.h * 1.2) hw = Math.min(1, hw * 1.18);

          const dx = cx - fx;
          if (cy < fy - ey * 0.55 && Math.abs(dx) < ex * 1.6) {
            hz = 0;
            hs = Math.floor((cx - (fx - ex * 1.6)) / (32 * u)) % 8;
          } else if (dx <= 0) {
            hz = cy > fy + ey * 1.5 ? 3 : 1;
            hs = Math.floor((cx + Math.sin(cy * 0.014 / u) * 28 * u) / (34 * u)) % 10;
          } else {
            hz = cy > fy + ey * 1.2 ? 4 : 2;
            hs = (10 + Math.floor(((cx - fx) + Math.sin(cy * 0.016 / u + 1.2) * 20 * u) / (28 * u))) % 16;
          }
          hs = ((hs % 16) + 16) % 16;

          const oc = clamp(c + (cx < fx ? -2 : 2), 0, cols - 1);
          edge = val[r * cols + oc] < 8 && cy > srcH * 0.1 ? 1 : 0;
        }

        const idx = v < 10 ? 0 : Math.min(RAMP.length - 1, Math.max(1, Math.floor(Math.pow(v / 255, 0.9) * (RAMP.length - 1))));
        const lum = Math.min(255, v < 10 ? 0 : Math.floor(50 + v * 0.82));

        const isEye = region === R_EYE_L || region === R_EYE_R;
        cells.push([c, r, idx, lum, region, Math.round(hw * 100), hs, hz,
          isEye ? Math.round(eu * 100) : edge, isEye ? Math.round(ev * 100) : 0]);
      }
    }

    const nrmEye = (e) => ({ cx: e.cx / srcW, cy: e.cy / srcH, rx: e.rx / srcW, ry: e.ry / srcH });
    return {
      generic: true,
      faceFound,
      inverted: invert,
      cols, rows, srcW, srcH,
      ramp: RAMP,
      faceCenter: [fx / srcW, fy / srcH],
      faceSize: [fb.w * 1.0, fb.h * 1.0],
      eyes: eyes ? { left: nrmEye(eyes[0]), right: nrmEye(eyes[1]) } : null,
      cells,
    };
  }

  window.buildPortraitData = buildPortraitData;
})();
