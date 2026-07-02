/* ============================================================
   Recapture Detector — live browser demo
   Feature math is a direct port of feature_utils.py (verified
   against the Python reference to ~1e-5 on synthetic arrays).
   Tree inference is a direct port of the sklearn RandomForest
   exported from model.joblib (verified exact match on random
   standardized vectors).
   ============================================================ */

// ---------------- FFT (iterative radix-2, power-of-2 sizes only) ----------------
function fft1d(re, im, invert) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * (invert ? -1 : 1);
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1, curIm = 0;
      const half = len / 2;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe; im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe; im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        const nextIm = curRe * wIm + curIm * wRe;
        curRe = nextRe; curIm = nextIm;
      }
    }
  }
}

function fft2Magnitude(gray) {
  const H = gray.length, W = gray[0].length;
  const re = new Float64Array(H * W);
  const im = new Float64Array(H * W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) re[y * W + x] = gray[y][x];

  for (let y = 0; y < H; y++) {
    const rowRe = re.subarray(y * W, y * W + W);
    const rowIm = im.subarray(y * W, y * W + W);
    fft1d(rowRe, rowIm, false);
  }
  const colRe = new Float64Array(H), colIm = new Float64Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { colRe[y] = re[y * W + x]; colIm[y] = im[y * W + x]; }
    fft1d(colRe, colIm, false);
    for (let y = 0; y < H; y++) { re[y * W + x] = colRe[y]; im[y * W + x] = colIm[y]; }
  }

  const mag = new Float64Array(H * W);
  for (let i = 0; i < H * W; i++) mag[i] = Math.hypot(re[i], im[i]);

  const shifted = new Float64Array(H * W);
  const cy = Math.floor(H / 2), cx = Math.floor(W / 2);
  for (let y = 0; y < H; y++) {
    const sy = (y + cy) % H;
    for (let x = 0; x < W; x++) {
      const sx = (x + cx) % W;
      shifted[sy * W + sx] = mag[y * W + x];
    }
  }
  return { mag: shifted, H, W };
}

function fftFeatures(gray) {
  const { mag, H, W } = fft2Magnitude(gray);
  const cy = Math.floor(H / 2), cx = Math.floor(W / 2);
  let rMax = 0;
  const r = new Float64Array(H * W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const d = Math.hypot(y - cy, x - cx);
      r[y * W + x] = d;
      if (d > rMax) rMax = d;
    }
  }
  let totalEnergy = 0;
  for (let i = 0; i < mag.length; i++) totalEnergy += mag[i];
  totalEnergy += 1e-8;

  let highSum = 0;
  for (let i = 0; i < mag.length; i++) if (r[i] > 0.5 * rMax) highSum += mag[i];
  const highFreqRatio = highSum / totalEnergy;

  let bandSum = 0, bandCount = 0, peak = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const inMidHigh = r[i] > 0.15 * rMax && r[i] < 0.9 * rMax;
      if (!inMidHigh) continue;
      const onAxis = Math.abs(y - cy) < 2 || Math.abs(x - cx) < 2;
      const v = onAxis ? 0 : mag[i];
      if (v > peak) peak = v;
      if (!onAxis) { bandSum += mag[i]; bandCount++; }
    }
  }
  const meanBand = (bandCount > 0 ? bandSum / bandCount : 0) + 1e-8;
  let moire = peak / (meanBand * 50);
  moire = Math.min(moire, 10.0);
  return [highFreqRatio, moire];
}

function laplacian(gray) {
  const H = gray.length, W = gray[0].length;
  const clampY = y => Math.min(Math.max(y, 0), H - 1);
  const clampX = x => Math.min(Math.max(x, 0), W - 1);
  const out = [];
  for (let y = 0; y < H; y++) {
    const row = new Float64Array(W);
    const yu = clampY(y - 1), yd = clampY(y + 1);
    for (let x = 0; x < W; x++) {
      const xl = clampX(x - 1), xr = clampX(x + 1);
      row[x] = gray[yu][x] + gray[yd][x] + gray[y][xl] + gray[y][xr] - 4 * gray[y][x];
    }
    out.push(row);
  }
  return out;
}

function overallSharpness(gray) {
  const lap = laplacian(gray);
  const H = lap.length, W = lap[0].length, n = H * W;
  let sum = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) sum += lap[y][x];
  const mean = sum / n;
  let varSum = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) varSum += (lap[y][x] - mean) ** 2;
  return varSum / n;
}

function borderCenterContrast(gray) {
  const H = gray.length, W = gray[0].length;
  const bw = Math.max(1, Math.floor(W / 10)), bh = Math.max(1, Math.floor(H / 10));
  let borderSum = 0, borderN = 0;
  for (let y = 0; y < bh; y++) for (let x = 0; x < W; x++) { borderSum += gray[y][x]; borderN++; }
  for (let y = H - bh; y < H; y++) for (let x = 0; x < W; x++) { borderSum += gray[y][x]; borderN++; }
  for (let y = 0; y < H; y++) for (let x = 0; x < bw; x++) { borderSum += gray[y][x]; borderN++; }
  for (let y = 0; y < H; y++) for (let x = W - bw; x < W; x++) { borderSum += gray[y][x]; borderN++; }
  const borderMean = borderSum / borderN;

  const cy0 = Math.floor(H / 3), cy1 = Math.floor(2 * H / 3);
  const cx0 = Math.floor(W / 3), cx1 = Math.floor(2 * W / 3);
  let centerSum = 0, centerN = 0;
  for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) { centerSum += gray[y][x]; centerN++; }
  const centerMean = centerSum / centerN;
  return Math.abs(borderMean - centerMean);
}

function colorCast(rgb) {
  const H = rgb.length, W = rgb[0].length, n = H * W;
  let sr = 0, sg = 0, sb = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const p = rgb[y][x]; sr += p[0]; sg += p[1]; sb += p[2]; }
  const mr = sr / n, mg = sg / n, mb = sb / n;
  const grayVal = (mr + mg + mb) / 3;
  return Math.abs(mr - grayVal) + Math.abs(mg - grayVal) + Math.abs(mb - grayVal);
}

function edgeDensity(gray) {
  const lap = laplacian(gray);
  const H = lap.length, W = lap[0].length;
  const thresh = 0.08;
  let count = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (Math.abs(lap[y][x]) > thresh) count++;
  return count / (H * W);
}

function frameEdgeScore(gray) {
  const H = gray.length, W = gray[0].length;
  const thresh = 0.08;
  const rowEdgeFrac = new Float64Array(H - 1);
  for (let y = 0; y < H - 1; y++) {
    let c = 0;
    for (let x = 0; x < W; x++) if (Math.abs(gray[y + 1][x] - gray[y][x]) > thresh) c++;
    rowEdgeFrac[y] = c / W;
  }
  const colEdgeFrac = new Float64Array(W - 1);
  for (let x = 0; x < W - 1; x++) {
    let c = 0;
    for (let y = 0; y < H; y++) if (Math.abs(gray[y][x + 1] - gray[y][x]) > thresh) c++;
    colEdgeFrac[x] = c / H;
  }
  const rb = Math.max(1, Math.floor(0.05 * rowEdgeFrac.length));
  const cb = Math.max(1, Math.floor(0.05 * colEdgeFrac.length));
  let rowScore = 0, colScore = 0;
  if (rowEdgeFrac.length > 2 * rb) { for (let i = rb; i < rowEdgeFrac.length - rb; i++) rowScore = Math.max(rowScore, rowEdgeFrac[i]); }
  else { for (let i = 0; i < rowEdgeFrac.length; i++) rowScore = Math.max(rowScore, rowEdgeFrac[i]); }
  if (colEdgeFrac.length > 2 * cb) { for (let i = cb; i < colEdgeFrac.length - cb; i++) colScore = Math.max(colScore, colEdgeFrac[i]); }
  else { for (let i = 0; i < colEdgeFrac.length; i++) colScore = Math.max(colScore, colEdgeFrac[i]); }
  return Math.max(rowScore, colScore);
}

function chromaMoireStd(rgb) {
  const H = rgb.length, W = rgb[0].length;
  const scores = [];
  for (let c = 0; c < 3; c++) {
    const chan = [];
    for (let y = 0; y < H; y++) {
      const row = new Float64Array(W);
      for (let x = 0; x < W; x++) row[x] = rgb[y][x][c];
      chan.push(row);
    }
    const [, moire] = fftFeatures(chan);
    scores.push(moire);
  }
  const mean = (scores[0] + scores[1] + scores[2]) / 3;
  const variance = ((scores[0] - mean) ** 2 + (scores[1] - mean) ** 2 + (scores[2] - mean) ** 2) / 3;
  return Math.sqrt(variance) / (mean + 1e-6);
}

// ---------------- Random Forest inference (ported from model.joblib) ----------------
function treePredict(tree, x) {
  let node = 0;
  while (tree.feature[node] !== -2) {
    node = (x[tree.feature[node]] <= tree.threshold[node]) ? tree.left[node] : tree.right[node];
  }
  return tree.prob1[node];
}
function rfPredictProba1(x) {
  let sum = 0;
  for (const t of MODEL_DATA.trees) sum += treePredict(t, x);
  return sum / MODEL_DATA.trees.length;
}
function calibrate(raw) {
  let c;
  if (raw >= 0.45) c = 0.5 + 0.5 * ((raw - 0.45) / 0.55);
  else c = 0.5 * (raw / 0.45);
  return Math.min(Math.max(c, 0), 1);
}

// ---------------- Image capture helpers ----------------
function nearestPow2Leq(n, cap) {
  let p = 1;
  while (p * 2 <= n && p * 2 <= cap) p *= 2;
  return p;
}

function canvasToGrayRGB(ctx, w, h) {
  const { data } = ctx.getImageData(0, 0, w, h);
  const gray = [];
  const rgb = [];
  for (let y = 0; y < h; y++) {
    const grow = new Float64Array(w);
    const rrow = [];
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const r = data[i] / 255, g = data[i + 1] / 255, b = data[i + 2] / 255;
      grow[x] = 0.299 * r + 0.587 * g + 0.114 * b;
      rrow.push([r, g, b]);
    }
    gray.push(grow);
    rgb.push(rrow);
  }
  return { gray, rgb };
}

// Fixed feature computation order must match FEATURE_NAMES in feature_utils.py
function extractAllFeatures(video) {
  const vw = video.videoWidth, vh = video.videoHeight;

  // ---- HF crop: native 1:1 pixels, center square, power-of-2 side, capped at 512 ----
  const hfSize = nearestPow2Leq(Math.min(vw, vh), 512);
  const hfCanvas = document.getElementById('hfCanvas');
  hfCanvas.width = hfSize; hfCanvas.height = hfSize;
  const hfCtx = hfCanvas.getContext('2d', { willReadFrequently: true });
  hfCtx.imageSmoothingEnabled = false;
  const sx = Math.floor((vw - hfSize) / 2), sy = Math.floor((vh - hfSize) / 2);
  hfCtx.drawImage(video, sx, sy, hfSize, hfSize, 0, 0, hfSize, hfSize);
  const { gray: grayHF, rgb: rgbHF } = canvasToGrayRGB(hfCtx, hfSize, hfSize);

  // ---- LF frame: full frame resized so max dimension <= 400 ----
  const scale = 400 / Math.max(vw, vh);
  const lfW = scale < 1 ? Math.max(1, Math.round(vw * scale)) : vw;
  const lfH = scale < 1 ? Math.max(1, Math.round(vh * scale)) : vh;
  const lfCanvas = document.getElementById('lfCanvas');
  lfCanvas.width = lfW; lfCanvas.height = lfH;
  const lfCtx = lfCanvas.getContext('2d', { willReadFrequently: true });
  lfCtx.imageSmoothingEnabled = true;
  lfCtx.imageSmoothingQuality = 'high';
  lfCtx.drawImage(video, 0, 0, vw, vh, 0, 0, lfW, lfH);
  const { gray: grayLF, rgb: rgbLF } = canvasToGrayRGB(lfCtx, lfW, lfH);

  const [fft_high_freq_ratio, moire_peak_score] = fftFeatures(grayHF);
  const overall_sharpness = overallSharpness(grayLF);
  const border_center_contrast = borderCenterContrast(grayLF);
  const color_cast = colorCast(rgbLF);
  const edge_density = edgeDensity(grayHF);
  const frame_edge_score = frameEdgeScore(grayLF);
  const chroma_moire_std = chromaMoireStd(rgbHF);

  return {
    moire_peak_score, border_center_contrast, color_cast, frame_edge_score,
    fft_high_freq_ratio, chroma_moire_std, edge_density, overall_sharpness,
    _meta: { hfSize, lfW, lfH },
  };
}

function runPrediction(video) {
  const t0 = performance.now();
  const allFeats = extractAllFeatures(video);
  const names = MODEL_DATA.feature_names;
  const raw = names.map(n => allFeats[n]);
  const scaled = raw.map((v, i) => (v - MODEL_DATA.scaler_mean[i]) / MODEL_DATA.scaler_scale[i]);
  const proba1 = rfPredictProba1(scaled);
  const score = calibrate(proba1);
  const t1 = performance.now();
  return { score, feats: allFeats, names, raw, ms: t1 - t0 };
}

// ================================================================
// UI wiring
// ================================================================
const video = document.getElementById('video');
const startBtn = document.getElementById('startBtn');
const cameraSelect = document.getElementById('cameraSelect');
const statusMsg = document.getElementById('statusMsg');
const modelBadge = document.getElementById('model-badge');
const resTag = document.getElementById('resTag');
const fpsTag = document.getElementById('fpsTag');
const overlayLabel = document.getElementById('overlayLabel');
const overlayScore = document.getElementById('overlayScore');
const bigVerdict = document.getElementById('bigVerdict');
const confidenceText = document.getElementById('confidenceText');
const gaugeFill = document.getElementById('gaugeFill');
const gaugeMarker = document.getElementById('gaugeMarker');
const featList = document.getElementById('featList');
const statFrames = document.getElementById('statFrames');
const statLatency = document.getElementById('statLatency');
const statAcc = document.getElementById('statAcc');
const footerAcc = document.getElementById('footerAcc');
const scanline = document.getElementById('scanline');
const corners = [document.getElementById('c1'), document.getElementById('c2'), document.getElementById('c3'), document.getElementById('c4')];
const cropBox = document.getElementById('cropBox');
const camCard = document.getElementById('camCard');

// hidden work canvases
const hfCanvas = document.createElement('canvas'); hfCanvas.id = 'hfCanvas'; hfCanvas.style.display = 'none';
const lfCanvas = document.createElement('canvas'); lfCanvas.id = 'lfCanvas'; lfCanvas.style.display = 'none';
document.body.appendChild(hfCanvas); document.body.appendChild(lfCanvas);

let frameCount = 0;
let latencySum = 0;
let running = false;
let loopTimer = null;

const accPct = (MODEL_DATA.honest_cv_accuracy * 100).toFixed(1) + '%';
statAcc.textContent = accPct;
footerAcc.textContent = accPct + ' offline CV accuracy';
modelBadge.textContent = `RF · ${MODEL_DATA.trees.length} trees · ${MODEL_DATA.feature_names.length} features · ${accPct} CV acc`;

function buildFeatRows(names) {
  featList.innerHTML = '';
  const rows = {};
  names.forEach(n => {
    const row = document.createElement('div');
    row.className = 'feat-row';
    row.innerHTML = `<span class="feat-name">${n}</span><span class="feat-val" id="fv-${n}">—</span>
      <div class="feat-bar-track"><div class="feat-bar-fill" id="fb-${n}" style="width:0%"></div></div>`;
    featList.appendChild(row);
    rows[n] = { val: row.querySelector(`#fv-${n}`), bar: row.querySelector(`#fb-${n}`) };
  });
  return rows;
}
let featRows = buildFeatRows(MODEL_DATA.feature_names);

function updateUI(result) {
  const { score, feats, names, ms } = result;
  const isScreen = score >= 0.5;

  frameCount++;
  latencySum += ms;
  statFrames.textContent = String(frameCount);
  statLatency.textContent = (latencySum / frameCount).toFixed(1) + ' ms';
  fpsTag.textContent = ms.toFixed(1) + ' ms/frame';
  resTag.textContent = `${feats._meta.hfSize}×${feats._meta.hfSize} hf · ${feats._meta.lfW}×${feats._meta.lfH} lf`;

  const label = isScreen ? 'SCREEN / RECAPTURE' : 'REAL PHOTO';
  overlayLabel.textContent = label;
  overlayLabel.classList.toggle('is-screen', isScreen);
  overlayScore.textContent = `score ${score.toFixed(3)}`;

  bigVerdict.textContent = label;
  bigVerdict.className = 'verdict-big ' + (isScreen ? 'screen' : 'real');
  const confPct = (isScreen ? score : 1 - score) * 100;
  confidenceText.textContent = `${confPct.toFixed(0)}% confidence · raw score ${score.toFixed(3)} (0=real, 1=screen, cutoff 0.5)`;

  gaugeFill.style.width = (score * 100).toFixed(1) + '%';
  gaugeMarker.style.left = (score * 100).toFixed(1) + '%';

  corners.forEach(c => c.classList.toggle('is-screen', isScreen));
  scanline.classList.toggle('is-screen', isScreen);
  scanline.style.top = (20 + score * 60).toFixed(1) + '%';

  names.forEach((n, i) => {
    const v = feats[n];
    const r = featRows[n];
    r.val.textContent = v.toFixed(3);
    const mean = MODEL_DATA.scaler_mean[i], scale = MODEL_DATA.scaler_scale[i];
    const z = (v - mean) / scale;
    const pct = Math.min(100, Math.max(0, (z + 3) / 6 * 100));
    r.bar.style.width = pct.toFixed(0) + '%';
    r.bar.style.background = Math.abs(z) > 1.2 ? (isScreen ? 'var(--screen)' : 'var(--real)') : 'var(--dim)';
  });
}

function loop() {
  if (!running) return;
  try {
    const result = runPrediction(video);
    updateUI(result);
  } catch (e) {
    console.error(e);
  }
  loopTimer = setTimeout(loop, 700);
}

async function listCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter(d => d.kind === 'videoinput');
    if (cams.length > 1) {
      cameraSelect.style.display = 'inline-block';
      cameraSelect.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}">${c.label || 'Camera ' + (i + 1)}</option>`).join('');
    }
  } catch (e) { /* ignore */ }
}

async function startCamera(deviceId) {
  statusMsg.textContent = 'Requesting camera…';
  statusMsg.classList.remove('error');
  try {
    const constraints = {
      video: {
        width: { ideal: 1920 }, height: { ideal: 1080 },
        deviceId: deviceId ? { exact: deviceId } : undefined,
        facingMode: deviceId ? undefined : 'environment',
      },
      audio: false,
    };
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
    await listCameras();
    statusMsg.textContent = `Camera live at ${video.videoWidth}×${video.videoHeight}. Point at a real object, then at a screen.`;
    startBtn.textContent = 'Stop camera';
    running = true;
    loop();
  } catch (e) {
    console.error(e);
    statusMsg.textContent = 'Camera access failed: ' + e.message +
      '. Camera requires https:// or http://localhost — file:// will not work in most browsers.';
    statusMsg.classList.add('error');
  }
}

function stopCamera() {
  running = false;
  if (loopTimer) clearTimeout(loopTimer);
  const stream = video.srcObject;
  if (stream) stream.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  startBtn.textContent = 'Start camera';
  statusMsg.textContent = 'Camera stopped.';
  bigVerdict.textContent = '—';
  bigVerdict.className = 'verdict-big';
  overlayLabel.textContent = '—';
  overlayLabel.classList.remove('is-screen');
  overlayScore.textContent = 'score —';
}

startBtn.addEventListener('click', () => {
  if (running) stopCamera();
  else startCamera(cameraSelect.style.display !== 'none' ? cameraSelect.value : undefined);
});
cameraSelect.addEventListener('change', () => {
  if (running) { stopCamera(); startCamera(cameraSelect.value); }
});

if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
  statusMsg.textContent = 'This browser does not support camera access (getUserMedia).';
  statusMsg.classList.add('error');
  startBtn.disabled = true;
}