/**
 * Edge Imaging, DICOM Part-10 Parser & PII Scrubber, PNG Codec,
 * Quality Assessment, SpatialGAPCNN Inference, and Grad-CAM Renderer.
 */
import { GAPCNN_WEIGHTS } from "./model_data.js";

export const CLASSES = ["normal", "pneumonia_pattern", "lung_opacity_pattern"];
const TARGET_SIZE = 128;

// Precompute CRC32 table once (immutable read-only lookup)
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function zlibInflate(bytes) {
  const ds = new DecompressionStream("deflate");
  const writer = ds.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const ab = await new Response(ds.readable).arrayBuffer();
  return new Uint8Array(ab);
}

async function zlibDeflate(bytes) {
  const cs = new CompressionStream("deflate");
  const writer = cs.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const ab = await new Response(cs.readable).arrayBuffer();
  return new Uint8Array(ab);
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

export async function decodePngToGray(bytes) {
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== sig[i]) throw new Error("Invalid PNG header signature.");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 8;
  let width = 0, height = 0, bitDepth = 8, colorType = 0;
  let palette = null;
  const idatParts = [];

  while (pos + 12 <= bytes.length) {
    const len = dv.getUint32(pos, false);
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const dataStart = pos + 8;
    if (dataStart + len + 4 > bytes.length) break;
    if (type === "IHDR") {
      width = dv.getUint32(dataStart, false);
      height = dv.getUint32(dataStart + 4, false);
      bitDepth = bytes[dataStart + 8];
      colorType = bytes[dataStart + 9];
      if (bytes[dataStart + 12] !== 0) throw new Error("Interlaced PNGs are not supported.");
    } else if (type === "PLTE") {
      palette = bytes.subarray(dataStart, dataStart + len);
    } else if (type === "IDAT") {
      idatParts.push(bytes.subarray(dataStart, dataStart + len));
    } else if (type === "IEND") {
      break;
    }
    pos = dataStart + len + 4;
  }

  if (!width || !height || !idatParts.length) throw new Error("Corrupted PNG missing IHDR or IDAT.");
  if (bitDepth !== 8) throw new Error(`Unsupported PNG bitDepth=${bitDepth}; 8-bit PNG required.`);

  const totalIdat = idatParts.reduce((s, p) => s + p.length, 0);
  const compressed = new Uint8Array(totalIdat);
  let off = 0;
  for (const p of idatParts) { compressed.set(p, off); off += p.length; }
  const raw = await zlibInflate(compressed);

  const bppMap = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
  const bpp = bppMap[colorType];
  if (!bpp) throw new Error(`Unsupported PNG colorType=${colorType}.`);

  const stride = width * bpp;
  const recon = new Uint8Array(height * stride);
  let inPos = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[inPos++];
    const rowOff = y * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[inPos++];
      const a = x >= bpp ? recon[rowOff + x - bpp] : 0;
      const b = y > 0 ? recon[rowOff - stride + x] : 0;
      const c = (x >= bpp && y > 0) ? recon[rowOff - stride + x - bpp] : 0;
      let out = val;
      if (filter === 1) out = (val + a) & 0xff;
      else if (filter === 2) out = (val + b) & 0xff;
      else if (filter === 3) out = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) out = (val + paeth(a, b, c)) & 0xff;
      recon[rowOff + x] = out;
    }
  }

  const gray = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) {
    if (colorType === 0) gray[i] = recon[i];
    else if (colorType === 4) gray[i] = recon[i * 2];
    else if (colorType === 2) gray[i] = Math.round((recon[i * 3] + recon[i * 3 + 1] + recon[i * 3 + 2]) / 3);
    else if (colorType === 6) gray[i] = Math.round((recon[i * 4] + recon[i * 4 + 1] + recon[i * 4 + 2]) / 3);
    else if (colorType === 3 && palette) {
      const idx = recon[i] * 3;
      gray[i] = Math.round((palette[idx] + palette[idx + 1] + palette[idx + 2]) / 3);
    }
  }
  return { width, height, gray };
}

function makePngChunk(type, data) {
  const chunk = new Uint8Array(12 + data.length);
  const dv = new DataView(chunk.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) chunk[4 + i] = type.charCodeAt(i);
  chunk.set(data, 8);
  const crc = crc32(chunk.subarray(4, 8 + data.length));
  dv.setUint32(8 + data.length, crc, false);
  return chunk;
}

export async function encodePng(width, height, pixels, channels = 1) {
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width, false);
  dv.setUint32(4, height, false);
  ihdr[8] = 8;
  ihdr[9] = channels === 3 ? 2 : 0;

  const stride = width * channels;
  const raw = new Uint8Array(height * (1 + stride));
  for (let y = 0; y < height; y++) {
    raw[y * (1 + stride)] = 0;
    raw.set(pixels.subarray(y * stride, (y + 1) * stride), y * (1 + stride) + 1);
  }
  const idatData = await zlibDeflate(raw);
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const c1 = makePngChunk("IHDR", ihdr);
  const c2 = makePngChunk("IDAT", idatData);
  const c3 = makePngChunk("IEND", new Uint8Array(0));

  const out = new Uint8Array(sig.length + c1.length + c2.length + c3.length);
  let p = 0;
  for (const part of [sig, c1, c2, c3]) { out.set(part, p); p += part.length; }
  return out;
}

export function isDicomBytes(bytes) {
  return bytes.length > 132 && bytes[128] === 68 && bytes[129] === 73 && bytes[130] === 67 && bytes[131] === 77;
}

export function parseDicomBytes(bytes) {
  if (!isDicomBytes(bytes)) throw new Error("Invalid DICOM: missing 'DICM' header.");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 132;
  let transferSyntax = "";
  const values = new Map();
  const scrubbedTags = [];
  const PII = {
    "0010,0010": "PatientName",
    "0010,0020": "PatientID",
    "0010,0030": "PatientBirthDate",
    "0010,0040": "PatientSex",
    "0010,1000": "OtherPatientIDs",
    "0008,0080": "InstitutionName",
    "0008,0090": "ReferringPhysicianName",
  };
  const LONG_VRS = new Set(["OB", "OD", "OF", "OL", "OW", "SQ", "UC", "UN", "UR", "UT"]);
  const dec = new TextDecoder("ascii");

  while (pos + 8 <= bytes.length) {
    const group = dv.getUint16(pos, true);
    const elem = dv.getUint16(pos + 2, true);
    pos += 4;
    const vr0 = bytes[pos], vr1 = bytes[pos + 1];
    const isExplicit = group === 0x0002 || (vr0 >= 65 && vr0 <= 90 && vr1 >= 65 && vr1 <= 90 && transferSyntax !== "1.2.840.10008.1.2");
    let valLen = 0;
    if (isExplicit) {
      const vr = String.fromCharCode(vr0, vr1);
      pos += 2;
      if (LONG_VRS.has(vr)) {
        if (pos + 6 > bytes.length) break;
        pos += 2;
        valLen = dv.getUint32(pos, true);
        pos += 4;
      } else {
        if (pos + 2 > bytes.length) break;
        valLen = dv.getUint16(pos, true);
        pos += 2;
      }
    } else {
      valLen = dv.getUint32(pos, true);
      pos += 4;
    }
    if (valLen === 0xffffffff || pos + valLen > bytes.length) throw new Error("Unsupported or truncated DICOM element.");
    const val = bytes.subarray(pos, pos + valLen);
    pos += valLen;

    const tagKey = `${group.toString(16).padStart(4, "0")},${elem.toString(16).padStart(4, "0")}`;
    if (tagKey === "0002,0010") {
      transferSyntax = dec.decode(val).replace(/[\x00 ]+$/g, "");
      if (transferSyntax && transferSyntax !== "1.2.840.10008.1.2" && transferSyntax !== "1.2.840.10008.1.2.1") {
        throw new Error(`Unsupported compressed DICOM TransferSyntaxUID (${transferSyntax}).`);
      }
    }
    if (PII[tagKey]) {
      if (val.some((b) => b !== 0 && b !== 32)) scrubbedTags.push(PII[tagKey]);
      continue;
    }
    values.set(tagKey, val);
    if (tagKey === "7fe0,0010") break;
  }

  const pix = values.get("7fe0,0010");
  if (!pix) throw new Error("DICOM missing PixelData (7FE0,0010).");
  const getU16 = (k, d = 0) => { const v = values.get(k); return v && v.length >= 2 ? new DataView(v.buffer, v.byteOffset, v.byteLength).getUint16(0, true) : d; };
  const getStr = (k, d = "") => { const v = values.get(k); return v ? (dec.decode(v).replace(/[\x00 ]+$/g, "") || d) : d; };

  const rows = getU16("0028,0010");
  const cols = getU16("0028,0011");
  const bits = getU16("0028,0100", 8);
  const photo = getStr("0028,0004", "MONOCHROME2");
  const modality = getStr("0008,0060", "DX");
  const studyDate = getStr("0008,0020", "");
  const pixelSpacing = getStr("0028,0030", "");
  if (!rows || !cols) throw new Error("DICOM missing Rows/Columns.");

  const n = rows * cols;
  const gray = new Uint8Array(n);
  if (bits === 8) {
    if (pix.length < n) throw new Error("Truncated 8-bit DICOM PixelData.");
    for (let i = 0; i < n; i++) gray[i] = photo.toUpperCase() === "MONOCHROME1" ? 255 - pix[i] : pix[i];
  } else if (bits === 16) {
    if (pix.length < n * 2) throw new Error("Truncated 16-bit DICOM PixelData.");
    const pdv = new DataView(pix.buffer, pix.byteOffset, pix.byteLength);
    let min = 65535, max = 0;
    for (let i = 0; i < n; i++) { const v = pdv.getUint16(i * 2, true); if (v < min) min = v; if (v > max) max = v; }
    const span = Math.max(max - min, 1);
    for (let i = 0; i < n; i++) {
      let g = Math.round(((pdv.getUint16(i * 2, true) - min) / span) * 255);
      if (photo.toUpperCase() === "MONOCHROME1") g = 255 - g;
      gray[i] = g;
    }
  } else {
    throw new Error(`Unsupported DICOM BitsAllocated=${bits}.`);
  }

  return {
    width: cols,
    height: rows,
    gray,
    metadata: {
      dicom_modality: modality,
      study_date: studyDate,
      photometric_interpretation: photo,
      bits_allocated: bits,
      pixel_spacing: pixelSpacing,
      pii_scrubbed: true,
      scrubbed_tags: [...new Set(scrubbedTags)],
      raw_safe_metadata: { TransferSyntaxUID: transferSyntax || "ExplicitVRLittleEndian", Rows: rows, Columns: cols, Modality: modality },
    },
  };
}

function resizeBilinear(src, w, h, dstW, dstH) {
  const out = new Float32Array(dstW * dstH);
  const scaleX = w / dstW;
  const scaleY = h / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(h - 1, (y + 0.5) * scaleY - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(h - 1, y0 + 1);
    const dy = Math.max(0, sy - y0);
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(w - 1, (x + 0.5) * scaleX - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(w - 1, x0 + 1);
      const dx = Math.max(0, sx - x0);
      const v00 = src[y0 * w + x0], v01 = src[y0 * w + x1];
      const v10 = src[y1 * w + x0], v11 = src[y1 * w + x1];
      out[y * dstW + x] = (1 - dy) * ((1 - dx) * v00 + dx * v01) + dy * ((1 - dx) * v10 + dx * v11);
    }
  }
  return out;
}

export function assessImageQuality(gray, w, h, minDim = 128) {
  const flags = [];
  let reject = false;
  if (h < minDim || w < minDim) { flags.push(`resolution_too_low (${w}x${h})`); reject = true; }
  const aspect = w / Math.max(h, 1);
  if (aspect < 0.45 || aspect > 2.2) { flags.push(`unusual_aspect_ratio (${aspect.toFixed(2)})`); reject = true; }

  const a256 = resizeBilinear(gray, w, h, 256, 256);
  const n = a256.length;
  let sum = 0;
  let clipped = 0;
  const sorted = Float32Array.from(a256).sort();
  for (let i = 0; i < n; i++) {
    sum += a256[i];
    if (a256[i] <= 2 || a256[i] >= 253) clipped++;
  }
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) { const d = a256[i] - mean; varSum += d * d; }
  const stdVal = Math.sqrt(varSum / n);
  const dynRange = sorted[Math.floor(n * 0.98)] - sorted[Math.floor(n * 0.02)];
  const clippedFrac = clipped / n;

  let lapSum = 0, lapSq = 0, lapN = 0;
  for (let y = 1; y < 255; y++) {
    for (let x = 1; x < 255; x++) {
      const idx = y * 256 + x;
      const lv = -4 * a256[idx] + a256[idx - 256] + a256[idx + 256] + a256[idx - 1] + a256[idx + 1];
      lapSum += lv; lapSq += lv * lv; lapN++;
    }
  }
  const lapMean = lapSum / lapN;
  const lapVar = lapSq / lapN - lapMean * lapMean;

  if (stdVal < 12 || dynRange < 35) { flags.push(`poor_contrast (std=${stdVal.toFixed(1)})`); reject = true; }
  else if (stdVal < 20 || dynRange < 65) flags.push(`low_contrast_warning (std=${stdVal.toFixed(1)})`);

  if (lapVar < 8) { flags.push(`severe_blur_or_flat_signal (lap_var=${lapVar.toFixed(1)})`); reject = true; }
  else if (lapVar < 18) flags.push(`mild_blur_warning (lap_var=${lapVar.toFixed(1)})`);

  if (clippedFrac > 0.50) { flags.push(`excessive_clipping (${(clippedFrac * 100).toFixed(1)}%)`); reject = true; }

  const qualityScore = Math.round((0.4 * Math.min(1, dynRange / 140) + 0.4 * Math.min(1, lapVar / 60) + 0.2 * Math.max(0, 1 - clippedFrac * 1.5)) * 1000) / 1000;
  const status = reject ? "reject" : (flags.length ? "warn" : "pass");
  return {
    quality_status: status,
    quality_score: qualityScore,
    flags,
    metrics: { width: w, height: h, contrast_std: +stdVal.toFixed(2), dynamic_range_p98_p02: +dynRange.toFixed(2), laplacian_variance: +lapVar.toFixed(2) },
  };
}

function conv2dRelu(inp, cIn, h, w, weights, bias, cOut, kSize, pad) {
  const out = new Float32Array(cOut * h * w);
  const hw = h * w;
  for (let co = 0; co < cOut; co++) {
    const bVal = bias[co];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let acc = bVal;
        for (let ci = 0; ci < cIn; ci++) {
          const wFilter = weights[co][ci];
          const inOff = ci * hw;
          for (let ky = 0; ky < kSize; ky++) {
            const iy = y + ky - pad;
            if (iy < 0 || iy >= h) continue;
            const wRow = wFilter[ky];
            for (let kx = 0; kx < kSize; kx++) {
              const ix = x + kx - pad;
              if (ix >= 0 && ix < w) acc += inp[inOff + iy * w + ix] * wRow[kx];
            }
          }
        }
        out[co * hw + y * w + x] = acc > 0 ? acc : 0;
      }
    }
  }
  return out;
}

function avgPool(inp, ch, h, w, k) {
  const oh = Math.floor(h / k), ow = Math.floor(w / k);
  const out = new Float32Array(ch * oh * ow);
  const inv = 1 / (k * k);
  for (let c = 0; c < ch; c++) {
    for (let oy = 0; oy < oh; oy++) {
      for (let ox = 0; ox < ow; ox++) {
        let s = 0;
        for (let dy = 0; dy < k; dy++) {
          const row = c * h * w + (oy * k + dy) * w + ox * k;
          for (let dx = 0; dx < k; dx++) s += inp[row + dx];
        }
        out[c * oh * ow + oy * ow + ox] = s * inv;
      }
    }
  }
  return { out, h: oh, w: ow };
}

export async function runGapCnnInference(gray, w, h, confThreshold = 0.60, oodThreshold = 3.20) {
  const t0 = Date.now();
  const quality = assessImageQuality(gray, w, h);
  if (quality.quality_status === "reject") {
    return {
      status: "quality_rejected",
      quality,
      predicted_class: "inconclusive_quality_rejected",
      confidence_score: 0,
      class_probabilities: { normal: 0, pneumonia_pattern: 0, lung_opacity_pattern: 0 },
      uncertainty_flag: true,
      ood_score: 0,
      inference_ms: Date.now() - t0,
    };
  }

  // Exact documented preprocessing: 1-99 percentile clip -> 128x128 bilinear -> per-image z-score
  const sorted = Uint8Array.from(gray).sort();
  const lo = sorted[Math.floor(gray.length * 0.01)];
  const hi = sorted[Math.floor(gray.length * 0.99)];
  const clipped = new Float32Array(gray.length);
  if (hi - lo > 1e-5) {
    for (let i = 0; i < gray.length; i++) clipped[i] = Math.min(255, Math.max(0, ((gray[i] - lo) / (hi - lo)) * 255));
  } else {
    for (let i = 0; i < gray.length; i++) clipped[i] = gray[i];
  }
  const r128 = resizeBilinear(clipped, w, h, TARGET_SIZE, TARGET_SIZE);
  let mean = 0;
  for (let i = 0; i < r128.length; i++) { r128[i] /= 255; mean += r128[i]; }
  mean /= r128.length;
  let vSum = 0;
  for (let i = 0; i < r128.length; i++) { const d = r128[i] - mean; vSum += d * d; }
  const std = Math.sqrt(vSum / r128.length) + 1e-5;
  for (let i = 0; i < r128.length; i++) r128[i] = (r128[i] - mean) / std;

  const { w1, b1, w2, b2, w_cls, b_cls, feat_mean, feat_std } = GAPCNN_WEIGHTS;
  const a1 = conv2dRelu(r128, 1, 128, 128, w1, b1, 8, 5, 2);
  const p1 = avgPool(a1, 8, 128, 128, 4); // 8x32x32
  const a2 = conv2dRelu(p1.out, 8, 32, 32, w2, b2, 16, 3, 1);
  const p2 = avgPool(a2, 16, 32, 32, 2); // 16x16x16

  const gap = new Float32Array(16);
  for (let c = 0; c < 16; c++) {
    let s = 0;
    const off = c * 256;
    for (let i = 0; i < 256; i++) s += p2.out[off + i];
    gap[c] = s / 256;
  }

  const logits = new Float32Array(3);
  for (let k = 0; k < 3; k++) {
    let s = b_cls[k];
    for (let c = 0; c < 16; c++) s += gap[c] * w_cls[c][k];
    logits[k] = s;
  }
  const maxLogit = Math.max(logits[0], logits[1], logits[2]);
  const exps = [Math.exp(logits[0] - maxLogit), Math.exp(logits[1] - maxLogit), Math.exp(logits[2] - maxLogit)];
  const expSum = exps[0] + exps[1] + exps[2] + 1e-12;
  const probs = [exps[0] / expSum, exps[1] / expSum, exps[2] / expSum];

  let predIdx = 0;
  if (probs[1] > probs[predIdx]) predIdx = 1;
  if (probs[2] > probs[predIdx]) predIdx = 2;

  // Exact Grad-CAM (16x16 -> upsampled to w x h)
  const cam16 = new Float32Array(256);
  let camMin = Infinity, camMax = -Infinity;
  for (let i = 0; i < 256; i++) {
    let v = 0;
    for (let c = 0; c < 16; c++) v += w_cls[c][predIdx] * p2.out[c * 256 + i];
    v = v > 0 ? v : 0;
    cam16[i] = v;
    if (v < camMin) camMin = v;
    if (v > camMax) camMax = v;
  }
  if (camMax - camMin > 1e-8) {
    for (let i = 0; i < 256; i++) cam16[i] = (cam16[i] - camMin) / (camMax - camMin + 1e-8);
  }
  const camFull = resizeBilinear(cam16, 16, 16, w, h);

  // OOD distance in GAP feature space
  let sq = 0;
  for (let c = 0; c < 16; c++) {
    const z = Math.abs((gap[c] - feat_mean[c]) / (feat_std[c] + 1e-4));
    sq += z * z;
  }
  const oodScore = Math.sqrt(sq / 16);

  // Render Jet Heatmap & Overlay RGB PNGs
  const heatRgb = new Uint8Array(w * h * 3);
  const overRgb = new Uint8Array(w * h * 3);
  const midH = Math.floor(h / 2), midW = Math.floor(w / 2);
  let qUR = 0, qUL = 0, qLR = 0, qLL = 0, cUR = 0, cUL = 0, cLR = 0, cLL = 0, highCnt = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const v = Math.min(1, Math.max(0, camFull[idx]));
      if (v >= 0.55) highCnt++;
      if (y < midH && x < midW) { qUR += v; cUR++; }
      else if (y < midH) { qUL += v; cUL++; }
      else if (x < midW) { qLR += v; cLR++; }
      else { qLL += v; cLL++; }

      const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 3))) * 255;
      const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 2))) * 255;
      const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 1))) * 255;
      const o3 = idx * 3;
      heatRgb[o3] = Math.round(r); heatRgb[o3 + 1] = Math.round(g); heatRgb[o3 + 2] = Math.round(b);
      const alpha = 0.15 + 0.55 * v;
      const base = gray[idx];
      overRgb[o3] = Math.round(base * (1 - alpha) + r * alpha);
      overRgb[o3 + 1] = Math.round(base * (1 - alpha) + g * alpha);
      overRgb[o3 + 2] = Math.round(base * (1 - alpha) + b * alpha);
    }
  }

  const quads = {
    upper_right_lung_field: +(qUR / Math.max(cUR, 1)).toFixed(3),
    upper_left_lung_field: +(qUL / Math.max(cUL, 1)).toFixed(3),
    lower_right_lung_field: +(qLR / Math.max(cLR, 1)).toFixed(3),
    lower_left_lung_field: +(qLL / Math.max(cLL, 1)).toFixed(3),
  };
  const peakRegion = Object.entries(quads).sort((a, b) => b[1] - a[1])[0][0];

  const [heatmapPng, overlayPng] = await Promise.all([
    encodePng(w, h, heatRgb, 3),
    encodePng(w, h, overRgb, 3),
  ]);

  const confidence = probs[predIdx];
  const uncertain = confidence < confThreshold || oodScore > oodThreshold;
  return {
    status: uncertain ? "inconclusive" : "completed",
    quality,
    predicted_class: CLASSES[predIdx],
    confidence_score: +confidence.toFixed(4),
    class_probabilities: {
      normal: +probs[0].toFixed(4),
      pneumonia_pattern: +probs[1].toFixed(4),
      lung_opacity_pattern: +probs[2].toFixed(4),
    },
    uncertainty_flag: uncertain,
    ood_score: +oodScore.toFixed(3),
    inference_ms: Date.now() - t0,
    explainability: {
      method: "Grad-CAM (GAP Spatial Activation)",
      heatmapPng,
      overlayPng,
      attention_summary: {
        peak_attention_region: peakRegion,
        high_attention_area_pct: +((highCnt / (w * h)) * 100).toFixed(1),
        quadrant_mean_attention: quads,
      },
      disclaimer: "Explainability maps highlight regions influencing the model's mathematical output only. They are NOT proof of disease and must be interpreted by a qualified radiologist.",
    },
  };
}
