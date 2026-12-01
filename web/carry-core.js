// Pure functions for Carry: preprocessing geometry, YOLO output decoding and NMS.
// Shared by the web page and the Node tests.
(function (root) {
  const SIZE = 1024;
  const CLASSES = [
    { key: "caries", tag: "Watch", desc: "shallow caries", color: "#f59e0b" },
    { key: "deep_caries", tag: "Drill", desc: "deep caries", color: "#dc2626" },
  ];

  // Letterbox geometry, matching Ultralytics: scale to fit, pad evenly with gray.
  function letterbox(w, h, size = SIZE) {
    const scale = Math.min(size / w, size / h);
    const nw = Math.round(w * scale), nh = Math.round(h * scale);
    return { scale, nw, nh, padX: (size - nw) / 2, padY: (size - nh) / 2 };
  }

  // YOLO11 ONNX output: [1, 4 + nc, N], rows = cx, cy, w, h, class scores.
  function decode(data, nc, n, lb, minScore = 0.05) {
    const out = [];
    for (let i = 0; i < n; i++) {
      let best = 0, cls = -1;
      for (let c = 0; c < nc; c++) {
        const s = data[(4 + c) * n + i];
        if (s > best) { best = s; cls = c; }
      }
      if (best < minScore) continue;
      const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
      out.push({
        cls, score: best,
        x0: (cx - w / 2 - lb.padX) / lb.scale,
        y0: (cy - h / 2 - lb.padY) / lb.scale,
        x1: (cx + w / 2 - lb.padX) / lb.scale,
        y1: (cy + h / 2 - lb.padY) / lb.scale,
      });
    }
    return out;
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
    const iy = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
    const inter = ix * iy;
    const u = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
    return u > 0 ? inter / u : 0;
  }

  // Per-class NMS at IoU 0.7, the Ultralytics default.
  function nms(boxes, thr = 0.7, maxDet = 300) {
    const sorted = [...boxes].sort((a, b) => b.score - a.score);
    const keep = [];
    for (const b of sorted) {
      if (keep.every(k => k.cls !== b.cls || iou(k, b) < thr)) keep.push(b);
      if (keep.length >= maxDet) break;
    }
    return keep;
  }

  const api = { SIZE, CLASSES, letterbox, decode, iou, nms };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CarryCore = api;
})(typeof self !== "undefined" ? self : this);
