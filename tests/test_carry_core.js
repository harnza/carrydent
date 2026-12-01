// Node tests for docs/carry-core.js. Run: node tests/test_carry_core.js
const assert = require("assert");
const C = require("../docs/carry-core.js");

// letterbox: a 2000x1000 panoramic scales by 0.512, padded top and bottom
let lb = C.letterbox(2000, 1000);
assert.strictEqual(lb.nw, 1024);
assert.strictEqual(lb.nh, 512);
assert.strictEqual(lb.padX, 0);
assert.strictEqual(lb.padY, 256);

// decode: build a fake [1, 6, N] tensor with two real boxes and noise
const N = 5, nc = 2;
const d = new Float32Array((4 + nc) * N);
function put(i, cx, cy, w, h, s0, s1) {
  d[i] = cx; d[N + i] = cy; d[2 * N + i] = w; d[3 * N + i] = h; d[4 * N + i] = s0; d[5 * N + i] = s1;
}
put(0, 512, 512, 100, 50, 0.9, 0.1);   // caries
put(1, 515, 512, 100, 50, 0.6, 0.05);  // duplicate of box 0, should be suppressed
put(2, 200, 400, 40, 40, 0.1, 0.8);    // deep caries
put(3, 700, 600, 30, 30, 0.01, 0.02);  // below min score
put(4, 515, 512, 100, 50, 0.1, 0.7);   // overlaps box 0 but other class, kept (per-class NMS)
const boxes = C.decode(d, nc, N, lb);
assert.strictEqual(boxes.length, 4);

// coordinates map back to the original 2000x1000 image
const b0 = boxes.find(b => b.score > 0.89);
assert(Math.abs(b0.x0 - (462 / 0.512)) < 1e-6);
assert(Math.abs(b0.y0 - ((487 - 256) / 0.512)) < 1e-6);

const kept = C.nms(boxes);
assert.strictEqual(kept.length, 3);
assert.deepStrictEqual(kept.map(b => b.cls).sort(), [0, 1, 1]);
assert.strictEqual(C.CLASSES[1].tag, "Drill");

console.log("carry-core: all tests passed");
