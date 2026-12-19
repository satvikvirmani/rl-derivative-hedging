// Hedging bench: an isometric explainer for the dvhedge project page.
// Two carriages on rails are the agent's holdings (stock in front, hedging option behind), each from 0 to 1.
// A post on each ruler marks the Delta-Vega model hedge, a dial counts cumulative trading cost
// (agent needle lit, Delta-Vega needle grey), and a collar on a post shows the spot price.
// Every position comes from one out-of-sample episode exported by scripts/export_episode.py.
//
//   node build.mjs            -> ../hedging-bench.html (standalone, light) and figure.html fragment for the site
//   node build.mjs --dark     -> ../hedging-bench-dark.html
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as k from "./kit/iso-kit.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const theme = process.argv.includes("--dark") ? "dark" : "light";
const EP = JSON.parse(readFileSync(join(HERE, "episode.json"), "utf8"));
const kitScript = () => readFileSync(join(HERE, "kit", "iso-kit.mjs"), "utf8").replace(/^export /gm, "");

const WIDTH = 640;
const HEIGHT = 420;

const PLATE = { x: -170, y: -84, w: 330, d: 168, r: 9 };
const PLATE_H = 12;
const FOOT_H = 5;

const X0 = -52; // holding 0
const SPAN = 150; // holding 1 at X0 + SPAN
const RAIL_FROM = X0 - 22;
const RAIL_TO = X0 + SPAN + 20;
const PAIRS = { option: -40, stock: 24 }; // rail-pair centre lines (back, front)
const CAR = { x: -15, w: 30, d: 30, r: 3 };
const CAR_Z = 3;
const CAR_TOP = 9;
const GEAR = { x: RAIL_TO, w: 18, d: 22, r: 2.5 };
const GEAR_H = 11;
const KNOB_R = 6.2;
const KNOB_TURNS = 1.5;

const DIAL = [-128, -42];
const DIAL_R = 22;
const DIAL_Z = 30;
const DIAL_H = 8;
const DIAL_TOP = DIAL_Z + DIAL_H;
const COST_PER_TURN = 0.5;

const SPOT = [-132, 44];
const SPOT_LO = 94;
const SPOT_HI = 110;
const SPOT_Z0 = 12;
const SPOT_Z1 = 74;
const spotZ = (s) => SPOT_Z0 + ((s - SPOT_LO) / (SPOT_HI - SPOT_LO)) * (SPOT_Z1 - SPOT_Z0);

const P = k.fitProjection(
  [...k.boxCorners(PLATE, -PLATE_H - FOOT_H, 0), [SPOT[0], SPOT[1], SPOT_Z1 + 10], [DIAL[0], DIAL[1] - DIAL_R, DIAL_TOP], [GEAR.x + GEAR.w, PAIRS.stock, GEAR_H + 6]],
  WIDTH,
  HEIGHT,
  { pad: 26, azimuth: 42 },
);

const at = (point) => k.iso(point, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (points, style) => k.dotsSvg(points, style);
const byDepth = (points) => [...points].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));
const holdX = (h) => X0 + Math.min(1, Math.max(0, h)) * SPAN;

function plate() {
  const out = [`<path class="iso-halo" d="${k.haloOf(PLATE, -PLATE_H - FOOT_H, PLATE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(PLATE, 24))) {
    out.push(S(k.cylinder(x, y, 7.4, -PLATE_H - FOOT_H, 1.6, P, 28), { tone: "lo" }));
    out.push(S(k.cylinder(x, y, 5.6, -PLATE_H - FOOT_H + 1.6, FOOT_H - 1.6, P, 28), { tone: "mid" }));
  }
  out.push(S(k.slabOf(PLATE, -PLATE_H, PLATE_H, P, 9, 1.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(PLATE, 5), 0, P), { tone: "lo" }));
  const screws = k.corners(PLATE, 11);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.3, 0, P, 16)).join(""), { tone: "lo" }));
  out.push(D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.5 }));
  // label plate, front right: three rule lines stand for printed text
  const label = { x: 84, y: -74, w: 50, d: 15, r: 1.4 };
  out.push(S(k.slabOf(label, 0, 0.8, P, 3), { tone: "lo", crease: "none" }));
  out.push(L(k.planOutline(k.insetPlan(label, 1.6), 0.8, P, 3), { tone: "faint" }));
  out.push(L([[4, 34], [4, 26], [4, 30]].map(([dx, w], i) => k.lineOnTop([label.x + dx + 2, label.y + 4 + i * 3.6], [label.x + dx + 2 + w, label.y + 4 + i * 3.6], 0.8, P)).join(""), { tone: "lo", free: true }));
  out.push(D([at([label.x + 2.4, label.y + 2.4, 0.8]), at([label.x + label.w - 2.4, label.y + label.d - 2.4, 0.8])], { size: 0.4 }));
  return out.join("");
}

function rails(yc) {
  const out = [];
  for (const y of [yc - 13, yc + 8]) {
    out.push(S(k.slabOf({ x: RAIL_FROM, y, w: RAIL_TO - RAIL_FROM, d: 5, r: 1 }, 0, 3, P, 3, 0.4), { tone: "mid" }));
    out.push(D([RAIL_FROM + 6, (RAIL_FROM + RAIL_TO) / 2, RAIL_TO - 6].map((x) => at([x, y + 2.5, 3])), { size: 0.4 }));
  }
  // left end stop
  out.push(S(k.slabOf({ x: RAIL_FROM - 5, y: yc - 16, w: 5, d: 32, r: 1.2 }, 0, 8, P, 3, 0.5), { tone: "mid" }));
  out.push(D([at([RAIL_FROM - 2.5, yc - 11, 8]), at([RAIL_FROM - 2.5, yc + 11, 8])], { size: 0.45 }));
  return out.join("");
}

function carriage(yc) {
  const plan = { ...CAR, y: yc - CAR.d / 2 };
  const out = [`<path class="iso-halo" d="${k.haloOf(k.insetPlan(plan, 3), CAR_Z, 0.1, P)}" style="filter:blur(4px)"/>`];
  // bushings riding each rail
  for (const y of [yc - 13, yc + 8]) {
    for (const x of [CAR.x + 2, CAR.x + CAR.w - 9]) out.push(S(k.slabOf({ x, y: y - 1.2, w: 7, d: 7.4, r: 1.2 }, 2, 2, P, 2), { tone: "mid", crease: "none" }));
  }
  out.push(S(k.slabOf(plan, CAR_Z + 1, CAR_TOP - CAR_Z - 1, P, 4, 0.6), { tone: "hi", crease: "lo" }));
  out.push(D([CAR.x + 4, CAR.x + CAR.w - 4].flatMap((x) => [at([x, plan.y + 4, CAR_TOP]), at([x, plan.y + plan.d - 4, CAR_TOP])]), { size: 0.45, tone: "lo" }));
  // weight block on the carriage: the position itself
  const block = { x: -9, y: yc - 9, w: 18, d: 18, r: 1.6 };
  out.push(S(k.slabOf(block, CAR_TOP, 9, P, 3, 0.5), { tone: "hi", crease: "lo" }));
  out.push(L(k.planOutline(k.insetPlan(block, 2.4), CAR_TOP + 9, P, 3), { tone: "faint" }));
  out.push(S(k.cylinder(0, yc, 3.2, CAR_TOP + 9, 2.2, P, 20), { tone: "mid" }));
  out.push(D([at([0, yc, CAR_TOP + 11.2])], { size: 0.5, tone: "hi" }));
  // index pointer reaching forward over the ruler
  out.push(S(k.slabOf({ x: -1.2, y: yc + CAR.d / 2 - 1, w: 2.4, d: 9, r: 0.6 }, CAR_TOP - 2, 1.4, P, 2), { tone: "hi", crease: "none" }));
  return out.join("");
}

function ruler(yc) {
  const ys = yc + 17.5;
  const strip = { x: X0 - 6, y: ys, w: SPAN + 12, d: 7, r: 1 };
  const out = [S(k.slabOf(strip, 0, 0.6, P, 3), { tone: "lo", crease: "none" })];
  const ticks = k.topTicks(X0, X0 + SPAN, SPAN / 20, 5, ys + 0.6, 0.6, [2, 3.8], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  out.push(D([at([strip.x + 2.2, ys + 3.5, 0.6]), at([strip.x + strip.w - 2.2, ys + 3.5, 0.6])], { size: 0.45 }));
  return out.join("");
}

function marker(yc) {
  // the Delta-Vega model hedge: a post standing in a shoe that slides along the ruler
  const ys = yc + 17.5;
  const out = [];
  out.push(S(k.slabOf({ x: -3.2, y: ys + 3.4, w: 6.4, d: 5, r: 1 }, 0.6, 2.2, P, 2, 0.3), { tone: "mid" }));
  out.push(S(k.cylinder(0, ys + 5.9, 1.1, 2.8, 11, P, 14), { tone: "mid", crease: "none" }));
  out.push(S(k.cylinder(0, ys + 5.9, 2.4, 13.8, 2.4, P, 18), { tone: "mid" }));
  return out.join("");
}

function gearbox(yc) {
  const plan = { ...GEAR, y: yc - GEAR.d / 2 };
  const out = [S(k.slabOf(plan, 0, GEAR_H, P, 3, 0.6), { tone: "mid", inner: L(k.sideSeam(plan, 4, P, 3), { tone: "faint" }) })];
  out.push(D(k.corners(plan, 2.6).map(([x, y]) => at([x, y, GEAR_H])), { size: 0.45 }));
  const [cx, cy] = [plan.x + plan.w / 2, yc];
  out.push(S(k.cylinder(cx, cy, KNOB_R + 1.2, GEAR_H, 1.4, P, 32), { tone: "lo" }));
  out.push(S(k.cylinder(cx, cy, KNOB_R, GEAR_H + 1.4, 5, P, 36), { tone: "mid" }));
  out.push(L(k.knurl(cx, cy, KNOB_R, GEAR_H + 1.4, GEAR_H + 6.4, 40, P), { tone: "lo" }));
  out.push(L(k.ring(cx, cy, KNOB_R - 1.6, GEAR_H + 6.4, P, 32), { tone: "faint" }));
  return out.join("");
}

const DAY_FROM = -112, DAY_TO = 68, DAY_Y = 63;
const dayX = (d) => DAY_FROM + (d / (EP.spot.length - 1)) * (DAY_TO - DAY_FROM);
function dayTrack() {
  const strip = { x: DAY_FROM - 6, y: DAY_Y, w: DAY_TO - DAY_FROM + 12, d: 8, r: 1.2 };
  const out = [S(k.slabOf(strip, 0, 0.8, P, 3), { tone: "lo", crease: "none" })];
  const ticks = k.topTicks(DAY_FROM, DAY_TO, (DAY_TO - DAY_FROM) / 60, 10, DAY_Y + 0.8, 0.8, [1.8, 3.8], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  out.push(D([at([strip.x + 2.4, DAY_Y + 4, 0.8]), at([strip.x + strip.w - 2.4, DAY_Y + 4, 0.8])], { size: 0.45 }));
  return out.join("");
}
function dayTab() {
  const out = [S(k.slabOf({ x: -3, y: DAY_Y + 4.6, w: 6, d: 5, r: 1 }, 0.8, 2.4, P, 2, 0.3), { tone: "mid" })];
  out.push(S(k.slabOf({ x: -0.7, y: DAY_Y + 0.6, w: 1.4, d: 4.4, r: 0.4 }, 2.2, 0.8, P, 2), { tone: "hi", crease: "none" }));
  return out.join("");
}

const knobCentre = (yc) => [GEAR.x + GEAR.w / 2, yc];
const knobPointer = (yc, h) => {
  const a = h * KNOB_TURNS * Math.PI * 2;
  const [x, y] = knobCentre(yc);
  return k.lineOnTop([x, y], [x + Math.sin(a) * (KNOB_R - 1.8), y - Math.cos(a) * (KNOB_R - 1.8)], GEAR_H + 6.4, P);
};

function dial() {
  const [x, y] = DIAL;
  const base = { x: x - 18, y: y - 18, w: 36, d: 36, r: 3 };
  const out = [S(k.slabOf(base, 0, 7, P, 4, 0.8), { tone: "mid" })];
  out.push(D(k.corners(base, 3.4).map(([px, py]) => at([px, py, 7])), { size: 0.45 }));
  out.push(S(k.cylinder(x, y, 7, 7, 3, P, 28), { tone: "mid" }));
  out.push(S(k.cylinder(x, y, 4, 10, DIAL_Z - 10, P, 24), { tone: "mid", crease: "none" }));
  out.push(L([16, 22].map((z) => k.sideArc(x, y, 4, z, P, 16)).join(""), { tone: "faint" }));
  out.push(S(k.cylinder(x, y, DIAL_R, DIAL_Z, DIAL_H, P, 72, 0.8), { tone: "hi", crease: "lo" }));
  out.push(L(k.knurl(x, y, DIAL_R, DIAL_TOP - 3.2, DIAL_TOP, 90, P, 0.3), { tone: "lo" }));
  out.push(L(k.sideArc(x, y, DIAL_R, DIAL_TOP - 3.2, P, 40), { tone: "faint" }));
  out.push(L(k.ring(x, y, DIAL_R - 2.2, DIAL_TOP, P, 72), { tone: "lo" }));
  const ticks = k.radialTicks(x, y, DIAL_R - 3, 50, 5, DIAL_TOP, [1.3, 2.9], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  out.push(S(k.slabOf({ x: x + DIAL_R - 1, y: y - 2.4, w: 5, d: 4.8, r: 1.2 }, DIAL_Z + 1.6, 4.6, P, 3), { tone: "mid" }));
  out.push(S(k.slabOf({ x: x + DIAL_R + 3.6, y: y - 3.2, w: 2.6, d: 6.4, r: 1.2 }, DIAL_Z + 0.8, 6.2, P, 3), { tone: "mid" }));
  out.push(L(k.ring(x, y, 1.7, DIAL_TOP, P, 16), { tone: "mid" }));
  return out.join("");
}

const needleAt = (turn, len) => {
  const a = turn * Math.PI * 2;
  const [x, y] = DIAL;
  return k.lineOnTop([x - Math.sin(a) * 3.6, y + Math.cos(a) * 3.6], [x + Math.sin(a) * len, y - Math.cos(a) * len], DIAL_TOP + 0.2, P);
};

function spotPost() {
  const [x, y] = SPOT;
  const out = [S(k.cylinder(x, y, 11, 0, 3, P, 40, 0.6), { tone: "mid" })];
  out.push(D(byDepth([[x - 7.5, y], [x + 7.5, y], [x, y - 7.5], [x, y + 7.5]]).map((p) => at([p[0], p[1], 3])), { size: 0.45 }));
  out.push(S(k.cylinder(x, y, 5, 3, 4, P, 28), { tone: "mid" }));
  out.push(S(k.cylinder(x, y, 2.6, 7, SPOT_Z1 + 4 - 7, P, 24), { tone: "mid", crease: "none", inner: L(k.sideArc(x, y, 2.6, spotZ(100), P, 16), { tone: "hi" }) }));
  out.push(S(k.cylinder(x, y, 3.6, SPOT_Z1 + 4, 2.4, P, 24), { tone: "mid" }));
  return out.join("");
}

function collar() {
  const [x, y] = SPOT;
  const plan = { x: x - 7, y: y - 7, w: 14, d: 14, r: 2.6 };
  const out = [S(k.slabOf(plan, -3, 6, P, 4, 0.6), { tone: "hi", crease: "lo", inner: L(k.sideSeam(plan, 0, P, 4), { tone: "faint" }) })];
  out.push(S(k.slabOf({ x: x - 1.4, y: y + 7, w: 2.8, d: 3, r: 0.8 }, -1.6, 3.2, P, 2), { tone: "mid", crease: "none" }));
  out.push(S(k.cylinder(x, y + 11.4, 2.4, -2.6, 5.2, P, 18), { tone: "mid" }));
  out.push(L(k.knurl(x, y + 11.4, 2.4, -2.6, 2.6, 16, P), { tone: "lo" }));
  return out.join("");
}

const pair = (name, yc, h) => [
  rails(yc),
  `<g data-part="${name}-carriage" transform="${k.translateAlong(P, [holdX(h), 0, 0])}">${carriage(yc)}</g>`,
  gearbox(yc),
  `<path data-part="${name}-knob" class="iso-line" data-tone="hi" data-free="start" d="${knobPointer(yc, h)}" style="stroke-width:0.9"/>`,
  ruler(yc),
  `<g data-part="${name}-marker" transform="${k.translateAlong(P, [holdX(h), 0, 0])}">${marker(yc)}</g>`,
];

const svg = k.figureSvg({
  width: WIDTH,
  height: HEIGHT,
  label:
    "A hedging bench on a plate. Two carriages ride on two pairs of rails: the front carriage is the agent's stock holding and the back carriage its holding of a longer-dated call, each read on a ruler from 0 to 1. A thin post on each ruler marks the Delta-Vega model hedge. A dial at the back counts cumulative trading cost, with one needle for the agent and one for Delta-Vega, and a collar on a post at the left rises and falls with the spot price.",
  body: [
    plate(),
    dial(),
    `<path data-part="dv-needle" class="iso-line" data-tone="mid" data-free="start" d="${needleAt(0, DIAL_R - 6)}" style="stroke-width:0.9"/>`,
    `<path data-part="rl-needle" class="iso-line" data-tone="lit" data-free="start" d="${needleAt(0, DIAL_R - 4)}" style="stroke-width:1.2"/>`,
    ...pair("option", PAIRS.option, EP.rl_h[0]),
    spotPost(),
    `<g data-part="collar" transform="${k.translateAlong(P, [0, 0, spotZ(EP.spot[0])])}">${collar()}</g>`,
    ...pair("stock", PAIRS.stock, EP.rl_s[0]),
    dayTrack(),
    `<g data-part="day-tab" transform="${k.translateAlong(P, [dayX(0), 0, 0])}">${dayTab()}</g>`,
  ],
});

const live = `
const P = ${JSON.stringify(P)};
const EP = ${JSON.stringify(EP)};
const X0 = ${X0}, SPAN = ${SPAN}, DIAL = ${JSON.stringify(DIAL)}, DIAL_R = ${DIAL_R}, DIAL_TOP = ${DIAL_TOP}, COST_PER_TURN = ${COST_PER_TURN};
const GEAR = ${JSON.stringify(GEAR)}, GEAR_H = ${GEAR_H}, KNOB_R = ${KNOB_R}, KNOB_TURNS = ${KNOB_TURNS}, PAIRS = ${JSON.stringify(PAIRS)};
const DAY_FROM = ${DAY_FROM}, DAY_TO = ${DAY_TO};
const SPOT_LO = ${SPOT_LO}, SPOT_HI = ${SPOT_HI}, SPOT_Z0 = ${SPOT_Z0}, SPOT_Z1 = ${SPOT_Z1};
const stage = document.querySelector(".iso-stage");
const svg = stage.querySelector("svg");
const part = (name) => svg.querySelector('[data-part="' + name + '"]');
const el = { sc: part("stock-carriage"), oc: part("option-carriage"), sm: part("stock-marker"), om: part("option-marker"),
  sk: part("stock-knob"), ok: part("option-knob"), collar: part("collar"), rl: part("rl-needle"), dv: part("dv-needle"), tab: part("day-tab") };
const readout = document.querySelector("[data-readout]");
const still = matchMedia("(prefers-reduced-motion: reduce)");
const DAYS = EP.spot.length - 1;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const holdX = (h) => X0 + clamp(h, 0, 1) * SPAN;
const spotZ = (s) => SPOT_Z0 + ((s - SPOT_LO) / (SPOT_HI - SPOT_LO)) * (SPOT_Z1 - SPOT_Z0);
const sample = (arr, d) => { const i = Math.floor(clamp(d, 0, DAYS)); const j = Math.min(DAYS, i + 1); const f = clamp(d, 0, DAYS) - i; return arr[i] + (arr[j] - arr[i]) * f; };
const needleAt = (turn, len) => { const a = turn * Math.PI * 2; const [x, y] = DIAL; return lineOnTop([x - Math.sin(a) * 3.6, y + Math.cos(a) * 3.6], [x + Math.sin(a) * len, y - Math.cos(a) * len], DIAL_TOP + 0.2, P); };
const knobPointer = (yc, h) => { const a = h * KNOB_TURNS * Math.PI * 2; const x = GEAR.x + GEAR.w / 2, y = yc; return lineOnTop([x, y], [x + Math.sin(a) * (KNOB_R - 1.8), y - Math.cos(a) * (KNOB_R - 1.8)], GEAR_H + 6.4, P); };
const keys = ["rl_s", "rl_h", "dv_s", "dv_h", "spot", "rl_cost", "dv_cost"];
const now = {}; keys.forEach((key) => (now[key] = EP[key][0]));
let day = 0, target = 0, frame = 0, last = 0, clock = 0, touring = true, visible = false, idleTimer = 0;
const PER_DAY = 0.42, HOLD = 2.4;
const tourAt = (t) => { const cycle = DAYS * PER_DAY + HOLD; const u = t % cycle; return Math.min(DAYS, u / PER_DAY); };
function draw() {
  el.sc.setAttribute("transform", translateAlong(P, [holdX(now.rl_s), 0, 0]));
  el.oc.setAttribute("transform", translateAlong(P, [holdX(now.rl_h), 0, 0]));
  el.sm.setAttribute("transform", translateAlong(P, [holdX(now.dv_s), 0, 0]));
  el.om.setAttribute("transform", translateAlong(P, [holdX(now.dv_h), 0, 0]));
  el.sk.setAttribute("d", knobPointer(PAIRS.stock, now.rl_s));
  el.ok.setAttribute("d", knobPointer(PAIRS.option, now.rl_h));
  el.collar.setAttribute("transform", translateAlong(P, [0, 0, spotZ(now.spot)]));
  el.rl.setAttribute("d", needleAt(now.rl_cost / COST_PER_TURN, DIAL_R - 4));
  el.dv.setAttribute("d", needleAt(now.dv_cost / COST_PER_TURN, DIAL_R - 6));
  el.tab.setAttribute("transform", translateAlong(P, [DAY_FROM + (day / DAYS) * (DAY_TO - DAY_FROM), 0, 0]));
  const n = Math.round(day);
  const text = "day " + n + " · S " + now.spot.toFixed(1) + " · hold " + now.rl_s.toFixed(2) + " / " + now.rl_h.toFixed(2) + " · cost " + now.rl_cost.toFixed(2);
  if (readout.textContent !== text) readout.textContent = text;
  stage.setAttribute("aria-valuenow", String(n));
  stage.setAttribute("aria-valuetext", text);
}
function tick(t) {
  const dt = last ? Math.min((t - last) / 1000, 1 / 30) : 1 / 60;
  last = t;
  const calm = still.matches;
  if (touring) { clock += dt; target = tourAt(clock); }
  day = calm ? target : day + (target - day) * (1 - Math.exp(-dt / 0.12));
  if (Math.abs(target - day) < 0.002) day = target;
  let moving = Math.abs(target - day) > 0;
  for (const key of keys) {
    const want = sample(EP[key], day);
    now[key] = calm ? want : now[key] + (want - now[key]) * (1 - Math.exp(-dt / 0.16));
    if (Math.abs(want - now[key]) < 1e-4) now[key] = want; else moving = true;
  }
  draw();
  frame = visible && (touring || moving) ? requestAnimationFrame(tick) : 0;
}
const run = () => { if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
const steer = (next) => { touring = false; target = clamp(next, 0, DAYS); clearTimeout(idleTimer); idleTimer = setTimeout(() => { touring = !still.matches; clock = target * PER_DAY; run(); }, 4000); run(); };
new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; if (visible) run(); }, { rootMargin: "120px 0px" }).observe(stage);
if (still.matches) { touring = false; target = day = DAYS; keys.forEach((key) => (now[key] = EP[key][DAYS])); }
stage.addEventListener("pointermove", (event) => {
  const box = svg.getBoundingClientRect();
  steer(clamp((event.clientX - box.left) / box.width, 0, 1) * DAYS);
});
stage.addEventListener("keydown", (event) => {
  let to = null;
  if (event.key === "ArrowRight" || event.key === "ArrowUp") to = Math.round(target) + 1;
  if (event.key === "ArrowLeft" || event.key === "ArrowDown") to = Math.round(target) - 1;
  if (event.key === "PageUp") to = Math.round(target) + 5;
  if (event.key === "PageDown") to = Math.round(target) - 5;
  if (event.key === "Home") to = 0;
  if (event.key === "End") to = DAYS;
  if (to === null) return;
  event.preventDefault();
  steer(to);
});
draw();
`;

const pct = (v) => `${+(v * 100).toFixed(2)}%`;
const card = k.plateHtml({
  fig: "Fig 1",
  title: "Hedging bench",
  hint: "Hover to scrub days",
  readout: `day 0 · S ${EP.spot[0].toFixed(1)} · hold ${EP.rl_s[0].toFixed(2)} / ${EP.rl_h[0].toFixed(2)} · cost 0.00`,
  keys: [
    { mark: "raised", label: "Carriages: the agent's holdings, stock in front, 120-day call behind" },
    { mark: "edge", label: "Posts on the rulers: the Delta-Vega model hedge" },
    { mark: "lit", label: "Dial: the agent's total trading cost (grey needle: Delta-Vega)" },
    { mark: "flat", label: "Collar: spot price; tab on the front track: day 0 to 60" },
  ],
  caption:
    `One test episode the agent never saw in training (path ${EP.episode}, costs ${EP.cost_stock * 1e4} bp on stock and ${pct(EP.cost_option)} on the option). ` +
    `The book is short a 60-day at-the-money call. Each day the agent sets how much stock and how much of a 120-day call to hold, between 0 and 1. ` +
    `Where a carriage sits off its post, the agent has chosen not to pay to trade all the way to the model hedge. One dial turn is ${COST_PER_TURN} of cost, ` +
    `and over this path the agent paid ${EP.rl_cost[EP.rl_cost.length - 1].toFixed(2)} against ${EP.dv_cost[EP.dv_cost.length - 1].toFixed(2)} for Delta-Vega. ` +
    `It also ended with a lower P&L here (${EP.rl_pnl[EP.rl_pnl.length - 1].toFixed(2)} against ${EP.dv_pnl[EP.dv_pnl.length - 1].toFixed(2)}); the gain shows up across 10,000 paths, not on every one.`,
  body: `<div class="iso-stage" tabindex="0" role="slider" aria-label="Hedging bench: arrow keys step through the days of the episode" aria-valuemin="0" aria-valuemax="${EP.spot.length - 1}" aria-valuenow="0">${svg}</div>`,
});

const script = kitScript() + live;
writeFileSync(join(HERE, "figure.html"), card);
writeFileSync(join(HERE, "figure.js"), script);
const page = join(HERE, "..", theme === "dark" ? "hedging-bench-dark.html" : "hedging-bench.html");
writeFileSync(page, k.pageHtml({ title: "Hedging bench", theme, body: card, script, width: 700 }));
console.log("wrote", page);
