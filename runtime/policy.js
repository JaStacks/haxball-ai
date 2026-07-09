/** MLP policy forward pass from policy.json — ported from HaxballGym headless-bot. */

const fs = require("fs");
const path = require("path");

const POLICY_PATH = path.join(__dirname, "policy.json");

function resolvePolicyPath() {
  return POLICY_PATH;
}

let policyPath = resolvePolicyPath();
let P = null;

function linear(x, layer) {
  const out = new Array(layer.b.length);
  for (let i = 0; i < out.length; i++) {
    let sum = layer.b[i];
    const row = layer.w[i];
    for (let j = 0; j < x.length; j++) sum += row[j] * x[j];
    out[i] = sum;
  }
  return out;
}

const tanh = (a) => a.map(Math.tanh);
const argmax = (a) => a.reduce((best, v, i, arr) => (v > arr[best] ? i : best), 0);

function softmax(logits, temperature = 1.0) {
  const t = Math.max(1e-6, temperature);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i] / t);
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(logits[i] / t - max);
    exps[i] = v;
    sum += v;
  }
  if (sum <= 0) return exps.map(() => 1 / exps.length);
  for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  return exps;
}

function sampleCategorical(probs) {
  let r = Math.random();
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

function loadPolicy(customPath) {
  policyPath = customPath || resolvePolicyPath();
  P = JSON.parse(fs.readFileSync(policyPath, "utf8"));
  return P;
}

function getPolicy() {
  if (!P) loadPolicy();
  return P;
}

function act(obs) {
  const policy = getPolicy();
  let h = tanh(linear(obs, policy.trunk0));
  h = tanh(linear(h, policy.trunk2));
  const mode = (process.env.POLICY_MODE || "argmax").toLowerCase();
  const temp = parseFloat(process.env.POLICY_TEMP || "1.0");
  const lx = linear(h, policy.head_x);
  const ly = linear(h, policy.head_y);
  const lk = linear(h, policy.head_k);

  const sx = mode === "sample" ? sampleCategorical(softmax(lx, temp)) : argmax(lx);
  const sy = mode === "sample" ? sampleCategorical(softmax(ly, temp)) : argmax(ly);
  const kickVal = mode === "sample" ? sampleCategorical(softmax(lk, temp)) : argmax(lk);
  return {
    dx: sx - 1,
    dy: sy - 1,
    kick: kickVal >= 1,
    rocket: kickVal === 2,
  };
}

function watchPolicy(onReload) {
  try {
    fs.watchFile(policyPath, { interval: 1000 }, () => {
      try {
        loadPolicy(policyPath);
        if (onReload) onReload(P);
      } catch (e) {
        console.warn("policy reload failed:", e.message);
      }
    });
  } catch {
    /* watch unsupported */
  }
}

module.exports = { act, loadPolicy, getPolicy, watchPolicy };
