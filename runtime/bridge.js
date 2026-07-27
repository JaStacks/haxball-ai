/**
 * Bridge — orchestrates host state reader, policy inference, and player CDP input.
 *
 * Flow:
 *   host (stdout JSON) -> buildObs -> policy.act -> player (stdin JSON actions)
 *
 * Optional: USE_TORCH_INFERENCE=1 uses Python WS server instead of policy.json
 */

const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");
const readline = require("readline");
const WebSocket = require("ws");

const { buildObs, RED, BLUE } = require("./obs");
const { act, loadPolicy, watchPolicy } = require("./policy");
const { LiveRecorder } = require("./recorder");
const { scoreTickRewards } = require("./rewards");
const { TickStoreClient } = require("./tick_store_client");
const { applyPlayAssist, resetPlayState } = require("./play_assist");
const { applyChaseAssist } = require("./chase_assist");
const { applyFinishAssist } = require("./finish_assist");
const { applyOwnGoalGuard } = require("./own_goal_guard");
const { applyActionGuards } = require("./action_guards");

function loadEnv() {
  const envPath = path.join(__dirname, "..", ".env");
  try {
    for (const line of fs.readFileSync(envPath, "utf8").split("\n")) {
      const m = line.match(/^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/);
      if (!m || process.env[m[1]] !== undefined) continue;
      let val = m[2];
      if (val.length >= 2 && (val[0] === '"' || val[0] === "'") && val[val.length - 1] === val[0]) {
        val = val.slice(1, -1);
      }
      process.env[m[1]] = val;
    }
  } catch {
    /* no .env */
  }
}

loadEnv();

const CONFIG = {
  flipY: process.env.FLIP_Y === "1",
  botTeam: parseInt(process.env.BOT_TEAM || "2", 10),
  useTorch: process.env.USE_TORCH_INFERENCE === "1",
  inferenceWs: process.env.INFERENCE_WS || "ws://127.0.0.1:8000",
  tickStoreWs: process.env.TICK_STORE_WS || "",
  recordLive: process.env.RECORD_LIVE === "1",
  // Optional smoothing: reuse last action for N bridge ticks.
  // Helps sampled policies feel less jittery. 0/1 disables.
  actionHoldTicks: parseInt(process.env.ACTION_HOLD_TICKS || "0", 10),
  debug: process.env.DEBUG === "1",
  // Assists OFF by default — raw policy only. Set PLAY_ASSIST=1 / CHASE_ASSIST=1 / FINISH_ASSIST=1 to enable.
  playAssist: process.env.PLAY_ASSIST === "1",
  chaseAssist: process.env.CHASE_ASSIST === "1",
  finishAssist: process.env.FINISH_ASSIST === "1",
  actionGuards: process.env.ACTION_GUARDS === "1",
};

let policy = null;
let ws = null;
let wsPending = null;

function actionToBins(action) {
  return [action.dx + 1, action.dy + 1, action.kick ? 1 : 0];
}

function actionToKeys(action, team) {
  const sx = team === RED ? 1 : -1;
  const dx = sx * action.dx;
  const dy = CONFIG.flipY ? -action.dy : action.dy;
  return {
    up: dy < 0,
    down: dy > 0,
    left: dx < 0,
    right: dx > 0,
    kick: action.kick,
  };
}

function inferLocal(obs) {
  return act(obs);
}

function applyAssists(action, self, ball, opp, team, goalX, playState, guardState) {
  let out = action;
  if (CONFIG.playAssist) {
    out = applyPlayAssist(out, self, ball, team, goalX, CONFIG, playState, opp);
  } else if (CONFIG.chaseAssist) {
    out = applyChaseAssist(out, self, ball, team, CONFIG);
  }
  if (CONFIG.finishAssist) {
    out = applyFinishAssist(out, self, ball, opp, team, goalX, CONFIG);
  }
  out = applyOwnGoalGuard(out, self, ball, team, goalX, CONFIG);
  if (CONFIG.actionGuards) {
    out = applyActionGuards(out, self, ball, team, goalX, CONFIG, guardState, opp);
  }
  return out;
}

function inferTorch(obs, tickId) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      reject(new Error("Torch inference WS not connected"));
      return;
    }
    if (wsPending) {
      reject(new Error("Previous inference still pending"));
      return;
    }
    const timeout = setTimeout(() => {
      wsPending = null;
      reject(new Error("Inference timeout"));
    }, 500);
    wsPending = { tickId, resolve, reject, timeout };
    ws.send(JSON.stringify({ tick_id: tickId, obs }));
  });
}

function connectTorch() {
  ws = new WebSocket(CONFIG.inferenceWs);
  ws.on("message", (raw) => {
    const data = JSON.parse(raw.toString());
    if (!wsPending || data.tick_id !== wsPending.tickId) return;
    clearTimeout(wsPending.timeout);
    const { resolve } = wsPending;
    wsPending = null;
    resolve({ dx: data.dx, dy: data.dy, kick: data.kick, rocket: false });
  });
  ws.on("error", (e) => console.error("WS error:", e.message));
  return new Promise((resolve) => {
    ws.on("open", resolve);
  });
}

async function main() {
  if (!CONFIG.useTorch) {
    try {
      policy = loadPolicy();
      watchPolicy((p) => {
        policy = p;
        console.log(`Reloaded policy: ${p.name || "bot"}`);
      });
      console.log(`Loaded policy: ${policy.name || "bot"}`);
      const assists = [
        CONFIG.playAssist && "play",
        !CONFIG.playAssist && CONFIG.chaseAssist && "chase",
        CONFIG.finishAssist && "finish",
        CONFIG.actionGuards && "guards",
      ].filter(Boolean);
      console.log(
        assists.length
          ? `Assists on: ${assists.join(", ")}`
          : "Pure policy mode — model actions only"
      );
    } catch (e) {
      console.error("Missing runtime/policy.json — run: python -m export.export_policy");
      process.exit(1);
    }
  } else {
    await connectTorch();
    console.log("Connected to Torch inference WS");
  }

  console.log("Starting host + player browsers (first launch can take ~30s)...");

  const recording = CONFIG.recordLive || !!CONFIG.tickStoreWs;
  const recorder = new LiveRecorder({
    enabled: recording,
    botTeam: CONFIG.botTeam,
    localJsonl: CONFIG.recordLive,
  });
  const tickStore = CONFIG.tickStoreWs ? new TickStoreClient(CONFIG.tickStoreWs) : null;
  if (tickStore) tickStore.connect();

  const host = spawn("node", [path.join(__dirname, "host", "host.js")], {
    stdio: ["ignore", "pipe", "inherit"],
    env: process.env,
  });

  const player = spawn("node", [path.join(__dirname, "player", "player.js")], {
    stdio: ["pipe", "inherit", "inherit"],
    env: process.env,
  });

  host.on("exit", (code, signal) => {
    if (code !== 0 && code !== null) {
      console.error(`Host exited with code ${code}${signal ? ` (${signal})` : ""}`);
    }
    recorder.close();
    if (tickStore) tickStore.close(recorder.episode, recorder.tickCount);
    player.kill();
    process.exit(code || 0);
  });

  const rl = readline.createInterface({ input: host.stdout });
  let roomJoined = false;
  let tickLogged = false;
  let debugTicks = 0;
  let lastScores = { red: 0, blue: 0 };

  let lastBallX = null;
  let heldAction = null;
  let holdLeft = 0;
  const playState = {};
  const guardState = {};
  resetPlayState(playState);

  rl.on("line", async (line) => {
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      return;
    }

    if (msg.type === "host_ready") {
      console.log("Host ready — creating private room...");
    }

    if (msg.type === "room_link" && !roomJoined) {
      roomJoined = true;
      player.stdin.write(JSON.stringify({ type: "join", url: msg.url, password: msg.password }) + "\n");
      console.log(`Room: ${msg.url} | password: ${msg.password || "(none)"}`);
      console.log("1) Bot Chrome will auto-join that room.");
      console.log("2) You join the SAME link in your browser (opposite team).");
      console.log("3) Start the match — bot only moves once the game is running.");
    }

    if (msg.type === "player_join") {
      const role = msg.role ? ` ${msg.role}` : "";
      console.log(`Player joined:${role} ${msg.name || msg.id} (team ${msg.team})`);
    }

    if (msg.type === "game_start") {
      lastScores = { red: 0, blue: 0 };
      lastBallX = null;
      heldAction = null;
      holdLeft = 0;
      resetPlayState(playState);
      Object.keys(guardState).forEach((k) => delete guardState[k]);
      recorder.onGameStart();
      if (tickStore) tickStore.onGameStart(recorder.episode);
      console.log("Game started — bot should move now.");
    }

    if (msg.type === "team_goal") {
      lastScores = msg.scores || lastScores;
      recorder.onTeamGoal(msg.team, lastScores);
      if (tickStore) tickStore.onTeamGoal(recorder.episode, msg.team, lastScores);
    }

    if (msg.type === "game_stop") {
      const scores = msg.scores || lastScores;
      recorder.onGameStop(scores);
      if (tickStore) {
        const botGoals = CONFIG.botTeam === RED ? scores.red : scores.blue;
        const oppGoals = CONFIG.botTeam === RED ? scores.blue : scores.red;
        tickStore.onGameStop(
          recorder.episode,
          scores,
          CONFIG.botTeam,
          botGoals,
          oppGoals,
          recorder.tickCount
        );
      }
      console.log(`Game over — red ${scores.red} : ${scores.blue} blue`);
    }

    if (msg.type === "tick" && msg.bot) {
      if (!tickLogged) {
        tickLogged = true;
        console.log("Receiving game ticks — sending keyboard input to bot browser.");
      }
      const team = msg.bot.team || CONFIG.botTeam;
      const self = { x: msg.bot.x, y: msg.bot.y, vx: msg.bot.vx, vy: msg.bot.vy };
      const ball = msg.ball;
      const opp = msg.opp || { x: 0, y: 0, vx: 0, vy: 0 };
      const obs = buildObs(self, ball, opp, team, CONFIG, policy || loadPolicy());

      let action;
      const holdN = Math.max(0, CONFIG.actionHoldTicks | 0);
      if (holdN > 1 && heldAction && holdLeft > 0) {
        action = heldAction;
        holdLeft -= 1;
      } else {
        try {
          action = CONFIG.useTorch ? await inferTorch(obs, msg.tick_id) : inferLocal(obs);
        } catch (e) {
          console.error("Inference error:", e.message);
          return;
        }
        heldAction = action;
        holdLeft = Math.max(0, holdN - 1);
      }

      const goalX = (policy || loadPolicy()).goal_x || 370;
      action = applyAssists(action, self, ball, opp, team, goalX, playState, guardState);
      const keys = actionToKeys(action, team);
      if (CONFIG.debug && ++debugTicks % 15 === 0) {
        const tbx = Math.sign(ball.x - self.x);
        const tby = Math.sign(ball.y - self.y);
        const wdx = keys.right ? 1 : keys.left ? -1 : 0;
        const wdy = keys.down ? 1 : keys.up ? -1 : 0;
        const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
        console.log(
          `bot@${self.x.toFixed(0)},${self.y.toFixed(0)} ball@${ball.x.toFixed(0)},${ball.y.toFixed(0)} ` +
            `dist=${dist.toFixed(0)} move(${wdx},${wdy}) kick=${keys.kick} ` +
            (wdx === tbx && wdy === tby ? "TOWARD" : "OFF")
        );
      }
      const rewards = scoreTickRewards(self, ball, team, goalX, lastBallX);
      lastBallX = ball.x;

      const tickPayload = {
        tick_id: msg.tick_id,
        bot: { x: self.x, y: self.y, vx: self.vx, vy: self.vy, team },
        opp: { x: opp.x, y: opp.y, vx: opp.vx || 0, vy: opp.vy || 0 },
        ball: { x: ball.x, y: ball.y, vx: ball.vx || 0, vy: ball.vy || 0 },
        obs,
        bins: actionToBins(action),
        scores: msg.scores || lastScores,
        rewards,
      };
      recorder.onTick(tickPayload);
      if (tickStore) tickStore.onTick(tickPayload);
      player.stdin.write(JSON.stringify({ type: "action", ...keys }) + "\n");
    }
  });

  process.on("SIGINT", () => {
    recorder.close();
    if (tickStore) tickStore.close(recorder.episode, recorder.tickCount);
    host.kill();
    player.kill();
    process.exit(0);
  });
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
