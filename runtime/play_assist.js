/**
 * Open-play assist — chase and attack by default; hold the line only in our third.
 * ON by default (PLAY_ASSIST=0 to disable).
 */

const {
  defendTarget,
  steerTowardBall,
  worldToPolicyDir,
  opponentGoalX,
} = require("./action_guards");

const BALL_DIST = 34;
const KICK_RANGE = 58;
const KICK_SUPPRESS_DIST = 55;
const DRIBBLE_KICK_RANGE = 44;
const STUCK_SPEED = 0.12;
const FREEZE_MOVE = 2.5;
const DEFENSIVE_LINE = 80;

function clampDir(v) {
  if (v > 0) return 1;
  if (v < 0) return -1;
  return 0;
}

function inOwnDefensiveThird(x, team) {
  return team === 1 ? x < -DEFENSIVE_LINE : x > DEFENSIVE_LINE;
}

function inOpponentHalf(x, team) {
  return team === 1 ? x > 0 : x < 0;
}

function canContestBall(self, ball, opp) {
  const distSelf = Math.hypot(ball.x - self.x, ball.y - self.y);
  const distOpp = Math.hypot(ball.x - opp.x, ball.y - opp.y);
  return distSelf <= distOpp + 12;
}

function steerTowardPoint(out, self, tx, ty, team, flipY) {
  const wx = clampDir(tx - self.x);
  const wy = clampDir(ty - self.y);
  const steer = worldToPolicyDir(team, wx, wy, flipY);
  if (steer.dx) out.dx = steer.dx;
  if (steer.dy) out.dy = steer.dy;
  return out;
}

function trackFreeze(self, state) {
  const lx = state.lastX ?? self.x;
  const ly = state.lastY ?? self.y;
  const moved = Math.hypot(self.x - lx, self.y - ly);
  if (moved < FREEZE_MOVE) {
    state.freezeTicks = (state.freezeTicks || 0) + 1;
  } else {
    state.freezeTicks = 0;
    state.flankDir = 0;
  }
  state.lastX = self.x;
  state.lastY = self.y;
  return state.freezeTicks || 0;
}

function applyFlank(out, self, ball, flipY, state) {
  const towardY = clampDir(ball.y - self.y);
  let dy = towardY;
  if (!dy) {
    state.flankDir = state.flankDir || 1;
    dy = state.flankDir;
  }
  out.dy = flipY ? -dy : dy;
  return out;
}

function carryTowardGoal(out, self, ball, team, goalX, flipY) {
  const targetX = opponentGoalX(team, goalX);
  const wx = clampDir(targetX - ball.x) || clampDir(targetX - self.x);
  const wy = Math.abs(ball.y) > 12 ? clampDir(-ball.y) : 0;
  const steer = worldToPolicyDir(team, wx, wy, flipY);
  if (steer.dx) out.dx = steer.dx;
  if (steer.dy) out.dy = steer.dy;
  return out;
}

function applyChase(out, self, ball, team, flipY, state) {
  steerTowardBall(out, self, ball, team, flipY);
  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  if (dist > KICK_SUPPRESS_DIST) out.kick = false;

  const speed = Math.hypot(self.vx || 0, self.vy || 0);
  const freezeTicks = trackFreeze(self, state);
  const wantsMove = out.dx !== 0 || out.dy !== 0;
  if (wantsMove && speed < STUCK_SPEED) {
    state.stuckTicks = (state.stuckTicks || 0) + 1;
  } else if (speed >= STUCK_SPEED) {
    state.stuckTicks = 0;
  }
  if ((freezeTicks >= 2 || state.stuckTicks >= 2) && dist > 20) {
    applyFlank(out, self, ball, flipY, state);
  }
  return out;
}

/**
 * Attack-first open play: carry → chase → defend (only deep in our third).
 */
function applyPlayAssist(action, self, ball, team, goalX, config = {}, state = {}, opp = null) {
  if (config.playAssist === false) {
    return { ...action };
  }

  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  const hasBall = dist < BALL_DIST;
  const flipY = !!config.flipY;
  const out = { ...action };
  const targetX = opponentGoalX(team, goalX);
  const goalDist = Math.hypot(ball.x - targetX, ball.y);
  const oppPos = opp || { x: -targetX, y: 0 };
  let mode = "neutral";

  if (hasBall) {
    mode = "carry";
    carryTowardGoal(out, self, ball, team, goalX, flipY);
    if (goalDist > 200) {
      out.kick = dist < DRIBBLE_KICK_RANGE;
    } else {
      out.kick = false;
    }
  } else if (inOpponentHalf(ball.x, team) || canContestBall(self, ball, oppPos)) {
    mode = "chase";
    applyChase(out, self, ball, team, flipY, state);
  } else if (inOwnDefensiveThird(ball.x, team)) {
    mode = "defend";
    const spot = defendTarget(ball, team, goalX);
    steerTowardPoint(out, self, spot.x, spot.y, team, flipY);
    out.kick = dist < KICK_RANGE;
  } else {
    mode = "chase";
    applyChase(out, self, ball, team, flipY, state);
  }

  state.lastMode = mode;
  return out;
}

function resetPlayState(state = {}) {
  state.stuckTicks = 0;
  state.freezeTicks = 0;
  state.flankDir = 0;
  state.lastX = null;
  state.lastY = null;
  state.lastMode = null;
}

module.exports = {
  applyPlayAssist,
  resetPlayState,
  carryTowardGoal,
  inOwnDefensiveThird,
  inOpponentHalf,
};
