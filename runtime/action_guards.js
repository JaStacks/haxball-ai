/**
 * Optional live-play assists — OFF by default.
 * Set ACTION_GUARDS=1 to enable scripted chase/defend/attack overrides.
 * Default: pass through the neural policy unchanged.
 */

const { RED } = require("./obs");
const { isGoalOpen } = require("./finish_assist");

const GOAL_HALF_WIDTH = 85;
const BALL_DIST = 34;
const KICK_RANGE = 58;
const SHOOT_RANGE = 260;
const THREAT_X = 120;
const STUCK_SPEED = 0.12;
const FREEZE_MOVE = 2.5;
const HOME_OFFSET = 85;
const INTERCEPT_FRAC = 0.55;
const KICK_SUPPRESS_DIST = 55;

function clampDir(v) {
  if (v > 0) return 1;
  if (v < 0) return -1;
  return 0;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function worldToPolicyDir(team, wx, wy, flipY) {
  const sx = team === RED ? 1 : -1;
  let dx = 0;
  let dy = 0;
  if (wx) dx = sx * wx;
  if (wy) dy = flipY ? -wy : wy;
  return { dx: clampDir(dx), dy: clampDir(dy) };
}

function ownGoalX(team, goalX) {
  return team === RED ? -goalX : goalX;
}

function opponentGoalX(team, goalX) {
  return team === RED ? goalX : -goalX;
}

function isThreatened(ballX, team, threatX = THREAT_X) {
  return team === RED ? ballX < threatX : ballX > -threatX;
}

function inAttackingThird(x, team) {
  return team === RED ? x > -80 : x < 80;
}

function defendHomeX(team, goalX) {
  const gx = ownGoalX(team, goalX);
  return team === RED ? gx + HOME_OFFSET : gx - HOME_OFFSET;
}

function defendTarget(ball, team, goalX) {
  const gx = ownGoalX(team, goalX);
  const threatened = isThreatened(ball.x, team);
  if (threatened) {
    return {
      x: gx + INTERCEPT_FRAC * (ball.x - gx),
      y: INTERCEPT_FRAC * ball.y,
    };
  }
  return {
    x: defendHomeX(team, goalX),
    y: clamp(ball.y, -160, 160),
  };
}

function steerTowardPoint(out, self, tx, ty, team, flipY) {
  const wx = clampDir(tx - self.x);
  const wy = clampDir(ty - self.y);
  const steer = worldToPolicyDir(team, wx, wy, flipY);
  if (steer.dx) out.dx = steer.dx;
  if (steer.dy) out.dy = steer.dy;
  return out;
}

function steerTowardBall(out, self, ball, team, flipY) {
  return steerTowardPoint(out, self, ball.x, ball.y, team, flipY);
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

function applyScriptedGuards(action, self, ball, team, goalX, config, state, opp = null) {
  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  const speed = Math.hypot(self.vx || 0, self.vy || 0);
  const out = { ...action };
  const flipY = !!config.flipY;
  const targetX = opponentGoalX(team, goalX);
  const hasBall = dist < BALL_DIST;
  const attacking = inAttackingThird(ball.x, team) || inAttackingThird(self.x, team);
  const threatened = isThreatened(ball.x, team);
  const freezeTicks = trackFreeze(self, state);
  let mode = "neutral";

  if (threatened && !hasBall) {
    mode = "defend";
    const spot = defendTarget(ball, team, goalX);
    steerTowardPoint(out, self, spot.x, spot.y, team, flipY);
    out.kick = dist < KICK_RANGE;
  } else if (hasBall && attacking) {
    mode = "attack";
    const wx = clampDir(targetX - ball.x) || clampDir(targetX - self.x);
    const wy = Math.abs(ball.y) > 12 ? clampDir(-ball.y) : 0;
    const steer = worldToPolicyDir(team, wx, wy, flipY);
    if (steer.dx) out.dx = steer.dx;
    if (steer.dy) out.dy = steer.dy;
    const goalDist = Math.hypot(ball.x - targetX, ball.y);
    const mouthAligned = Math.abs(ball.y) < GOAL_HALF_WIDTH + 15;
    const openGoal = isGoalOpen(ball, opp || { x: 0, y: 0 }, team, goalX);
    out.kick =
      (openGoal && mouthAligned && goalDist < SHOOT_RANGE) ||
      (openGoal && goalDist < 150) ||
      (dist < KICK_RANGE && goalDist < SHOOT_RANGE * 0.85 && mouthAligned);
  } else if (hasBall) {
    mode = "attack";
    const wx = clampDir(targetX - self.x);
    if (wx) {
      const steer = worldToPolicyDir(team, wx, 0, flipY);
      if (steer.dx) out.dx = steer.dx;
    }
    if (dist < KICK_RANGE) out.kick = true;
  } else if (!threatened) {
    mode = "chase";
    steerTowardBall(out, self, ball, team, flipY);
    if (dist > KICK_SUPPRESS_DIST) out.kick = false;
  } else {
    mode = "defend_clear";
    steerTowardPoint(out, self, targetX, ball.y, team, flipY);
    if (dist < KICK_RANGE) out.kick = true;
  }

  const wantsMove = out.dx !== 0 || out.dy !== 0;
  if (wantsMove && speed < STUCK_SPEED) {
    state.stuckTicks = (state.stuckTicks || 0) + 1;
  } else if (speed >= STUCK_SPEED) {
    state.stuckTicks = 0;
  }

  if (mode === "chase" && (freezeTicks >= 2 || state.stuckTicks >= 2) && dist > 20) {
    applyFlank(out, self, ball, flipY, state);
  }

  state.lastMode = mode;
  return out;
}

/**
 * Default: return policy action unchanged (model drives the bot).
 * ACTION_GUARDS=1 enables scripted chase/defend/attack overrides.
 */
function applyActionGuards(action, self, ball, team, goalX, config = {}, state = {}, opp = null) {
  if (!config.actionGuards) {
    return { ...action };
  }
  return applyScriptedGuards(action, self, ball, team, goalX, config, state, opp);
}

function resetGuardState(state = {}) {
  state.stuckTicks = 0;
  state.freezeTicks = 0;
  state.flankDir = 0;
  state.lastX = null;
  state.lastY = null;
  state.lastMode = null;
}

module.exports = {
  applyActionGuards,
  resetGuardState,
  worldToPolicyDir,
  ownGoalX,
  opponentGoalX,
  defendTarget,
  isThreatened,
  steerTowardBall,
};
