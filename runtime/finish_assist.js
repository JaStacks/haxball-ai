/**
 * Lightweight finish assist — steers toward an open goal and shoots when clear.
 * ON by default (FINISH_ASSIST=0 to disable). Does not replace chase/defend like ACTION_GUARDS.
 */

const { RED } = require("./obs");
const { isOwnGoalKickDanger } = require("./own_goal_guard");

const GOAL_HALF_WIDTH = 85;
const PLAYER_RADIUS = 15;
const BALL_DIST = 34;
const KICK_RANGE = 58;
const SHOOT_RANGE = 300;
const BLOCK_OPEN = 0.18;

function clampDir(v) {
  if (v > 0) return 1;
  if (v < 0) return -1;
  return 0;
}

function worldToPolicyDir(team, wx, wy, flipY) {
  const sx = team === RED ? 1 : -1;
  let dx = 0;
  let dy = 0;
  if (wx) dx = sx * wx;
  if (wy) dy = flipY ? -wy : wy;
  return { dx: clampDir(dx), dy: clampDir(dy) };
}

function betweenBallAndGoal(ball, player, goal) {
  const gx = goal[0] - ball[0];
  const gy = goal[1] - ball[1];
  const gLenSq = gx * gx + gy * gy;
  if (gLenSq < 1e-6) return false;
  const t = ((player[0] - ball[0]) * gx + (player[1] - ball[1]) * gy) / gLenSq;
  return t > 0.04 && t < 0.96;
}

function relativeAngle(ball, target, centerAngle) {
  const a = Math.atan2(target[1] - ball[1], target[0] - ball[0]);
  let d = a - centerAngle;
  d = ((d + Math.PI) % (2 * Math.PI)) - Math.PI;
  return d;
}

function angleCoverageFraction(ball, player, goalX, defendingRed) {
  const gx = defendingRed ? -goalX : goalX;
  const goalTop = [gx, GOAL_HALF_WIDTH];
  const goalBot = [gx, -GOAL_HALF_WIDTH];
  const centerAngle = Math.atan2(-ball[1], gx - ball[0]);

  const aTop = relativeAngle(ball, goalTop, centerAngle);
  const aBot = relativeAngle(ball, goalBot, centerAngle);
  const gLo = aBot < aTop ? aBot : aTop;
  const gHi = aBot < aTop ? aTop : aBot;
  const gSpan = gHi - gLo;
  if (gSpan < 1e-6) return 0;

  const distBp = Math.hypot(player[0] - ball[0], player[1] - ball[1]);
  if (distBp < 1e-6) return 0;

  const angRadius = Math.atan2(PLAYER_RADIUS, distBp);
  const aPlayer = relativeAngle(ball, player, centerAngle);
  const pLo = aPlayer - angRadius;
  const pHi = aPlayer + angRadius;
  const overlap = Math.max(0, Math.min(gHi, pHi) - Math.max(gLo, pLo));
  return Math.max(0, Math.min(1, overlap / gSpan));
}

function opponentGoalX(team, goalX) {
  return team === RED ? goalX : -goalX;
}

function opponentBehindBall(ball, opp, targetX, team) {
  const margin = 45;
  if (team === RED) return opp.x < ball.x - margin;
  return opp.x > ball.x + margin;
}

/**
 * True when the opponent does not meaningfully block the shot lane to goal.
 */
function isGoalOpen(ball, opp, team, goalX) {
  const attackingRed = team === RED;
  const ogx = opponentGoalX(team, goalX);
  const b = [ball.x, ball.y];
  const o = [opp.x, opp.y];
  const goalCenter = [ogx, 0];

  if (opponentBehindBall(ball, opp, ogx, team)) return true;
  if (!betweenBallAndGoal(b, o, goalCenter)) return true;

  const blockFrac = angleCoverageFraction(b, o, goalX, !attackingRed);
  return blockFrac < BLOCK_OPEN;
}

function steerTowardGoal(out, self, ball, team, goalX, flipY) {
  const targetX = opponentGoalX(team, goalX);
  const wx = clampDir(targetX - ball.x) || clampDir(targetX - self.x);
  const wy = Math.abs(ball.y) > 15 ? clampDir(-ball.y) : 0;
  const steer = worldToPolicyDir(team, wx, wy, flipY);
  if (steer.dx) out.dx = steer.dx;
  if (steer.dy) out.dy = steer.dy;
  return out;
}

function shouldShoot(ball, self, opp, team, goalX) {
  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  if (dist >= BALL_DIST) return false;

  const ogx = opponentGoalX(team, goalX);
  const goalDist = Math.hypot(ball.x - ogx, ball.y);
  if (goalDist > SHOOT_RANGE) return false;

  const open = isGoalOpen(ball, opp, team, goalX);
  const centered = Math.abs(ball.y) <= GOAL_HALF_WIDTH + 15;
  const tapIn = goalDist < 130;
  const closeCentered = goalDist < SHOOT_RANGE * 0.65 && Math.abs(ball.y) < 120;

  if (!open) {
    return centered && tapIn && dist < KICK_RANGE;
  }
  return centered || tapIn || closeCentered;
}

/**
 * Nudge policy actions when a finish is available — keeps model movement otherwise.
 */
function applyFinishAssist(action, self, ball, opp, team, goalX, config = {}) {
  if (config.finishAssist === false) {
    return { ...action };
  }

  const out = { ...action };
  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  if (dist >= BALL_DIST) return out;

  const ogx = opponentGoalX(team, goalX);
  const goalDist = Math.hypot(ball.x - ogx, ball.y);
  if (goalDist > SHOOT_RANGE) return out;

  const open = isGoalOpen(ball, opp || { x: 0, y: 0 }, team, goalX);
  steerTowardGoal(out, self, ball, team, goalX, !!config.flipY);

  if (isOwnGoalKickDanger(self, ball, team, goalX)) {
    out.kick = false;
    return out;
  }

  if (shouldShoot(ball, self, opp || { x: 0, y: 0 }, team, goalX)) {
    out.kick = true;
  } else if (open && goalDist < 180 && dist < KICK_RANGE) {
    out.kick = true;
  }

  return out;
}

module.exports = {
  applyFinishAssist,
  isGoalOpen,
  shouldShoot,
  angleCoverageFraction,
};
