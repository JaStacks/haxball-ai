/**
 * Suppress kicks that would likely put the ball in our own net.
 * Applied after policy + finish assist so model misfires are caught too.
 */

const { RED } = require("./obs");

const BALL_DIST = 34;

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

function ownGoalX(team, goalX) {
  return team === RED ? -goalX : goalX;
}

function opponentGoalX(team, goalX) {
  return team === RED ? goalX : -goalX;
}

/**
 * True when a kick on the ball would likely accelerate it toward our own goal.
 */
function isOwnGoalKickDanger(self, ball, team, goalX) {
  const ogx = ownGoalX(team, goalX);
  const nearOwnMouth = team === RED ? ball.x < ogx + 120 : ball.x > ogx - 120;
  if (!nearOwnMouth) return false;

  // Kick pushes ball toward our goal when we're behind the ball relative to our net.
  if (team === RED) return self.x <= ball.x;
  return self.x >= ball.x;
}

function applyOwnGoalGuard(action, self, ball, team, goalX, config = {}) {
  const out = { ...action };
  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  if (dist >= BALL_DIST) return out;
  if (!isOwnGoalKickDanger(self, ball, team, goalX)) return out;

  out.kick = false;

  const agx = opponentGoalX(team, goalX);
  const wx = clampDir(agx - ball.x) || clampDir(agx - self.x);
  const steer = worldToPolicyDir(team, wx, 0, !!config.flipY);
  if (steer.dx) out.dx = steer.dx;

  return out;
}

module.exports = {
  applyOwnGoalGuard,
  isOwnGoalKickDanger,
  ownGoalX,
  opponentGoalX,
};
