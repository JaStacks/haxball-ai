/**
 * Lightweight chase assist — move toward the ball when far away and idle/off-course.
 * ON by default (CHASE_ASSIST=0 to disable). Complements finish assist near the ball.
 */

const { RED } = require("./obs");

const CHASE_MIN_DIST = 45;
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

function policyWorldDir(action, team, flipY) {
  const sx = team === RED ? 1 : -1;
  return {
    wx: sx * action.dx,
    wy: flipY ? -action.dy : action.dy,
  };
}

function isMovingTowardBall(action, self, ball, team, flipY) {
  if (action.dx === 0 && action.dy === 0) return false;

  const tbx = ball.x - self.x;
  const tby = ball.y - self.y;
  const { wx, wy } = policyWorldDir(action, team, flipY);

  if (Math.abs(tbx) > 8 && wx !== 0 && Math.sign(wx) !== Math.sign(tbx)) return false;
  if (Math.abs(tby) > 8 && wy !== 0 && Math.sign(wy) !== Math.sign(tby)) return false;
  return true;
}

function steerTowardBall(out, self, ball, team, flipY) {
  const wx = clampDir(ball.x - self.x);
  const wy = clampDir(ball.y - self.y);
  const steer = worldToPolicyDir(team, wx, wy, flipY);
  if (steer.dx) out.dx = steer.dx;
  if (steer.dy) out.dy = steer.dy;
  return out;
}

/**
 * Nudge toward the ball when far and the policy is idle or drifting away.
 */
function applyChaseAssist(action, self, ball, team, config = {}) {
  if (config.chaseAssist === false) {
    return { ...action };
  }

  const out = { ...action };
  const dist = Math.hypot(ball.x - self.x, ball.y - self.y);
  if (dist < CHASE_MIN_DIST) return out;

  const flipY = !!config.flipY;
  if (!isMovingTowardBall(out, self, ball, team, flipY)) {
    steerTowardBall(out, self, ball, team, flipY);
  }

  if (dist > BALL_DIST) {
    out.kick = false;
  }

  return out;
}

module.exports = {
  applyChaseAssist,
  isMovingTowardBall,
  steerTowardBall,
};
