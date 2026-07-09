/** DefaultObs builder — mirrors haxballgym DefaultObs + headless-bot buildObs. */

const VS = 1 / 10;
const RED = 1;
const BLUE = 2;

function applyObsParams(policy) {
  return {
    px: policy.pos_coef ? policy.pos_coef[0] : 1 / 420,
    py: policy.pos_coef ? policy.pos_coef[1] : 1 / 200,
    goalX: policy.goal_x != null ? policy.goal_x : 370,
  };
}

function buildObs(self, ball, opp, team, config, policy) {
  const { px, py, goalX } = applyObsParams(policy);
  const fy = config.flipY ? -1 : 1;
  const sx = team === RED ? 1 : -1;
  const targetX = team === RED ? goalX : -goalX;
  return [
    sx * self.x * px,
    self.y * fy * py,
    sx * self.vx * VS,
    self.vy * fy * VS,
    sx * (ball.x - self.x) * px,
    (ball.y - self.y) * fy * py,
    sx * ball.vx * VS,
    ball.vy * fy * VS,
    sx * (targetX - self.x) * px,
    -self.y * fy * py,
    sx * (-targetX - self.x) * px,
    -self.y * fy * py,
    sx * (opp.x - self.x) * px,
    (opp.y - self.y) * fy * py,
    sx * (opp.vx || 0) * VS,
    (opp.vy || 0) * fy * VS,
  ];
}

module.exports = { buildObs, applyObsParams, RED, BLUE, VS };
