/**
 * Shaped tick rewards (mirrors training/shaped_rewards.py).
 */

const RED = 1;
const GOAL_HALF_WIDTH = 85;
const PLAYER_RADIUS = 15;
const THREAT_X = 120;
const BALL_CONTROL_DIST = 35;
const ATTACK_X = 80;

const DEFEND_W = 0.4;
const ATTACK_W = 0.35;
const TERRITORY_W = 0.25;

function ownGoalX(goalX, defendingRed) {
  return defendingRed ? -goalX : goalX;
}

function isThreatened(ballX, defendingRed) {
  return defendingRed ? ballX < THREAT_X : ballX > -THREAT_X;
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
  const gx = ownGoalX(goalX, defendingRed);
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

function defendCoverageScore(ball, player, goalX, defendingRed) {
  const gx = ownGoalX(goalX, defendingRed);
  let coverage = angleCoverageFraction(ball, player, goalX, defendingRed);
  if (!betweenBallAndGoal(ball, player, [gx, 0])) {
    coverage *= 0.25;
  }
  return coverage;
}

function defendReward(ball, player, goalX, defendingRed) {
  if (!isThreatened(ball[0], defendingRed)) return 0;
  return defendCoverageScore(ball, player, goalX, defendingRed);
}

function hasPossession(ball, player) {
  return Math.hypot(ball[0] - player[0], ball[1] - player[1]) < BALL_CONTROL_DIST;
}

function inAttackingThird(ballX, attackingRed) {
  return attackingRed ? ballX > -ATTACK_X : ballX < ATTACK_X;
}

function inOpponentHalf(ballX, attackingRed) {
  return attackingRed ? ballX > 0 : ballX < 0;
}

function attackScore(ball, player, goalX, attackingRed) {
  if (!hasPossession(ball, player)) return 0;
  if (!inAttackingThird(ball[0], attackingRed)) return 0;

  const ogx = attackingRed ? goalX : -goalX;
  const goalDist = Math.hypot(ball[0] - ogx, ball[1]);
  const proximity = 1 - Math.min(1, goalDist / (2 * goalX));
  const centering = 1 - Math.min(1, Math.abs(ball[1]) / 160);

  const gx = ogx - ball[0];
  const gy = -ball[1];
  const gLenSq = gx * gx + gy * gy;
  let forward = 0.5;
  if (gLenSq > 1e-6) {
    const t = ((player[0] - ball[0]) * gx + (player[1] - ball[1]) * gy) / gLenSq;
    forward = Math.max(0, Math.min(1, t));
  }
  return proximity * (0.55 + 0.25 * centering + 0.2 * forward);
}

function territoryScore(ballX, attackingRed, prevBallX) {
  const inOpp = inOpponentHalf(ballX, attackingRed);
  let score = inOpp ? 1 : 0;
  if (prevBallX != null && inOpp && !inOpponentHalf(prevBallX, attackingRed)) {
    score = Math.min(1, score + 0.5);
  }
  return score;
}

/**
 * @param {{x:number,y:number}} bot
 * @param {{x:number,y:number}} ball
 * @param {number} botTeam 1=red 2=blue
 * @param {number} goalX
 * @param {number|null} prevBallX
 */
function scoreTickRewards(bot, ball, botTeam, goalX, prevBallX = null) {
  const player = [bot.x, bot.y];
  const b = [ball.x, ball.y];
  const attackingRed = botTeam === RED;
  const defend = defendReward(b, player, goalX, attackingRed);
  const attack = attackScore(b, player, goalX, attackingRed);
  const territory = territoryScore(ball.x, attackingRed, prevBallX);
  const total = DEFEND_W * defend + ATTACK_W * attack + TERRITORY_W * territory;
  return { defend, attack, territory, total };
}

module.exports = { scoreTickRewards, RED };
