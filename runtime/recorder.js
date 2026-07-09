/**

 * Append-only JSONL recorder for live matches (obs + actions + scores + rewards).

 */



const fs = require("fs");

const path = require("path");



class LiveRecorder {

  constructor(options = {}) {

    this.enabled = options.enabled !== false;

    this.botTeam = options.botTeam || 2;

    this.dir = options.dir || path.join(__dirname, "..", "recordings");

    this.episode = 0;

    this.stream = null;

    this.filePath = null;

    this.tickCount = 0;

    this.localJsonl = options.localJsonl !== false;



    if (!this.enabled || !this.localJsonl) return;



    fs.mkdirSync(this.dir, { recursive: true });

    const ts = new Date().toISOString().replace(/[:.]/g, "-");

    this.filePath = path.join(this.dir, `live_${ts}.jsonl`);

    this.stream = fs.createWriteStream(this.filePath, { flags: "a" });

    this._write({

      type: "session_start",

      ts: new Date().toISOString(),

      bot_team: this.botTeam,

    });

    console.log(`Recording live match data -> ${this.filePath}`);

  }



  _write(obj) {

    if (!this.stream) return;

    this.stream.write(JSON.stringify(obj) + "\n");

  }



  onGameStart() {

    if (!this.enabled) return;

    this.episode += 1;

    this.tickCount = 0;

    this._write({ type: "game_start", episode: this.episode });

  }



  onTeamGoal(team, scores) {

    if (!this.enabled) return;

    this._write({ type: "team_goal", episode: this.episode, team, scores });

  }



  onGameStop(scores) {

    if (!this.enabled) return;

    const botGoals = this.botTeam === 1 ? scores.red : scores.blue;

    const oppGoals = this.botTeam === 1 ? scores.blue : scores.red;

    this._write({

      type: "game_stop",

      episode: this.episode,

      scores,

      bot_team: this.botTeam,

      bot_goals: botGoals,

      opp_goals: oppGoals,

      tick_count: this.tickCount,

    });

  }



  /**

   * @param {object} tick - full tick payload (obs, bins, positions, rewards, ...)

   */

  onTick(tick) {

    if (!this.enabled) return;

    this.tickCount += 1;

    this._write({ type: "tick", episode: this.episode, ...tick });

  }



  close() {

    if (!this.stream) return;

    this._write({ type: "session_end", episodes: this.episode, ticks: this.tickCount });

    this.stream.end();

    console.log(`Saved recording (${this.tickCount} ticks, ${this.episode} games)`);

  }

}



module.exports = { LiveRecorder };

