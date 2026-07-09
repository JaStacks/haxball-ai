/**
 * Fire-and-forget WebSocket client for Go tick store.
 */

const WebSocket = require("ws");

class TickStoreClient {
  constructor(url) {
    this.url = url;
    this.ws = null;
    this.sessionId = `sess_${Date.now()}`;
    this.connected = false;
    this.dropped = 0;
  }

  connect() {
    if (!this.url) return;
    this.ws = new WebSocket(this.url);
    this.ws.on("open", () => {
      this.connected = true;
      this.send({ type: "session_start", session_id: this.sessionId, ts: new Date().toISOString() });
      console.log(`Tick store connected -> ${this.url}`);
    });
    this.ws.on("error", (e) => {
      if (this.connected) console.error("Tick store WS error:", e.message);
    });
    this.ws.on("close", () => {
      this.connected = false;
    });
  }

  send(obj) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.dropped += 1;
      return false;
    }
    try {
      this.ws.send(JSON.stringify(obj));
      return true;
    } catch {
      this.dropped += 1;
      return false;
    }
  }

  onGameStart(episode) {
    this.send({ type: "game_start", session_id: this.sessionId, episode });
  }

  onTeamGoal(episode, team, scores) {
    this.send({ type: "team_goal", session_id: this.sessionId, episode, team, scores });
  }

  onGameStop(episode, scores, botTeam, botGoals, oppGoals, tickCount) {
    this.send({
      type: "game_stop",
      session_id: this.sessionId,
      episode,
      scores,
      bot_team: botTeam,
      bot_goals: botGoals,
      opp_goals: oppGoals,
      tick_count: tickCount,
    });
  }

  onTick(payload) {
    this.send({ ...payload, session_id: this.sessionId });
  }

  close(episodes, ticks) {
    this.send({ type: "session_end", session_id: this.sessionId, episodes, ticks });
    if (this.ws) this.ws.close();
    if (this.dropped > 0) {
      console.log(`Tick store dropped ${this.dropped} messages (not connected)`);
    }
  }
}

module.exports = { TickStoreClient };
