/**
 * Headless host — reads game state via official HaxBall headless API.
 * Emits state to bridge via process messages (stdout JSON lines).
 */

const puppeteer = require("puppeteer");
const fs = require("fs");
const path = require("path");

function loadEnv() {
  const envPath = path.join(__dirname, "..", "..", ".env");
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

const TOKEN = process.env.HEADLESS_TOKEN;
const TICK_SKIP = parseInt(process.env.TICK_SKIP || "8", 10);
const ROOM_NAME = process.env.ROOM_NAME || "Haxball AI Bot";
const ROOM_PASS = process.env.ROOM_PASS || "bot";
const BOT_TEAM = parseInt(process.env.BOT_TEAM || "2", 10); // BLUE default

if (!TOKEN) {
  console.error("Set HEADLESS_TOKEN (https://www.haxball.com/headlesstoken)");
  process.exit(1);
}

function emit(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

async function main() {
  console.error("Launching headless host browser...");
  const browser = await puppeteer.launch({
    headless: true,
    args: [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--disable-features=WebRtcHideLocalIpsWithMdns",
    ],
  });

  const page = await browser.newPage();
  await page.exposeFunction("hostEmit", (payload) => emit(payload));

  // Must register before navigation — onHBLoaded can fire as soon as the page loads.
  await page.evaluateOnNewDocument(
    (cfg) => {
      const RED = 1;
      const BLUE = 2;
      let tick = 0;
      let aiPlayerId = null;
      let humanPlayerId = null;
      let scores = { red: 0, blue: 0 };

      window.onHBLoaded = () => {
        const room = window.HBInit({
          roomName: cfg.roomName,
          password: cfg.roomPass,
          maxPlayers: 10,
          public: false,
          noPlayer: true,
          token: cfg.token,
        });

        function ensureTeam(playerId, team, onDone) {
          room.setPlayerTeam(playerId, team);
          const assigned = room.getPlayerList().find((p) => p.id === playerId);
          if (assigned && assigned.team === team) {
            onDone(assigned);
            return;
          }
          setTimeout(() => ensureTeam(playerId, team, onDone), 50);
        }

        function maybeStart() {
          if (aiPlayerId && humanPlayerId) {
            room.startGame();
          }
        }
        // room handle kept local; hostEmit used for IPC

        room.setDefaultStadium("Classic");
        room.setScoreLimit(5);
        room.setTimeLimit(0);
        room.setTeamsLock(true);

        room.onRoomLink = (url) => {
          window.hostEmit({ type: "room_link", url, password: cfg.roomPass });
        };

        room.onPlayerJoin = (player) => {
          const onBotTeam =
            room.getPlayerList().filter((p) => p.team === cfg.botTeam && p.id !== player.id).length === 0;
          if (onBotTeam && !aiPlayerId) {
            ensureTeam(player.id, cfg.botTeam, (assigned) => {
              aiPlayerId = player.id;
              window.hostEmit({
                type: "player_join",
                id: player.id,
                name: player.name,
                team: assigned.team,
                role: "bot",
              });
              maybeStart();
            });
          } else if (!humanPlayerId) {
            humanPlayerId = player.id;
            const humanTeam = cfg.botTeam === RED ? BLUE : RED;
            ensureTeam(player.id, humanTeam, (assigned) => {
              room.setPlayerAdmin(player.id, true);
              window.hostEmit({
                type: "player_join",
                id: player.id,
                name: player.name,
                team: assigned.team,
                role: "human",
              });
              maybeStart();
            });
          }
        };

        room.onPlayerLeave = (player) => {
          if (player.id === humanPlayerId) humanPlayerId = null;
        };

        room.onGameStart = () => {
          scores = { red: 0, blue: 0 };
          window.hostEmit({ type: "game_start" });
        };

        room.onTeamGoal = (team) => {
          if (team === RED) scores.red += 1;
          else if (team === BLUE) scores.blue += 1;
          window.hostEmit({ type: "team_goal", team, scores: { ...scores } });
        };

        room.onGameStop = () => {
          window.hostEmit({ type: "game_stop", scores: { ...scores } });
        };

        room.onGameTick = () => {
          tick += 1;
          if (tick % cfg.tickSkip !== 0) return;
          if (!room.getBallPosition()) return;

          const players = room.getPlayerList().filter((p) => p.position);
          if (players.length < 1) return;

          const ballDisc = room.getDiscProperties(0);
          if (!ballDisc) return;

          const ball = {
            x: ballDisc.x,
            y: ballDisc.y,
            vx: ballDisc.xspeed,
            vy: ballDisc.yspeed,
          };

          let botPlayer = null;
          let oppPlayer = null;
          for (const p of players) {
            const disc = room.getPlayerDiscProperties(p.id);
            if (!disc) continue;
            const entry = {
              id: p.id,
              team: p.team,
              x: disc.x,
              y: disc.y,
              vx: disc.xspeed,
              vy: disc.yspeed,
            };
            if (p.team === cfg.botTeam) botPlayer = entry;
            else oppPlayer = entry;
          }

          if (!botPlayer) return;

          window.hostEmit({
            type: "tick",
            tick_id: tick,
            bot: botPlayer,
            opp: oppPlayer || { x: 0, y: 0, vx: 0, vy: 0, team: cfg.botTeam === RED ? BLUE : RED },
            ball,
            scores: { ...scores },
          });
        };

        window.hostEmit({ type: "host_ready" });
      };
    },
    {
      token: TOKEN,
      roomName: ROOM_NAME,
      roomPass: ROOM_PASS,
      tickSkip: TICK_SKIP,
      botTeam: BOT_TEAM,
    }
  );

  console.error("Loading HaxBall headless API...");
  await page.goto("https://www.haxball.com/headless", { waitUntil: "networkidle2", timeout: 120000 });
  console.error("Headless page loaded; waiting for room...");

  process.on("SIGINT", async () => {
    await browser.close();
    process.exit(0);
  });
}

if (require.main === module) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}

module.exports = { main };
