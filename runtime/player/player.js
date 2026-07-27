/**
 * Player client — joins room and sends keyboard input via CDP.
 * Receives actions from bridge via stdin JSON lines.
 *
 * HaxBall renders inside an iframe (game.html); canvas/keyboard must target that frame.
 */

const puppeteer = require("puppeteer");
const readline = require("readline");

const KEY_MAP = {
  up: "ArrowUp",
  down: "ArrowDown",
  left: "ArrowLeft",
  right: "ArrowRight",
  kick: "x",
};

let held = new Set();
let joinReady = false;
let joinBusy = false;
const actionQueue = [];
/** Serialize all key updates — concurrent setKeys desyncs `held` vs real browser state. */
let keyChain = Promise.resolve();
let actionsSinceFocus = 0;

function joinUrlFromRoomLink(url) {
  if (url.includes("play?")) return url;
  const query = url.includes("?") ? url.split("?").pop() : url;
  return `https://www.haxball.com/play?${query}`;
}

async function waitForGameFrame(page, timeoutMs = 120000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const frame = page.frames().find((f) => f.url().includes("/g/game.html"));
    if (frame) return frame;
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error("Game iframe not found");
}

async function waitForCanvas(frame, timeoutMs = 120000) {
  await frame.waitForSelector("canvas", { timeout: timeoutMs });
}

async function submitPassword(page, gameFrame, password) {
  if (!password) return;

  const contexts = [gameFrame, page];
  for (const ctx of contexts) {
    const input = await ctx.$('input[type="password"]').catch(() => null);
    if (!input) continue;

    await input.click({ clickCount: 3 });
    await input.type(password, { delay: 20 });

    const clicked = await ctx.evaluate(() => {
      const buttons = Array.from(document.querySelectorAll("button"));
      const joinBtn = buttons.find((b) => /join|enter|ok/i.test(b.textContent || ""));
      if (joinBtn) {
        joinBtn.click();
        return true;
      }
      return false;
    });
    if (!clicked) {
      await page.keyboard.press("Enter");
    }
    await new Promise((r) => setTimeout(r, 1500));
    return;
  }
}

async function focusGame(page, gameFrame) {
  await waitForCanvas(gameFrame);
  await gameFrame.evaluate(() => {
    const canvas = document.querySelector("canvas");
    if (canvas) {
      canvas.setAttribute("tabindex", "0");
      canvas.focus();
    }
  });

  const canvas = await gameFrame.$("canvas");
  const box = await canvas.boundingBox();
  if (box && box.width > 0 && box.height > 0) {
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  }
}

async function releaseAllKeys(page) {
  for (const k of [...held]) {
    try {
      await page.keyboard.up(k);
    } catch {
      /* page may be gone */
    }
  }
  held.clear();
}

async function setKeys(page, gameFrame, up, down, left, right, kick) {
  if (!page || page.isClosed() || !gameFrame) return;

  // Re-focus periodically so Arrow keys reach the iframe (held Set can lie if focus was lost).
  actionsSinceFocus += 1;
  if (actionsSinceFocus === 1 || actionsSinceFocus % 30 === 0) {
    try {
      await focusGame(page, gameFrame);
      // Force re-assert of movement keys after focus.
      await releaseAllKeys(page);
    } catch (e) {
      console.error(JSON.stringify({ type: "error", message: `focus: ${e.message}` }));
    }
  }

  const kickKey = KEY_MAP.kick;
  const wantMove = new Set();
  if (up) wantMove.add(KEY_MAP.up);
  if (down) wantMove.add(KEY_MAP.down);
  if (left) wantMove.add(KEY_MAP.left);
  if (right) wantMove.add(KEY_MAP.right);

  // Movement keys — hold between decision ticks.
  for (const k of [...held]) {
    if (k === kickKey) continue;
    if (!wantMove.has(k)) {
      await page.keyboard.up(k);
      held.delete(k);
    }
  }
  for (const k of wantMove) {
    if (!held.has(k)) {
      await page.keyboard.down(k);
      held.add(k);
    }
  }

  // Kick must be re-armed each decision (holding x does not re-kick in HaxBall).
  if (kick) {
    if (held.has(kickKey)) {
      await page.keyboard.up(kickKey);
      held.delete(kickKey);
    }
    await page.keyboard.down(kickKey);
    held.add(kickKey);
  } else if (held.has(kickKey)) {
    await page.keyboard.up(kickKey);
    held.delete(kickKey);
  }
}

async function joinRoom(url, password) {
  joinReady = false;
  joinBusy = true;
  held.clear();
  actionsSinceFocus = 0;
  console.error("Opening bot player browser...");

  const browser = await puppeteer.launch({
    headless: false,
    args: [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--disable-features=WebRtcHideLocalIpsWithMdns",
      "--disable-backgrounding-occluded-windows",
      "--disable-renderer-backgrounding",
      "--disable-background-timer-throttling",
    ],
    defaultViewport: { width: 1024, height: 768 },
  });

  const page = await browser.newPage();

  const joinUrl = joinUrlFromRoomLink(url);
  console.error(`Joining room: ${joinUrl}`);
  await page.goto(joinUrl, { waitUntil: "domcontentloaded", timeout: 120000 });

  console.error("Waiting for HaxBall game iframe...");
  const gameFrame = await waitForGameFrame(page);
  await submitPassword(page, gameFrame, password);
  console.error("Waiting for game canvas...");
  await focusGame(page, gameFrame);

  joinReady = true;
  joinBusy = false;
  console.error(JSON.stringify({ type: "player_ready" }));
  console.error("Bot player ready — keep this Chrome window open.");

  process.on("SIGINT", async () => {
    await browser.close();
    process.exit(0);
  });

  return { page, gameFrame };
}

async function drainActionQueue(ctx) {
  while (actionQueue.length > 0) {
    const msg = actionQueue.shift();
    await setKeys(ctx.page, ctx.gameFrame, msg.up, msg.down, msg.left, msg.right, msg.kick);
  }
}

async function main() {
  const rl = readline.createInterface({ input: process.stdin });
  let ctx = null;

  rl.on("line", (line) => {
    // Do not use async handler directly — overlapping awaits desync key state.
    keyChain = keyChain
      .then(async () => {
        const msg = JSON.parse(line);
        if (msg.type === "join") {
          ctx = await joinRoom(msg.url, msg.password || "");
          await drainActionQueue(ctx);
          return;
        }
        if (msg.type === "action") {
          if (!joinReady || joinBusy || !ctx) {
            actionQueue.push(msg);
            return;
          }
          await setKeys(ctx.page, ctx.gameFrame, msg.up, msg.down, msg.left, msg.right, msg.kick);
        }
      })
      .catch((e) => {
        console.error(JSON.stringify({ type: "error", message: e.message }));
      });
  });
}

if (require.main === module) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}

module.exports = { joinRoom, setKeys, KEY_MAP };
