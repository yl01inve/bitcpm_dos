// Headless verification for the bitcpm_dos js-dos demo.
// Serves ./demo as a static root, loads the page in headless Chrome, clicks
// Start, then polls the page until the DOS run prints the decode line.
// Writes screenshots + a transcript into demo/evidence/.
//
// Usage: node verify_local.mjs [timeout_minutes]
import http from "http";
import fs from "fs";
import path from "path";
import { createRequire } from "module";

const require = createRequire("/mnt/disk3/work/21434/temp/w/qemu-work/boottest/node_modules/");
const puppeteer = require("puppeteer");

const ROOT = "/mnt/disk3/work/21434/temp/w/bitcpm-dos/demo";
const EV = path.join(ROOT, "evidence");
const TIMEOUT_MIN = Number(process.argv[2] || 90);
fs.mkdirSync(EV, { recursive: true });

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".jsdos": "application/zip",
  ".bin": "application/octet-stream",
  ".map": "application/json",
  ".png": "image/png",
  ".md": "text/markdown; charset=utf-8",
};

const server = http.createServer((req, res) => {
  let rel = decodeURIComponent(req.url.split("?")[0]);
  if (rel === "/") rel = "/index.html";
  const f = path.normalize(path.join(ROOT, rel));
  if (!f.startsWith(ROOT) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) {
    res.writeHead(404); res.end("not found"); return;
  }
  res.writeHead(200, {
    "Content-Type": MIME[path.extname(f).toLowerCase()] || "application/octet-stream",
    "Cache-Control": "no-store",
  });
  fs.createReadStream(f).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = "http://127.0.0.1:" + server.address().port;
console.log("serving " + ROOT + " at " + base);

const browser = await puppeteer.launch({
  headless: true,
  protocolTimeout: 7200000,
  userDataDir: "/tmp/bitcpm_demo_verify",
  args: [
    "--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage",
    "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader",
    "--mute-audio", "--max-old-space-size=16384",
  ],
});
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 800 });
page.on("console", (m) => { try { console.log("[page] " + m.text()); } catch (e) {} });
page.on("pageerror", (e) => console.log("[pageerror] " + e.message));

await page.goto(base + "/index.html", { waitUntil: "domcontentloaded", timeout: 120000 });
console.log("page loaded; clicking Start");
await page.click("#start");

const startMs = Date.now();
let lastRaw = "", lastShot = 0, done = false;
for (let i = 0; i < TIMEOUT_MIN * 60; i++) {
  await new Promise((r) => setTimeout(r, 1000));
  let st = null;
  try {
    st = await page.evaluate(() => ({
      raw: window.__bitcpm.raw(),
      phase: window.__bitcpm.phase(),
      answer: window.__bitcpm.answer(),
      timings: window.__bitcpm.timings(),
      status: window.__bitcpm.status(),
    }));
  } catch (e) { console.log("evaluate failed: " + e.message); break; }
  if (st.raw !== lastRaw) {
    lastRaw = st.raw;
    fs.writeFileSync(path.join(EV, "verify_stdout.txt"), lastRaw);
  }
  const el = Math.round((Date.now() - startMs) / 1000);
  if (i % 15 === 0) console.log("[" + el + "s] phase=" + st.phase + " status=" + st.status.slice(0, 120));
  if (el - lastShot >= 300) { // screenshot every 5 min
    lastShot = el;
    await page.screenshot({ path: path.join(EV, "verify_" + el + "s.png") });
    console.log("screenshot verify_" + el + "s.png");
  }
  if (/decode:/.test(st.timings) && /Paris/.test(st.answer)) {
    done = true;
    console.log("DONE at " + el + "s: answer=" + st.answer + " | " + st.timings);
    await page.screenshot({ path: path.join(EV, "verify_final.png") });
    break;
  }
  if (/error:/.test(st.status) && st.phase === "idle") {
    console.log("PAGE ERROR: " + st.status);
    await page.screenshot({ path: path.join(EV, "verify_error.png") });
    break;
  }
}

fs.writeFileSync(path.join(EV, "verify_stdout.txt"), lastRaw);
const finalState = await page.evaluate(() => ({
  raw: window.__bitcpm.raw(), phase: window.__bitcpm.phase(),
  answer: window.__bitcpm.answer(), timings: window.__bitcpm.timings(),
  status: window.__bitcpm.status(), log: window.__bitcpm.log(),
})).catch(() => ({}));
console.log("### final phase=" + finalState.phase);
console.log("### answer=" + finalState.answer);
console.log("### timings=" + finalState.timings);
console.log("### stdout tail:");
console.log((finalState.raw || "").replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").split("\n").slice(-25).join("\n"));
console.log("### verified=" + done);
await browser.close();
server.close();
process.exit(done ? 0 : 2);
