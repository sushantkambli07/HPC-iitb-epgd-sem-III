// Screenshot a local web page (PCM HTML report, snakeviz, speedscope) with headless Chrome,
// optionally running JavaScript first (e.g. to click a tab). Node 22+ (built-in WebSocket), no npm packages.
//
//   node tools/report/screenshot_page.mjs <url> <out.png> [width] [height] [js] [waitMs]
//
// Used for the 4 Dec screenshots (docs/hpc/PROFILING_PLAN.md §16.1):
//   PCM HTML report (AMDuProfPcm report <session> && AMDuProfPcm hreport <session>), CPU tab:
//     node tools/report/screenshot_page.mjs file:///I:/.../w2_session/report.html out.png 1600 2300 \
//          "document.querySelector('label[for=tab-2]').click()"
//   snakeviz -s -p 8765 results/profiling/C/w1_runall.prof, then http://127.0.0.1:8765/snakeviz/<url-encoded path>
//   speedscope (npm package speedscope, dist/release served on 127.0.0.1) with #profileURL=/w2.pyspy.json;
//     set "activeProfileIndex" in the JSON to the main process, click "Left Heavy" via js.
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out, w = "1600", h = "1000", js = "", wait = "4000"] = process.argv.slice(2);
if (!url || !out) {
  console.error("usage: node screenshot_page.mjs <url> <out.png> [width] [height] [js] [waitMs]");
  process.exit(2);
}
const chrome = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(chrome, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--remote-debugging-port=${port}`,
  `--user-data-dir=${mkdtempSync(join(tmpdir(), "shot-"))}`, `--window-size=${w},${h}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch {}
}
if (!target) { console.error("Chrome did not start"); proc.kill(); process.exit(1); }
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const pending = new Map();
ws.addEventListener("message", (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise((r) => {
  const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params }));
});

await send("Emulation.setDeviceMetricsOverride", { width: +w, height: +h, deviceScaleFactor: 1, mobile: false });
await send("Page.enable");
await send("Page.navigate", { url });
await sleep(+wait);
if (js) {
  const r = await send("Runtime.evaluate", { expression: js, awaitPromise: true });
  if (r.result?.exceptionDetails) console.error("js error:", JSON.stringify(r.result.exceptionDetails).slice(0, 300));
  await sleep(+wait);
}
const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync(out, Buffer.from(shot.result.data, "base64"));
console.log("written", out);
ws.close();
proc.kill();
process.exit(0);
