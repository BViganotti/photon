// Dev-only browser acceptance test. The Studio itself has no runtime packages.
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { chromium } from "playwright";

const BASE = process.env.PHOTON_STUDIO_URL || "http://127.0.0.1:7417";
const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
let server = null;

async function reachable() {
  try {
    const response = await fetch(`${BASE}/api/status`);
    return response.ok;
  } catch {
    return false;
  }
}

async function ensureServer() {
  if (await reachable()) return;
  const port = new URL(BASE).port || "7417";
  server = spawn(
    "cargo",
    ["run", "--release", "-p", "photon-studio", "--", "--port", port],
    { cwd: repoRoot, stdio: ["ignore", "pipe", "pipe"] }
  );
  server.stderr.on("data", (chunk) => process.stderr.write(chunk));
  const deadline = Date.now() + 240_000;
  while (Date.now() < deadline) {
    if (server.exitCode !== null) {
      throw new Error(`photon-studio exited with ${server.exitCode}`);
    }
    if (await reachable()) return;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`photon-studio did not become reachable at ${BASE}`);
}

async function main() {
  await ensureServer();
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1000 } });
  const pageErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") pageErrors.push(message.text());
  });
  page.on("pageerror", (error) => pageErrors.push(String(error)));

  try {
    await page.goto(BASE, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(
      () => document.querySelector("#compile-status")?.textContent.includes("Rendered"),
      null,
      { timeout: 120_000 }
    );
    assert.match(await page.title(), /Photon Studio/);

    // Edit the fragment shader to emit solid red, then render it.
    const red = "void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }";
    await page.fill("#fragment-editor", red);
    const renderResponse = page.waitForResponse(
      (response) => response.url().includes("/api/render") && response.request().method() === "POST"
    );
    await page.click("#render-button");
    const response = await renderResponse;
    assert.equal(response.status(), 200);
    const payload = await response.json();
    assert.equal(payload.ok, true, JSON.stringify(payload.errors || payload));
    assert.ok(payload.image.startsWith("data:image/png;base64,"));
    assert.ok(payload.compile.fragment.isa.length > 0);

    // Inspect the center pixel of the framebuffer.
    await page.waitForFunction(
      () => document.querySelector("#compile-status")?.textContent.includes("Rendered")
    );
    await page.locator("#stage-canvas").click();
    await page.waitForFunction(
      () => {
        const card = document.querySelector("#pixel-card");
        return card && !card.hidden && document.querySelector("#pixel-hex")?.textContent.startsWith("#");
      },
      null,
      { timeout: 30_000 }
    );
    const hex = await page.locator("#pixel-hex").textContent();
    const rgb = await page.locator("#pixel-rgb").textContent();
    assert.equal(hex, "#ff0000ff", `inspected ${hex} (${rgb})`);
    assert.equal(rgb, "255, 0, 0");
    assert.ok((await page.locator("#trace-body tr").count()) >= 1);

    // The reference view must be opt-in and must agree for this flat color.
    await page.check("#reference-toggle");
    const referenceResponse = page.waitForResponse(
      (response) => response.url().includes("/api/render") && response.request().method() === "POST"
    );
    await page.click("#render-button");
    const referencePayload = await (await referenceResponse).json();
    assert.equal(referencePayload.ok, true);
    assert.ok(referencePayload.reference_image.startsWith("data:image/png;base64,"));
    assert.equal(referencePayload.difference.different, 0);

    // The game tab renders a deterministic frame from real triangles.
    await page.click('.tab[data-tab="run"]');
    await page.waitForFunction(
      () => document.querySelector("#game-hash")?.textContent.length >= 8,
      null,
      { timeout: 120_000 }
    );
    const hash = await page.locator("#game-hash").textContent();
    assert.match(hash, /^[0-9a-f]{16}$/);
    const gamePixels = await page.evaluate(() => {
      const canvas = document.querySelector("#game-canvas");
      const context = canvas.getContext("2d");
      const data = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let nonBlack = 0;
      for (let i = 0; i < data.length; i += 4) {
        if (data[i] + data[i + 1] + data[i + 2] > 24) nonBlack += 1;
      }
      return { total: canvas.width * canvas.height, nonBlack };
    });
    assert.ok(gamePixels.nonBlack > gamePixels.total / 10, JSON.stringify(gamePixels));

    // Diagnostics run real oracle checks in the server.
    await page.click('.tab[data-tab="diag"]');
    await page.click("#run-selftest");
    await page.waitForFunction(
      () => document.querySelector("#selftest-body")?.textContent.includes("PASS"),
      null,
      { timeout: 120_000 }
    );
    const summary = await page.locator("#selftest-summary").textContent();
    assert.match(summary, /checks passed/);
    assert.equal(pageErrors.length, 0, pageErrors.join("\n"));
    console.log(`studio test ok · frame ${payload.frame_hash} · game ${hash} · ${summary}`);
  } finally {
    await browser.close();
    if (server) server.kill("SIGTERM");
  }
}

main().catch((error) => {
  console.error(error);
  if (server) server.kill("SIGTERM");
  process.exitCode = 1;
});
