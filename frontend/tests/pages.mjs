import assert from "node:assert/strict"
import { createHash } from "node:crypto"
import { mkdir } from "node:fs/promises"
import { resolve } from "node:path"
import { chromium } from "playwright"

const base = process.env.MOLPROP_PAGES_URL ?? "http://127.0.0.1:8070/molecular-property-prediction/"
const output = resolve(process.env.MOLPROP_EVIDENCE ?? "../runs/phase5-pages-evidence")
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ channel: process.env.MOLPROP_BROWSER_CHANNEL === "bundled" ? undefined : "chrome" })
try {
  for (const [name, size] of Object.entries({ desktop: { width: 1440, height: 1000 }, narrow: { width: 390, height: 844 } })) {
    const context = await browser.newContext({ viewport: size })
    assert.deepEqual(await context.cookies(), [])
    const page = await context.newPage()
    const calls = []
    page.on("request", req => calls.push(req.url()))
    const response = page.waitForResponse(res => res.url() === base + "benchmark-public.json")
    await page.goto(base)
    const data = await response
    assert.equal(data.status(), 200)
    const hash = createHash("sha256").update(await data.body()).digest("hex")
    assert.equal(hash, "1f3ef8725ba0e74581a76c87cc4911049b55ed2b9d721e1973da254e8f510f6b")
    await page.getByText("The paired interval spans zero.", { exact: false }).waitFor()
    assert.equal(await page.locator(".summary").first().locator("strong").innerText(), "XGBoost")
    assert.equal(await page.locator(".serving-summary strong").innerText(), "MPNN")
    assert.match(await page.getByRole("navigation").getByRole("link", { name: "CPU release" }).getAttribute("href"), /releases\/latest$/)
    await page.getByText("Per-seed held-out scores").click()
    await page.getByText("Similarity-band results").click()
    assert.ok(await page.getByRole("region", { name: "Similarity-band benchmark scores" }).isVisible())
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
    await page.locator("video").scrollIntoViewIfNeeded()
    const playback = await page.locator("video").evaluate(async video => {
      video.muted = true
      await video.play()
      const stop = performance.now() + 7000
      while (video.currentTime < 0.2 && performance.now() < stop) {
        await new Promise(resolve => setTimeout(resolve, 75))
      }
      video.pause()
      return { seconds: video.currentTime, duration: video.duration, width: video.videoWidth }
    })
    assert.ok(playback.seconds >= 0.2 && playback.duration > 15 && playback.width >= 960)
    await page.evaluate(() => scrollTo(0, 0))
    await page.screenshot({ path: resolve(output, `${name}.png`), fullPage: true })
    assert.ok(calls.every(url => url.startsWith(base) && !url.includes("/api/")), calls.join("\n"))
    console.log(JSON.stringify({ name, base, hash, playback, apiCalls: 0, startCookies: 0 }))
    await context.close()
  }
} finally {
  await browser.close()
}
