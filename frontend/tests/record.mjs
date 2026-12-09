import assert from "node:assert/strict"
import { mkdir } from "node:fs/promises"
import { resolve } from "node:path"
import { chromium } from "playwright"

const output = resolve(process.env.MOLPROP_RECORD_DIR ?? "../runs/phase5-demo")
const base = process.env.MOLPROP_URL ?? "http://127.0.0.1:8065"
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ channel: "chrome", headless: true })
const size = { width: 1280, height: 920 }
const context = await browser.newContext({ viewport: size, recordVideo: { dir: output, size } })
const page = await context.newPage()
const video = page.video()
async function caption(text) {
  await page.evaluate(text => {
    let overlay = document.getElementById("demo-caption")
    if (!overlay) {
      overlay = document.createElement("div")
      overlay.id = "demo-caption"
      Object.assign(overlay.style, {
        position: "fixed", zIndex: "999", bottom: "12px", left: "50%", transform: "translateX(-50%)",
        color: "white", background: "#182b25", padding: "8px 18px", borderRadius: "7px",
        boxShadow: "0 2px 12px #0004", font: "600 16px system-ui", textAlign: "center", pointerEvents: "none",
      })
      document.body.append(overlay)
    }
    overlay.textContent = text
  }, text)
}
try {
  await page.goto(base)
  await page.getByRole("heading", { name: "Predict aqueous solubility" }).waitFor()
  await caption("MolProp Studio · local CPU prediction for research and education")
  await page.waitForTimeout(3000)
  await caption("Single molecule · compare two frozen models on aspirin")
  await page.getByRole("checkbox", { name: /XGBoost/ }).check()
  await page.getByRole("button", { name: "Predict solubility" }).click()
  await page.getByTestId("molecule-image").waitFor()
  await page.waitForTimeout(4200)
  await page.evaluate(() => document.getElementById("demo-caption").remove())
  await page.screenshot({ path: resolve(output, "preview.png") })
  await caption("RDKit depiction · zoom, use arrow keys to pan, and reset")
  await page.getByRole("button", { name: "Zoom in" }).click()
  await page.getByLabel(/Molecule canvas/).focus()
  await page.keyboard.press("ArrowRight")
  await page.waitForTimeout(4200)
  await page.getByRole("button", { name: "Reset depiction" }).click()
  await page.getByRole("navigation").getByRole("link", { name: "Batch" }).click()
  await page.getByRole("heading", { name: "Predict a batch" }).waitFor()
  await caption("Batch prediction · UTF-8 CSV with demonstration structures")
  await page.getByLabel("CSV file").setInputFiles({ name: "demo-molecules.csv", mimeType: "text/csv",
    buffer: Buffer.from("id,smiles\nethanol,CCO\ndisconnected,CC.O\nacetate,CC(=O)[O-]\ninvalid,not-smiles\n") })
  await page.waitForTimeout(3200)
  await page.getByRole("button", { name: "Run batch predictions" }).click()
  await page.getByText("2 successful · 2 with errors").waitFor()
  await page.getByRole("region", { name: "Batch prediction table" }).scrollIntoViewIfNeeded()
  await caption("Mixed results · two predictions and two row-level errors")
  await page.waitForTimeout(4200)
  await caption("Download the displayed rows · no new inference request")
  const download = page.waitForEvent("download")
  await page.getByRole("button", { name: "Download CSV" }).click()
  assert.equal((await download).suggestedFilename(), "molprop-predictions.csv")
  await page.waitForTimeout(4300)
  await page.getByRole("navigation").getByRole("link", { name: "Benchmark" }).click()
  await page.getByText("The paired interval spans zero.", { exact: false }).waitFor()
  await caption("Frozen benchmark · XGBoost leads by test MAE; MPNN stays the serving default")
  await page.waitForTimeout(6000)
  await caption("Release includes the verified CPU bundle and the same aggregate benchmark")
  await page.waitForTimeout(4200)
} finally {
  await context.close()
  await video.saveAs(resolve(output, "walkthrough.webm"))
  await browser.close()
}
