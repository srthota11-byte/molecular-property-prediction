import assert from "node:assert/strict"
import { mkdir, readFile, writeFile } from "node:fs/promises"
import { resolve } from "node:path"
import { chromium } from "playwright"
import { exportCsv } from "../src/export.ts"

const base = process.env.MOLPROP_URL ?? "http://127.0.0.1:8000"
const evidence = resolve(process.env.MOLPROP_EVIDENCE ?? "../runs/phase4-evidence/windows")
await mkdir(evidence, { recursive: true })
const formula = '.contains, "quotes"'
const fixtureExport = exportCsv({
  models: ["mpnn"], target: "", rows: [
    {row: 1, id: '  =SUM(1,2)', smiles: '\t+evil', canonical_smiles: formula, predictions: {mpnn: -2.3}, error: null},
    {row: 2, id: ' \u200B@START()', smiles: '-cmd', canonical_smiles: null, predictions: {}, error: null},
  ],
})
assert.ok(fixtureExport.includes(`"'  =SUM(1,2)","'\t+evil",".contains, ""quotes""",-2.3`))
assert.ok(fixtureExport.includes(`"' \u200B@START()","'-cmd"`))
const browser = await chromium.launch({ channel: process.env.MOLPROP_BROWSER_CHANNEL === "bundled" ? undefined : "chrome", headless: true })
const results = []
try {
  const publicData = await (await fetch(base + "/benchmark-public.json")).json()
  assert.equal(publicData.models.xgb_morgan_descriptors.aggregate.mae.mean, 0.7640021193179157)
  assert.equal(publicData.paired_uncertainty.upper, 0.03812991935556823)
  assert.doesNotMatch(JSON.stringify(publicData), /libxgboost|[A-Z]:\\\\|mol-[0-9a-f]{64}|held_out\/test_labels/i)
  for (const [name, viewport] of Object.entries({ desktop: { width: 1440, height: 1000 }, narrow: { width: 390, height: 844 } })) {
    const context = await browser.newContext({ viewport, acceptDownloads: true })
    const page = await context.newPage()
    const errors = []
    const foreign = []
    const post = []
    page.on("pageerror", error => errors.push(error.message))
    page.on("request", request => {
      if (!request.url().startsWith(base) && !request.url().startsWith("data:")) foreign.push(request.url())
      if (request.method() === "POST") post.push(request.url())
    })
    const screenshot = async label => {
      const width = await page.evaluate(() => document.documentElement.scrollWidth)
      assert.ok(width <= viewport.width, `Unexpected page overflow at ${name}/${label}: ${width}`)
      await page.screenshot({ path: resolve(evidence, `${name}-${label}.png`), fullPage: true })
    }
    await page.goto(base)
    await page.getByRole("checkbox", { name: /XGBoost/ }).check()
    const singleResponse = page.waitForResponse(res => new URL(res.url()).pathname === "/api/predict")
    await page.getByRole("button", { name: "Predict solubility" }).click()
    const single = await (await singleResponse).json()
    assert.deepEqual(Object.keys(single.predictions).sort(), ["mpnn", "xgb_morgan_descriptors"])
    const image = page.getByTestId("molecule-image")
    await image.waitFor()
    assert.ok(await image.evaluate(async img => { await img.decode(); return img.naturalWidth > 0 }))
    await page.getByRole("button", { name: "Zoom in" }).click()
    assert.match(await image.getAttribute("style"), /scale\(1.25\)/)
    const canvas = page.getByLabel(/Molecule canvas/)
    await canvas.focus()
    await page.keyboard.press("ArrowRight")
    assert.match(await image.getAttribute("style"), /translate\(16px/)
    if (name === "desktop") {
      const box = await canvas.boundingBox()
      await page.mouse.move(box.x + 60, box.y + 60)
      await page.mouse.down()
      await page.mouse.move(box.x + 92, box.y + 72, { steps: 3 })
      await page.mouse.up()
      assert.match(await image.getAttribute("style"), /translate\(48px, 12px\)/)
    }
    await page.getByRole("button", { name: "Reset depiction" }).click()
    assert.match(await image.getAttribute("style"), /translate\(0px, 0px\) scale\(1\)/)
    await screenshot("predict")
    await page.getByRole("navigation").getByRole("link", { name: "Batch" }).click()
    await page.getByRole("heading", { name: "Predict a batch" }).waitFor()
    await page.getByRole("checkbox", { name: /XGBoost/ }).check()
    const input = '\ufeffid,smiles\n"  =SUM(1,2)",CC(=O)Oc1ccccc1C(=O)O\nbad,CC.O\nrepeat,CC(=O)Oc1ccccc1C(=O)O\ninvalid,not-smiles\n'
    await page.getByLabel("CSV file").setInputFiles({ name: "fixture.csv", mimeType: "text/csv", buffer: Buffer.from(input) })
    const batchResponse = page.waitForResponse(res => new URL(res.url()).pathname === "/api/batch")
    await page.getByRole("button", { name: "Run batch predictions" }).click()
    const batch = await (await batchResponse).json()
    assert.deepEqual(batch.rows.map(row => row.row), [1, 2, 3, 4])
    assert.deepEqual(batch.models, ["mpnn", "xgb_morgan_descriptors"])
    for (const model of batch.models) {
      assert.ok(Math.abs(batch.rows[0].predictions[model] - batch.rows[2].predictions[model]) <= 1e-5)
    }
    assert.equal(batch.rows[1].error.code, "disconnected_structure")
    assert.equal(batch.rows[3].error.code, "invalid_smiles")
    await page.getByText("2 successful · 2 with errors").waitFor()
    const postBefore = post.length
    const downloadReady = page.waitForEvent("download")
    await page.getByRole("button", { name: "Download CSV" }).click()
    const saved = resolve(evidence, `${name}-predictions.csv`)
    await (await downloadReady).saveAs(saved)
    const csv = await readFile(saved, "utf8")
    assert.equal(csv, exportCsv(batch))
    assert.match(csv, /"'  =SUM\(1,2\)"/)
    assert.match(csv, /,-\d+(?:\.\d+)?,/)
    assert.equal(post.length, postBefore)
    await screenshot("batch")
    await page.getByRole("navigation").getByRole("link", { name: "Benchmark" }).click()
    await page.getByText("The paired interval spans zero.", { exact: false }).waitFor()
    assert.equal(await page.locator(".summary").first().locator("strong").innerText(), "XGBoost")
    assert.equal(await page.locator(".serving-summary strong").innerText(), "MPNN")
    await page.getByLabel("Device", { exact: true }).selectOption("cuda")
    await page.getByLabel("Batch size", { exact: true }).selectOption("128")
    assert.equal(await page.getByRole("region", { name: "Inference timing table" }).locator("tbody tr").count(), 2)
    await page.getByText("Per-seed held-out scores").click()
    await page.getByText("Similarity-band results").click()
    await page.getByLabel("Similarity metric", { exact: true }).selectOption("r2")
    for (const name of ["Per-seed benchmark scores", "Similarity-band benchmark scores"]) {
      assert.ok(await page.getByRole("region", { name }).isVisible())
    }
    await screenshot("benchmark")
    assert.deepEqual(errors, [])
    assert.deepEqual(foreign, [])
    results.push({ name, viewport, single: single.predictions, canonical_smiles: single.canonical_smiles,
      batch_rows: batch.rows.length, errors: batch.rows.filter(row => row.error).map(row => row.error.code),
      zoom_pan_reset: true, csv_formula_neutralized: true, export_added_requests: post.length - postBefore,
      benchmark_leader: "XGBoost", serving_default: "MPNN", pages_without_overflow: 3 })
    await context.close()
  }
  const result = { base, browser: browser.version(), results }
  await writeFile(resolve(evidence, "browser-smoke.json"), JSON.stringify(result, null, 2) + "\n")
  console.log(JSON.stringify(result, null, 2))
} finally { await browser.close() }
