import { useEffect, useState } from "react"
import type { FormEvent, KeyboardEvent, PointerEvent, ReactNode } from "react"
import { createRoot } from "react-dom/client"
import { Activity, ArrowRight, Atom, BarChart3, ChevronDown, CircleCheck, Download, FileSpreadsheet, FlaskConical, Info, Minus, Move, Plus, RotateCcw, Upload } from "lucide-react"
import { api } from "./api"
import type { BatchResult, Benchmark, Catalog, Metric, Model, Single } from "./api"
import { exportCsv } from "./export"
import "./style.css"

const number = new Intl.NumberFormat("en-US")
const fmt = (value: number | null | undefined, digits = 3) => value == null ? "—" : value.toFixed(digits)
const errorText = (error: unknown) => error instanceof Error ? error.message : "The local request could not complete."
const examples = [
  { name: "Aspirin", smiles: "CC(=O)Oc1ccccc1C(=O)O" },
  { name: "Caffeine", smiles: "Cn1c(=O)c2c(ncn2C)n(C)c1=O" },
  { name: "Ethanol", smiles: "CCO" },
]
const views = ["predict", "batch", "benchmark"] as const
const pages = import.meta.env.MODE === "pages"
const sourceUrl = "https://github.com/srthota11-byte/molecular-property-prediction"
type View = typeof views[number]
const currentView = (): View => views.find(view => "#" + view === window.location.hash) ?? "predict"
const titles = {
  predict: ["Predict aqueous solubility", "Enter a SMILES string to estimate solubility and inspect the molecular structure."],
  batch: ["Predict a batch", "Upload a CSV of SMILES strings and export the results for further analysis."],
  benchmark: ["Frozen benchmark", "Compare measured accuracy and speed on the project’s AqSolDB split."],
}

function PanelHead({ icon, title, detail }: { icon: ReactNode; title: string; detail?: string }) {
  return <div className="panel-head"><span className="panel-icon">{icon}</span><div><h2>{title}</h2>{detail && <p>{detail}</p>}</div></div>
}

function ModelChoices({ catalog, chosen, setChosen }: { catalog: Catalog; chosen: string[]; setChosen: (ids: string[]) => void }) {
  return <fieldset className="choices"><legend>Models <span>{chosen.length} selected</span></legend>
    <div className="model-options">{catalog.models.map(model =>
      <label className={"model-option " + (chosen.includes(model.id) ? "selected" : "")} key={model.id}>
        <input type="checkbox" checked={chosen.includes(model.id)}
          onChange={event => setChosen(event.target.checked ? [...chosen, model.id] : chosen.filter(id => id !== model.id))} />
        <span><strong>{model.label}</strong><small>{model.family}</small></span>
        {model.id === catalog.default && <span className="pill">Default</span>}
      </label>,
    )}</div>
    <p className="choice-note">{catalog.models.find(model => model.id === catalog.default)?.label} is the validation-selected default.</p>
  </fieldset>
}

function Notice({ message }: { message: string }) {
  return <div className="notice" role="alert"><Info size={17} /><span>{message}</span></div>
}

function Depiction({ result }: { result: Single | null }) {
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [drag, setDrag] = useState<{ x: number; y: number; panX: number; panY: number } | null>(null)
  const reset = () => { setZoom(1); setPan({ x: 0, y: 0 }) }
  const scale = (factor: number) => setZoom(value => Math.max(0.5, Math.min(3, value * factor)))
  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (!result || event.button !== 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    setDrag({ x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y })
  }
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (drag) setPan({ x: drag.panX + event.clientX - drag.x, y: drag.panY + event.clientY - drag.y })
  }
  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const steps: Record<string, [number, number]> = { ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16] }
    const step = steps[event.key]
    if (result && step) {
      event.preventDefault()
      setPan(value => ({ x: value.x + step[0], y: value.y + step[1] }))
    }
  }
  return <section className="panel depiction" aria-label="Molecular structure">
    <PanelHead icon={<Atom size={21} />} title="Molecular structure" detail="RDKit 2D depiction" />
    <div className={"canvas " + (result ? "movable" : "")} tabIndex={result ? 0 : undefined} aria-label="Molecule canvas. Use arrow keys to pan."
      onPointerDown={onPointerDown} onPointerMove={onPointerMove} onLostPointerCapture={() => setDrag(null)} onKeyDown={onKey}>
      {result ? <img data-testid="molecule-image" alt="Two-dimensional depiction of the submitted molecule"
        draggable={false} src={`data:image/png;base64,${result.png_base64}`}
        style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }} /> :
        <div className="canvas-empty"><div><Atom size={44} strokeWidth={1.3} /></div><strong>Structure preview</strong><p>Run a prediction to see the molecule.</p></div>}
      <span className="canvas-corner">2D</span>
    </div>
    <div className="depiction-tools"><span className="pan-hint"><Move size={15} /> Drag to pan</span>
      <div className="tool-group">
        <button type="button" aria-label="Zoom out" title="Zoom out" disabled={!result} onClick={() => scale(1 / 1.25)}><Minus size={17} /></button>
        <output aria-label="Zoom level">{Math.round(zoom * 100)}%</output>
        <button type="button" aria-label="Zoom in" title="Zoom in" disabled={!result} onClick={() => scale(1.25)}><Plus size={17} /></button>
      </div>
      <button className="icon-button" type="button" aria-label="Reset depiction" title="Reset depiction" disabled={!result}
        onClick={reset}><RotateCcw size={16} /></button>
    </div>
    <div className="canonical"><span>Canonical SMILES</span><code>{result?.canonical_smiles ?? "—"}</code></div>
  </section>
}

function PredictView({ catalog }: { catalog: Catalog }) {
  const [smiles, setSmiles] = useState(examples[0].smiles)
  const [chosen, setChosen] = useState([catalog.default])
  const [result, setResult] = useState<Single | null>(null)
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  async function submit(event: FormEvent) {
    event.preventDefault()
    setBusy(true); setError(""); setResult(null)
    try {
      const response = await api<Single>("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles, models: chosen }),
      })
      setResult(response); setRevision(value => value + 1)
    } catch (issue) { setError(errorText(issue)) } finally { setBusy(false) }
  }
  return <div className="work-grid">
    <section className="panel prediction-panel">
      <PanelHead icon={<FlaskConical size={21} />} title="Molecule input" detail="Compare as many as four frozen models." />
      <form onSubmit={submit}>
        <label className="input-label" htmlFor="smiles">SMILES string</label>
        <textarea id="smiles" spellCheck={false} autoCapitalize="off" maxLength={catalog.limits.smiles_characters} rows={2}
          placeholder="e.g. CCO" value={smiles} onChange={event => setSmiles(event.target.value)} />
        <div className="examples"><span>Try an example</span>{examples.map(example =>
          <button type="button" key={example.name} onClick={() => setSmiles(example.smiles)}>{example.name}</button>)}</div>
        <ModelChoices catalog={catalog} chosen={chosen} setChosen={setChosen} />
        <button className="primary" type="submit" disabled={busy || chosen.length === 0 || !smiles.trim()}>
          {busy ? "Predicting…" : "Predict solubility"} <ArrowRight size={17} />
        </button>
        {busy && <p className="status-line" role="status">Running local CPU inference.</p>}
      </form>
      {error && <Notice message={error} />}
      <div className="prediction-results" aria-live="polite">
        <div className="section-label"><h2>Predicted solubility</h2><span>log₁₀(mol/L)</span></div>
        {result ? <div className="results-grid">{Object.entries(result.predictions).map(([id, value]) =>
          <div className="result" key={id}><strong>{fmt(value)}</strong><span>{catalog.models.find(model => model.id === id)?.label ?? id}</span></div>)}</div> :
          <p className="empty-text">{busy ? "Waiting for model outputs…" : "Predictions will appear here."}</p>}
      </div>
    </section>
    <Depiction result={result} key={revision} />
  </div>
}

function ScrollTable({ name, children }: { name: string; children: ReactNode }) {
  return <div className="table-scroll" tabIndex={0} role="region" aria-label={name}><table>{children}</table></div>
}

function BatchView({ catalog }: { catalog: Catalog }) {
  const [file, setFile] = useState<File | null>(null)
  const [chosen, setChosen] = useState([catalog.default])
  const [result, setResult] = useState<BatchResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const label = (id: string) => catalog.models.find(model => model.id === id)?.label ?? id
  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file) return
    setResult(null); setError("")
    if (file.size > catalog.limits.csv_bytes) { setError("The CSV file exceeds 256 KiB."); return }
    setBusy(true)
    try {
      const query = new URLSearchParams(chosen.map(id => ["model", id]))
      setResult(await api<BatchResult>(`/api/batch?${query}`, { method: "POST", headers: { "Content-Type": "text/csv" }, body: file }))
    } catch (issue) { setError(errorText(issue)) } finally { setBusy(false) }
  }
  function download() {
    if (!result) return
    const url = URL.createObjectURL(new Blob([exportCsv(result)], { type: "text/csv;charset=utf-8" }))
    const link = document.createElement("a")
    link.href = url; link.download = "molprop-predictions.csv"; link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1500)
  }
  const failed = result?.rows.filter(row => row.error).length ?? 0
  return <>
    <div className="work-grid batch-grid">
      <section className="panel">
        <PanelHead icon={<Upload size={21} />} title="Upload molecules" detail="UTF-8 CSV · 500 data rows · 256 KiB" />
        <form onSubmit={upload}>
          <label className="input-label" htmlFor="csv">CSV file</label><input type="file" id="csv" accept=".csv,text/csv" onChange={event => setFile(event.target.files?.[0] ?? null)} />
          <ModelChoices catalog={catalog} chosen={chosen} setChosen={setChosen} />
          <button className="primary" type="submit" disabled={!file || chosen.length === 0 || busy}>{busy ? "Predicting batch…" : "Run batch predictions"}<ArrowRight size={17} /></button>
          {busy && <p className="status-line" role="status">Processing the uploaded rows.</p>}
        </form>
        {error && <Notice message={error} />}
      </section>
      <section className="panel csv-guide"><PanelHead icon={<FileSpreadsheet size={21} />} title="CSV format" />
        <p>Include a <code>smiles</code> header. Add an <code>id</code> column to carry your own identifiers through to the export.</p>
        <pre>{"id,smiles\naspirin,CC(=O)Oc1ccccc1C(=O)O\nethanol,CCO"}</pre>
        <p>Rows stay in upload order, including duplicates. Each structure can contain up to {catalog.limits.atoms} atoms and {number.format(catalog.limits.smiles_characters)} SMILES characters.</p>
      </section>
    </div>
    <section className="panel batch-results" aria-label="Batch results">
      <div className="split-head"><PanelHead icon={<Activity size={21} />} title="Batch results" detail={result ? `${result.rows.length - failed} successful · ${failed} with errors · log₁₀(mol/L)` : "Predictions and row-level errors will appear here."} />
        <button className="secondary" type="button" onClick={download} disabled={!result}><Download size={17} /> Download CSV</button></div>
      {result && <ScrollTable name="Batch prediction table">
        <thead><tr><th>Row</th><th>ID</th><th>Input SMILES</th><th>Canonical SMILES</th>{result.models.map(id => <th key={id}>{label(id)}</th>)}<th>Status</th></tr></thead>
        <tbody>{result.rows.map(row => <tr key={row.row}><td>{row.row}</td><td>{row.id || "—"}</td><td><code>{row.smiles}</code></td>
          <td><code>{row.canonical_smiles ?? "—"}</code></td>{result.models.map(id => <td key={id}>{fmt(row.predictions[id])}</td>)}
          <td className={row.error ? "row-error" : "row-ok"}>{row.error?.message ?? "Predicted"}</td></tr>)}</tbody>
      </ScrollTable>}
    </section>
  </>
}

const metricKeys: Metric[] = ["mae", "rmse", "r2"]
function Interval({ data }: { data: Benchmark["paired_uncertainty"] }) {
  const min = Math.min(data.lower, 0) - 0.006
  const max = Math.max(data.upper, 0) + 0.006
  const pos = (value: number) => 100 * (value - min) / (max - min)
  const spans = data.lower <= 0 && data.upper >= 0
  return <section className="panel"><PanelHead icon={<Activity size={21} />} title="Paired MAE difference" detail="MPNN minus XGBoost · log₁₀(mol/L)" />
    <div className="interval-values"><strong>{data.point >= 0 ? "+" : ""}{fmt(data.point, 4)}</strong><span>95% interval [{fmt(data.lower, 4)}, {fmt(data.upper, 4)}]</span></div>
    <div className="interval-track" aria-hidden="true"><i style={{ left: pos(0) + "%" }} /><b style={{ left: pos(data.lower) + "%", width: pos(data.upper) - pos(data.lower) + "%" }} /><em style={{ left: pos(data.point) + "%" }} /></div>
    <div className="interval-labels"><span>Favors MPNN</span><span>Favors XGBoost</span></div>
    <p className="panel-note">{spans ? "The paired interval spans zero." : "The paired interval excludes zero."} Based on {number.format(data.molecules)} molecules and {number.format(data.settings.replicates)} component-bootstrap draws.</p>
  </section>
}

function BenchmarkView({ models, path = "/api/benchmark" }: { models: Pick<Model, "id" | "label">[]; path?: string }) {
  const [data, setData] = useState<Benchmark | null>(null)
  const [error, setError] = useState("")
  const [device, setDevice] = useState("all")
  const [batch, setBatch] = useState("all")
  const [bandMetric, setBandMetric] = useState<Metric>("mae")
  useEffect(() => {
    const controller = new AbortController()
    api<Benchmark>(path, { signal: controller.signal }).then(setData)
      .catch(issue => { if (!controller.signal.aborted) setError(errorText(issue)) })
    return () => controller.abort()
  }, [path])
  if (error) return <Notice message={error} />
  if (!data) return <p role="status">Loading benchmark results…</p>
  const label = (id: string) => models.find(model => model.id === id)?.label ?? id
  const ranked = Object.entries(data.models).sort((a, b) => (a[1].aggregate.mae.mean ?? Infinity) - (b[1].aggregate.mae.mean ?? Infinity))
  return <>
    <div className="summary-grid">
      <div className="summary"><span>Held-out MAE leader</span><strong>{label(data.held_out_first_by_mean_mae)}</strong><small>{fmt(ranked[0][1].aggregate.mae.mean, 4)} mean MAE · log₁₀(mol/L)</small></div>
      <div className="summary serving-summary"><span>Validation-selected serving default</span><strong>{label(data.serving_default.replace(/-\d+$/, ""))}</strong><small>Seed 11 · CPU inference in this app</small></div>
      <div className="summary"><span>Common test coverage</span><strong>{number.format(data.coverage.common_rows)} / {number.format(data.coverage.test_rows)}</strong><small>{data.coverage.test_components} components · {data.coverage.prediction_failures} prediction failures</small></div>
    </div>
    <div className="work-grid benchmark-grid">
      <section className="panel"><PanelHead icon={<BarChart3 size={21} />} title="Held-out accuracy" detail="MAE and RMSE in log₁₀(mol/L). R² is dimensionless." />
        <ScrollTable name="Held-out accuracy"><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
          <tbody>{ranked.map(([id, entry]) => <tr key={id}><th scope="row">{label(id)}</th>{metricKeys.map(metric =>
            <td key={metric}>{fmt(entry.aggregate[metric].mean, 4)}{entry.aggregate[metric].sample_sd != null && <small>± {fmt(entry.aggregate[metric].sample_sd, 4)}</small>}</td>)}</tr>)}</tbody></ScrollTable>
      </section>
      <Interval data={data.paired_uncertainty} />
    </div>
    <section className="panel timing"><PanelHead icon={<Activity size={21} />} title="Inference throughput"
      detail={`Median molecules/s · ${data.timing_settings.rows} validation molecules · ${data.timing_settings.passes} timed passes`} />
      <div className="filters"><label><span id="timing-device">Device</span><select aria-labelledby="timing-device" value={device} onChange={event => setDevice(event.target.value)}><option value="all">All devices</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>
        <label><span id="timing-batch">Batch size</span><select aria-labelledby="timing-batch" value={batch} onChange={event => setBatch(event.target.value)}><option value="all">All batch sizes</option><option>1</option><option>128</option></select></label></div>
      <ScrollTable name="Inference timing table"><thead><tr><th>Model</th><th>Device</th><th>Batch</th><th>Boundary</th><th>Molecules/s</th></tr></thead>
        <tbody>{data.inference.filter(item => (device === "all" || device === item.device) && (batch === "all" || batch === String(item.batch_size))).map(item =>
          <tr key={[item.family, item.device, item.batch_size, item.boundary].join()}><th scope="row">{label(item.family)}</th><td>{item.device.toUpperCase()}<small>{data.hardware[item.family + "/" + item.device]?.label}</small></td><td>{item.batch_size}</td>
            <td>{item.boundary === "model_only" ? "Model only" : "SMILES to prediction"}</td><td>{number.format(Math.round(item.median_molecules_per_second))}</td></tr>)}</tbody></ScrollTable>
      <p className="panel-note">Model only starts with prepared inputs. SMILES to prediction includes parsing, features, batching, and transfers.</p>
    </section>
    <div className="benchmark-details">
      <details className="panel"><summary>Per-seed held-out scores <ChevronDown size={18} /></summary>
        <ScrollTable name="Per-seed benchmark scores"><thead><tr><th>Model</th><th>Seed</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
          <tbody>{ranked.flatMap(([id, entry]) => entry.fits.map(fit => <tr key={id + String(fit.seed)}><th scope="row">{label(id)}</th><td>{fit.seed ?? "Fixed"}</td>{metricKeys.map(metric => <td key={metric}>{fmt(fit.held_out[metric], 4)}</td>)}</tr>))}</tbody>
        </ScrollTable>
      </details>
      <details className="panel"><summary>Similarity-band results <ChevronDown size={18} /></summary>
        <p className="panel-note">Maximum Morgan Tanimoto similarity to the training fold. Table values are means across fits.</p>
        <div className="filters"><label><span id="similarity-metric">Similarity metric</span><select aria-labelledby="similarity-metric" value={bandMetric} onChange={event => setBandMetric(event.target.value as Metric)}>
          <option value="mae">MAE</option><option value="rmse">RMSE</option><option value="r2">R²</option>
        </select></label></div>
        <ScrollTable name="Similarity-band benchmark scores"><thead><tr><th>Similarity</th><th>Common rows</th>{ranked.map(([id]) => <th key={id}>{label(id)}</th>)}</tr></thead>
          <tbody>{data.similarity_bands.map(band => <tr key={band.lower}><th scope="row">{fmt(band.lower, 1)}–{fmt(band.upper, 1)}{band.upper_inclusive ? " inclusive" : ""}</th><td>{band.common_rows}</td>{ranked.map(([id]) => <td key={id}>{fmt(band.models[id]?.[bandMetric].mean, 4)}</td>)}</tr>)}</tbody>
        </ScrollTable>
      </details>
    </div>
    <p className="benchmark-foot">{data.benchmark} · {number.format(data.split_sizes.train)} train / {number.format(data.split_sizes.validation)} validation / {number.format(data.split_sizes.test)} test. {data.limitations[0]}</p>
  </>
}

function App() {
  const [view, setView] = useState(currentView)
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [error, setError] = useState("")
  useEffect(() => {
    const change = () => setView(currentView())
    window.addEventListener("hashchange", change)
    return () => window.removeEventListener("hashchange", change)
  }, [])
  useEffect(() => { api<Catalog>("/api/models").then(setCatalog).catch(issue => setError(errorText(issue))) }, [])
  return <>
    <a className="skip" href="#main-content" onClick={event => {
      event.preventDefault()
      document.getElementById("main-content")?.focus()
    }}>Skip to content</a>
    <header className="topbar"><div className="frame top-inner">
      <a href="#predict" className="brand"><span><Atom size={23} /></span> MolProp Studio</a>
      <nav aria-label="Workspace">{views.map((item, index) => {
        const Icon = [FlaskConical, FileSpreadsheet, BarChart3][index]
        return <a key={item} href={"#" + item} aria-current={view === item ? "page" : undefined}><Icon size={16} />{item[0].toUpperCase() + item.slice(1)}</a>
      })}</nav>
      <span className="runtime"><i /> Local CPU</span>
    </div></header>
    <main id="main-content" className="frame" tabIndex={-1}>
      <div className="hero"><div><p className="eyebrow">AQSolDB <span /> Solubility models</p><h1>{titles[view][0]}</h1><p>{titles[view][1]}</p></div>
        <div className="scope"><Info size={18} /><div><strong>Research and education</strong><p>These estimates use molecular structure. Experimental conditions can affect actual solubility.</p></div></div>
      </div>
      {error ? <Notice message={error} /> : !catalog ? <p role="status">Connecting to local models…</p> :
        view === "predict" ? <PredictView catalog={catalog} /> : view === "batch" ? <BatchView catalog={catalog} /> : <BenchmarkView models={catalog.models} />}
    </main>
    <footer className="frame"><span><CircleCheck size={15} /> Local inference with frozen models</span><a href="#benchmark">AqSolDB benchmark <ArrowRight size={14} /></a></footer>
  </>
}

function PagesApp() {
  const labels = [
    { id: "mpnn", label: "MPNN" }, { id: "xgb_morgan_descriptors", label: "XGBoost" },
    { id: "ridge_descriptors", label: "Ridge" }, { id: "train_median", label: "Train median" },
  ]
  const base = import.meta.env.BASE_URL
  return <>
    <header className="topbar"><div className="frame top-inner">
      <a className="brand" href={base}><span><Atom size={23} /></span> MolProp Studio</a>
      <nav aria-label="Project"><a href={sourceUrl}>Source</a><a href={sourceUrl + "/releases/latest"}>CPU release</a><a href={base + "#walkthrough"}>Walkthrough</a></nav>
    </div></header>
    <main className="frame">
      <div className="hero"><div><p className="eyebrow">AqSolDB <span /> Solubility models</p>
        <h1>Frozen benchmark</h1><p>Measured accuracy and speed on the project’s scaffold-aware split.</p></div>
        <div className="scope"><Info size={18} /><div><strong>Research and education</strong><p>These estimates use molecular structure. Experimental conditions can affect actual solubility.</p></div></div>
      </div>
      <BenchmarkView models={labels} path={base + "benchmark-public.json"} />
      <section className="panel timing" id="walkthrough"><PanelHead icon={<FlaskConical size={21} />} title="Prediction walkthrough"
        detail="Single prediction, molecule inspection, batch export and benchmark results." />
        <video className="walkthrough" controls preload="metadata" src={base + "walkthrough.mp4"}>
          <track kind="captions" srcLang="en" label="English" src={base + "walkthrough.vtt"} />
          <a href={base + "walkthrough.mp4"}>Download walkthrough</a>
        </video>
        <p className="panel-note">The local CPU app accepts up to 500 rows per CSV, 256 KiB per upload, and 256 atoms and 2,048 SMILES characters per molecule.</p>
      </section>
    </main>
    <footer className="frame"><a href={base + "benchmark-public.json"}>Benchmark JSON <ArrowRight size={14} /></a>
      <a href={sourceUrl + "/releases/latest"}>Download CPU release <Download size={14} /></a></footer>
  </>
}

createRoot(document.getElementById("root")!).render(pages ? <PagesApp /> : <App />)
