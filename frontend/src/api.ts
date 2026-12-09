export interface Model {
  id: string
  label: string
  family: string
  parameter: string
  value: number | string
  seed: number | null
}
export interface Catalog {
  default: string
  models: Model[]
  limits: { smiles_characters: number; atoms: number; csv_bytes: number; csv_rows: number }
}
export interface Single {
  canonical_smiles: string
  predictions: Record<string, number>
  target: string
  png_base64: string
}
export interface BatchRow {
  row: number
  id: string
  smiles: string
  canonical_smiles: string | null
  predictions: Record<string, number>
  error: { code: string; message: string } | null
}
export interface BatchResult {
  models: string[]
  rows: BatchRow[]
  target: string
}
export type Metric = "mae" | "rmse" | "r2"
export type Score = Record<Metric, number | null>
export type Aggregate = Record<Metric, { mean: number | null; sample_sd: number | null }>
export interface Benchmark {
  benchmark: string
  split_sizes: Record<"train" | "validation" | "test", number>
  models: Record<string, {
    configuration: { parameter: string; value: string | number }
    aggregate: Aggregate
    fits: { seed: number | null; held_out: Score }[]
  }>
  coverage: { common_rows: number; test_rows: number; test_components: number; prediction_failures: number }
  held_out_first_by_mean_mae: string
  serving_default: string
  paired_uncertainty: {
    reference: string; point: number; lower: number; upper: number; molecules: number; components: number
    settings: { replicates: number }
  }
  similarity_bands: {
    lower: number; upper: number; upper_inclusive: boolean; test_rows: number; common_rows: number
    models: Record<string, Aggregate>
  }[]
  inference: {
    family: string; seed: number | null; device: string; batch_size: number; boundary: string
    median_molecules_per_second: number
  }[]
  timing_settings: { rows: number; warmup: number; passes: number }
  hardware: Record<string, { label: string }>
  limitations: string[]
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  const result = await response.json().catch(() => null)
  if (!response.ok) throw new Error(result?.error?.message ?? `Request failed (${response.status}).`)
  return result as T
}
