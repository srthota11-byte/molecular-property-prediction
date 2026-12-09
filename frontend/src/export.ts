import type { BatchResult } from "./api"

function textField(value: string) {
  // Neuter spreadsheet expressions before quoting the user-controlled text.
  const risky = /^[\s\u200B-\u200D\u2060]*[=+\-@＝＋－＠]/u.test(value) || /^[\t\r\n]/u.test(value)
  return '"' + (risky ? "'" + value : value).replaceAll('"', '""') + '"'
}

export function exportCsv(result: BatchResult) {
  const header = ["row", "id", "smiles", "canonical_smiles", ...result.models, "error_code", "error"].map(textField)
  const rows = result.rows.map(row => [
    String(row.row), textField(row.id), textField(row.smiles), textField(row.canonical_smiles ?? ""),
    ...result.models.map(id => Number.isFinite(row.predictions[id]) ? String(row.predictions[id]) : ""),
    textField(row.error?.code ?? ""), textField(row.error?.message ?? ""),
  ].join(","))
  return [header.join(","), ...rows].join("\r\n") + "\r\n"
}
