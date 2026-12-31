import { NextResponse } from "next/server";
import fs from "node:fs";
import path from "node:path";

function parseCsv(text: string): Record<string, string | number>[] {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const vals = line.split(",");
    const row: Record<string, string | number> = {};
    headers.forEach((h, i) => {
      const raw = (vals[i] ?? "").trim();
      if (raw === "inf" || raw === "Infinity") {
        row[h] = "inf";
      } else if (raw !== "" && !Number.isNaN(Number(raw))) {
        row[h] = Number(raw);
      } else {
        row[h] = raw;
      }
    });
    return row;
  });
}

function resolveFirstExisting(candidates: string[]): string | null {
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return null;
}

export async function GET() {
  const cwd = process.cwd();
  const repoRoot = path.resolve(cwd, "..");

  const baselinePath = resolveFirstExisting([
    path.join(cwd, "src", "data", "baseline_comparison.csv"),
    path.join(repoRoot, "results", "baseline_comparison.csv"),
  ]);
  const ablationPath = resolveFirstExisting([
    path.join(cwd, "src", "data", "ablation_comparison.csv"),
    path.join(repoRoot, "results", "ablation_comparison.csv"),
  ]);
  const auditPath = resolveFirstExisting([
    path.join(cwd, "src", "data", "dataset_audit.json"),
    path.join(repoRoot, "data", "dataset_audit.json"),
  ]);

  const benchmarks = baselinePath
    ? parseCsv(fs.readFileSync(baselinePath, "utf-8"))
    : [];
  const ablations = ablationPath
    ? parseCsv(fs.readFileSync(ablationPath, "utf-8"))
    : [];
  const datasetAudit = auditPath
    ? JSON.parse(fs.readFileSync(auditPath, "utf-8"))
    : null;

  return NextResponse.json({
    benchmarks,
    ablations,
    datasetAudit,
  });
}
