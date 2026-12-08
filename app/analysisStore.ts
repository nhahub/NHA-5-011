import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

/**
 * Local persistence for invoice analyses. Stores the uploaded workbook bytes and
 * the generated inference response so the last analysis can be restored when the
 * app is reopened. Model artifacts are never written here.
 */
export const ANALYSIS_RETENTION_LIMIT = 5;

export type StoredAnalysisDateMode = "latest" | "today" | "custom";

export interface SaveAnalysisInput {
  sourceFile: string;
  analysisMode: StoredAnalysisDateMode;
  requestedDate: string | null;
  workbook: Buffer;
  response: unknown;
}

export interface SavedAnalysisSummary {
  id: number;
  sourceFile: string;
  analysisMode: StoredAnalysisDateMode;
  requestedDate: string | null;
  createdAt: string;
  invoiceRows: number | null;
  customerCount: number | null;
  analysisDate: string | null;
}

export interface SavedAnalysis extends SavedAnalysisSummary {
  response: unknown;
}

export interface DuplicateAnalysisInput {
  workbook: Buffer;
  analysisMode: StoredAnalysisDateMode;
  requestedDate: string | null;
}

export interface LatestStoredWorkbook {
  id: number;
  sourceFile: string;
  analysisMode: StoredAnalysisDateMode;
  requestedDate: string | null;
  workbook: Buffer;
}

export interface PredictionHistoryEntry {
  analysisId: number;
  sourceFile: string;
  analysisMode: StoredAnalysisDateMode;
  requestedDate: string | null;
  createdAt: string;
  analysisDate: string | null;
  customer: unknown | null;
}

export interface AnalysisStore {
  save(input: SaveAnalysisInput): SavedAnalysisSummary;
  latest(): SavedAnalysis | null;
  latestWorkbook(): LatestStoredWorkbook | null;
  findDuplicate(input: DuplicateAnalysisInput): SavedAnalysis | null;
  list(): SavedAnalysisSummary[];
  get(id: number): SavedAnalysis | null;
  predictionHistory(customerId: string): PredictionHistoryEntry[];
  clear(): number;
  close(): void;
}

type SqlRow = Record<string, unknown>;

const DATE_MODES = new Set<StoredAnalysisDateMode>(["latest", "today", "custom"]);

function hashWorkbook(workbook: Buffer): string {
  return createHash("sha256").update(workbook).digest("hex");
}

function asMode(value: unknown): StoredAnalysisDateMode {
  return DATE_MODES.has(value as StoredAnalysisDateMode)
    ? (value as StoredAnalysisDateMode)
    : "latest";
}

function toSummary(row: SqlRow): SavedAnalysisSummary {
  return {
    id: Number(row.id),
    sourceFile: String(row.source_file),
    analysisMode: asMode(row.analysis_mode),
    requestedDate: row.requested_date == null ? null : String(row.requested_date),
    createdAt: String(row.created_at),
    invoiceRows: null,
    customerCount: null,
    analysisDate: null,
  };
}

function responseSummary(response: unknown): Pick<SavedAnalysisSummary, "invoiceRows" | "customerCount" | "analysisDate"> {
  const record = response && typeof response === "object" ? response as Record<string, unknown> : {};
  const invoiceRows = typeof record.invoice_rows === "number" ? record.invoice_rows : null;
  const customerCount = typeof record.customer_count === "number"
    ? record.customer_count
    : Array.isArray(record.customers) ? record.customers.length : null;
  const analysisDate = typeof record.analysis_date === "string" ? record.analysis_date : null;
  return { invoiceRows, customerCount, analysisDate };
}

function toSummaryWithStats(row: SqlRow): SavedAnalysisSummary {
  const summary = toSummary(row);
  if (row.response_json == null) return summary;
  try {
    return { ...summary, ...responseSummary(JSON.parse(String(row.response_json))) };
  } catch {
    return summary;
  }
}

function toSavedAnalysis(row: SqlRow): SavedAnalysis {
  return {
    ...toSummary(row),
    response: JSON.parse(String(row.response_json)),
  };
}

function toPredictionHistoryEntry(row: SqlRow, customerId: string): PredictionHistoryEntry {
  let response: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(String(row.response_json));
    if (parsed && typeof parsed === "object") response = parsed as Record<string, unknown>;
  } catch {
    // A malformed saved response still appears in history without customer details.
  }
  const customers = Array.isArray(response.customers) ? response.customers : [];
  const customer = customers.find((item) => {
    if (!item || typeof item !== "object") return false;
    return (item as Record<string, unknown>).customer_id === customerId;
  }) ?? null;
  return {
    analysisId: Number(row.id),
    sourceFile: String(row.source_file),
    analysisMode: asMode(row.analysis_mode),
    requestedDate: row.requested_date == null ? null : String(row.requested_date),
    createdAt: String(row.created_at),
    analysisDate: typeof response.analysis_date === "string" ? response.analysis_date : null,
    customer,
  };
}

export function createAnalysisStore(databasePath: string): AnalysisStore {
  const isMemory = databasePath === ":memory:";
  if (!isMemory) {
    fs.mkdirSync(path.dirname(path.resolve(databasePath)), { recursive: true });
  }

  const db = new DatabaseSync(databasePath);
  db.exec(`
    CREATE TABLE IF NOT EXISTS analyses (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      source_file TEXT NOT NULL,
      analysis_mode TEXT NOT NULL,
      requested_date TEXT,
      workbook BLOB NOT NULL,
      workbook_hash TEXT,
      response_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS analyses_created_at ON analyses (created_at DESC);
  `);

  const columns = db.prepare("SELECT name FROM pragma_table_info('analyses')").all() as SqlRow[];
  if (!columns.some((column) => column.name === "workbook_hash")) {
    db.exec("ALTER TABLE analyses ADD COLUMN workbook_hash TEXT");
  }
  const pendingHashes = db.prepare("SELECT id, workbook FROM analyses WHERE workbook_hash IS NULL").all() as SqlRow[];
  if (pendingHashes.length > 0) {
    const updateHash = db.prepare("UPDATE analyses SET workbook_hash = ? WHERE id = ?");
    for (const row of pendingHashes) {
      updateHash.run(hashWorkbook(Buffer.from(row.workbook as Uint8Array)), Number(row.id));
    }
  }

  const insert = db.prepare(`
    INSERT INTO analyses (source_file, analysis_mode, requested_date, workbook, workbook_hash, response_json, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `);
  const prune = db.prepare(`
    DELETE FROM analyses
    WHERE id NOT IN (SELECT id FROM analyses ORDER BY id DESC LIMIT ?)
  `);
  const selectLatest = db.prepare(`
    SELECT id, source_file, analysis_mode, requested_date, response_json, created_at
    FROM analyses ORDER BY id DESC LIMIT 1
  `);
  const selectLatestWorkbook = db.prepare(`
    SELECT id, source_file, analysis_mode, requested_date, workbook
    FROM analyses ORDER BY id DESC LIMIT 1
  `);
  const selectDuplicate = db.prepare(`
    SELECT id, source_file, analysis_mode, requested_date, response_json, created_at
    FROM analyses
    WHERE workbook_hash = ? AND analysis_mode = ? AND requested_date IS ?
    ORDER BY id DESC LIMIT 1
  `);
  const selectAll = db.prepare(`
    SELECT id, source_file, analysis_mode, requested_date, response_json, created_at
    FROM analyses ORDER BY id DESC LIMIT ?
  `);
  const selectById = db.prepare(`
    SELECT id, source_file, analysis_mode, requested_date, response_json, created_at
    FROM analyses WHERE id = ?
  `);
  const deleteAll = db.prepare("DELETE FROM analyses");

  return {
    save(input) {
      const createdAt = new Date().toISOString();
      const result = insert.run(
        input.sourceFile,
        input.analysisMode,
        input.requestedDate,
        input.workbook,
        hashWorkbook(input.workbook),
        JSON.stringify(input.response),
        createdAt,
      );
      prune.run(ANALYSIS_RETENTION_LIMIT);
      return {
        id: Number(result.lastInsertRowid),
        sourceFile: input.sourceFile,
        analysisMode: input.analysisMode,
        requestedDate: input.requestedDate,
        createdAt,
        ...responseSummary(input.response),
      };
    },

    latest() {
      const row = selectLatest.get() as SqlRow | undefined;
      if (!row) return null;
      return toSavedAnalysis(row);
    },

    latestWorkbook() {
      const row = selectLatestWorkbook.get() as SqlRow | undefined;
      if (!row || !row.workbook) return null;
      return {
        id: Number(row.id),
        sourceFile: String(row.source_file),
        analysisMode: asMode(row.analysis_mode),
        requestedDate: row.requested_date == null ? null : String(row.requested_date),
        workbook: Buffer.from(row.workbook as Uint8Array),
      };
    },

    findDuplicate(input) {
      const row = selectDuplicate.get(
        hashWorkbook(input.workbook),
        input.analysisMode,
        input.requestedDate,
      ) as SqlRow | undefined;
      if (!row) return null;
      return toSavedAnalysis(row);
    },

    list() {
      const rows = selectAll.all(ANALYSIS_RETENTION_LIMIT) as SqlRow[];
      return rows.map(toSummaryWithStats);
    },

    get(id) {
      if (!Number.isInteger(id) || id <= 0) return null;
      const row = selectById.get(id) as SqlRow | undefined;
      if (!row) return null;
      return toSavedAnalysis(row);
    },

    predictionHistory(customerId) {
      const rows = selectAll.all(ANALYSIS_RETENTION_LIMIT) as SqlRow[];
      return rows.map((row) => toPredictionHistoryEntry(row, customerId));
    },

    clear() {
      const result = deleteAll.run();
      return Number(result.changes);
    },

    close() {
      db.close();
    },
  };
}
