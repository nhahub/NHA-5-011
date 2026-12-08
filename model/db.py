"""CIRP SQLite warehouse helpers and additive, transactional analysis history.

Existing warehouse tables/views and public helper call patterns are preserved.
All helpers accept an optional ``db_path`` for isolated databases. ``init_history``
creates only new history tables; it never rewrites warehouse records. Import and
analysis saves are atomic, with stable content keys preventing duplicate saves.
"""

from pathlib import Path
from contextlib import closing
from datetime import date, datetime
from dataclasses import asdict, is_dataclass
from decimal import Decimal
import hashlib
import json
import math
import os
import sqlite3

import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "data" / "cirp.db"


def connect(db_path=None, *, readonly=False):
    path = db_path if db_path is not None else os.environ.get("CIRP_DB_PATH") or DB_PATH
    if readonly:
        con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    else:
        con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def query(sql, params=(), db_path=None):
    """Run any SELECT and return a DataFrame."""
    with closing(connect(db_path, readonly=True)) as con:
        return pd.read_sql_query(sql, con, params=params)


def tables(db_path=None):
    return query(
        "SELECT name, type FROM sqlite_master "
        "WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' "
        "ORDER BY type, name", db_path=db_path,
    )


def risk_list(limit=25, db_path=None):
    return query("SELECT * FROM v_risk_list LIMIT ?", (limit,), db_path)


def segment_summary(db_path=None):
    return query("SELECT * FROM v_segment_summary", db_path=db_path)


def customer_360(customer_id, db_path=None):
    return query("SELECT * FROM v_customer_360 WHERE customer_id = ?", (customer_id,), db_path)


def execute(sql, params=(), db_path=None):
    """Run INSERT / UPDATE / DELETE and save the change."""
    with closing(connect(db_path)) as con, con:
        return con.execute(sql, params).rowcount


def add_note(customer_id, note, db_path=None):
    """Save a note about a customer in the small my_notes table."""
    with closing(connect(db_path)) as con, con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS my_notes ("
            "note_id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "customer_id INTEGER NOT NULL, note TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        con.execute("INSERT INTO my_notes (customer_id, note) VALUES (?, ?)",
                    (int(customer_id), str(note)))


def notes(limit=20, db_path=None):
    return query("SELECT * FROM my_notes ORDER BY note_id DESC LIMIT ?", (limit,), db_path)


def save_customer_state(customer_id, features, predictions=None, note="", db_path=None):
    """Upsert one hand-entered/simulated customer, retaining the original API."""
    with closing(connect(db_path)) as con, con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS customer_state ("
            "customer_id INTEGER PRIMARY KEY, features_json TEXT NOT NULL, "
            "predictions_json TEXT, note TEXT, "
            "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO customer_state (customer_id, features_json, predictions_json, note) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(customer_id) DO UPDATE SET "
            "features_json=excluded.features_json, predictions_json=excluded.predictions_json, "
            "note=excluded.note, updated_at=CURRENT_TIMESTAMP",
            (int(customer_id), json.dumps(features, default=str),
             json.dumps(predictions, default=str) if predictions is not None else None, str(note)),
        )


def customer_state(customer_id=None, limit=20, db_path=None):
    with closing(connect(db_path)) as con:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE name='customer_state' AND type='table'").fetchone()
        if exists is None:
            return pd.DataFrame(columns=["customer_id", "features_json", "predictions_json", "note", "updated_at"])
    if customer_id is not None:
        return query("SELECT * FROM customer_state WHERE customer_id = ?", (int(customer_id),), db_path)
    return query("SELECT * FROM customer_state ORDER BY updated_at DESC LIMIT ?", (limit,), db_path)


def get_workspace_setting(key, default=None, db_path=None):
    """Read one optional workspace setting without creating a table on read."""
    setting_key = str(key).strip()
    if not setting_key:
        raise ValueError("setting key is required")
    with closing(connect(db_path, readonly=True)) as con:
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='workspace_setting'"
        ).fetchone()
        if exists is None:
            return default
        row = con.execute(
            "SELECT setting_value FROM workspace_setting WHERE setting_key = ?",
            (setting_key,),
        ).fetchone()
    return default if row is None else row["setting_value"]


def set_workspace_setting(key, value, db_path=None):
    """Persist one workspace setting through an additive, parameterized table."""
    setting_key = str(key).strip()
    if not setting_key:
        raise ValueError("setting key is required")
    with closing(connect(db_path)) as con, con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS workspace_setting ("
            "setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL, "
            "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO workspace_setting(setting_key, setting_value) VALUES (?, ?) "
            "ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value, "
            "updated_at=CURRENT_TIMESTAMP",
            (setting_key, str(value)),
        )


_HISTORY_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS import_batch (
        batch_id INTEGER PRIMARY KEY, source_name TEXT NOT NULL,
        file_hash TEXT NOT NULL UNIQUE, content_hash TEXT NOT NULL,
        row_count INTEGER NOT NULL, error_count INTEGER NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS import_invoice (
        invoice_pk INTEGER PRIMARY KEY, batch_id INTEGER NOT NULL REFERENCES import_batch(batch_id),
        invoice_id TEXT NOT NULL, customer_id TEXT NOT NULL, invoice_date TEXT NOT NULL,
        country TEXT, status TEXT, UNIQUE(batch_id, invoice_id), UNIQUE(batch_id, invoice_pk))""",
    """CREATE TABLE IF NOT EXISTS import_line (
        line_id INTEGER PRIMARY KEY, batch_id INTEGER NOT NULL REFERENCES import_batch(batch_id),
        invoice_pk INTEGER NOT NULL, line_number INTEGER NOT NULL,
        product_id TEXT, description TEXT, quantity REAL NOT NULL CHECK(quantity != 0),
        unit_price REAL CHECK(unit_price >= 0), line_json TEXT NOT NULL,
        UNIQUE(batch_id, line_number),
        FOREIGN KEY(batch_id, invoice_pk) REFERENCES import_invoice(batch_id, invoice_pk))""",
    """CREATE TABLE IF NOT EXISTS import_error (
        error_id INTEGER PRIMARY KEY, batch_id INTEGER NOT NULL REFERENCES import_batch(batch_id),
        error_number INTEGER NOT NULL, row_number INTEGER, error_json TEXT NOT NULL,
        UNIQUE(batch_id, error_number))""",
    """CREATE TABLE IF NOT EXISTS analysis_run (
        run_id INTEGER PRIMARY KEY, run_key TEXT NOT NULL UNIQUE, content_hash TEXT NOT NULL,
        batch_id INTEGER REFERENCES import_batch(batch_id), analysis_date TEXT NOT NULL,
        feature_version TEXT NOT NULL, customer_count INTEGER NOT NULL,
        diagnostics_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS feature_snapshot (
        snapshot_id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES analysis_run(run_id),
        customer_id TEXT NOT NULL, analysis_date TEXT NOT NULL, feature_version TEXT NOT NULL,
        features_json TEXT NOT NULL, UNIQUE(run_id, customer_id))""",
    """CREATE TABLE IF NOT EXISTS model_prediction (
        prediction_id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL,
        customer_id TEXT NOT NULL, model_name TEXT NOT NULL, result_json TEXT NOT NULL,
        UNIQUE(run_id, customer_id, model_name),
        FOREIGN KEY(run_id, customer_id) REFERENCES feature_snapshot(run_id, customer_id))""",
    """CREATE TABLE IF NOT EXISTS model_comparison (
        comparison_id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, customer_id TEXT NOT NULL,
        model_a TEXT NOT NULL, model_b TEXT NOT NULL, comparison_json TEXT NOT NULL,
        UNIQUE(run_id, customer_id, model_a, model_b),
        FOREIGN KEY(run_id, customer_id, model_a)
            REFERENCES model_prediction(run_id, customer_id, model_name),
        FOREIGN KEY(run_id, customer_id, model_b)
            REFERENCES model_prediction(run_id, customer_id, model_name))""",
    "CREATE INDEX IF NOT EXISTS idx_import_line_batch ON import_line(batch_id)",
    "CREATE INDEX IF NOT EXISTS idx_import_invoice_identity ON import_invoice(invoice_id)",
    "CREATE INDEX IF NOT EXISTS idx_feature_history_customer ON feature_snapshot(customer_id, run_id)",
    "CREATE INDEX IF NOT EXISTS idx_analysis_history_date ON analysis_run(analysis_date)",
    "CREATE INDEX IF NOT EXISTS idx_history_model ON model_prediction(model_name, run_id)",
)


def init_history(db_path=None):
    """Idempotently create history tables/indexes, leaving warehouse objects intact."""
    with closing(connect(db_path)) as con, con:
        for statement in _HISTORY_SCHEMA:
            con.execute(statement)


def _json_value(value):
    """Convert pandas/numpy scalars and missing values to portable strict JSON."""
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Non-finite decimal value cannot be saved")
        return str(value)
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _json_value(value.item())
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            raise ValueError("Non-finite numeric value cannot be saved")
    return value


def _json(value):
    return json.dumps(_json_value(value), sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _records(value):
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    return [asdict(row) if is_dataclass(row) else dict(row) for row in value]


def _timestamp(value):
    try:
        timestamp = pd.to_datetime(value, utc=True)
        if pd.isna(timestamp):
            raise ValueError("Missing timestamp")
        return timestamp.tz_convert(None).isoformat()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("A valid date is required") from exc


def _required_text(value, field):
    value = _json_value(value)
    if value is None or not str(value).strip():
        raise ValueError(f"{field} is required")
    return str(value).strip()


def _existing_id(con, table, id_column, key_column, key, content_hash):
    # Identifiers are internal constants, never values supplied by a caller.
    row = con.execute(f"SELECT {id_column}, content_hash FROM {table} WHERE {key_column} = ?",
                      (key,)).fetchone()
    if row is None:
        return None
    if row["content_hash"] != content_hash:
        raise ValueError(f"{key_column} already exists with different content")
    return row[id_column]


def save_import_batch(lines, source_name, file_hash=None, errors=None, db_path=None):
    """Atomically save normalized invoice lines and ingestion errors; return batch ID.

    Normalized fields are customer_id/invoice_id/invoice_date/product_id/
    description/quantity/unit_price/country/status. Missing price/product/country
    are retained for feature diagnostics. Identical-looking lines within a file
    are retained by line ordinal. A repeated file_hash returns its original batch;
    absent a file hash, normalized content is hashed. Previously saved invoice IDs
    are withheld from later batches, with duplicate_invoice errors persisted;
    new invoices in a mixed batch are retained. A file containing only duplicates
    still creates an auditable errors-only batch. Header conflicts within one
    invoice are rejected. Negative quantities and cancellation invoices are valid.
    Ingestion dataclasses and DataFrames are both accepted. Decimal metadata is
    preserved as text in JSON; SQLite quantities/prices are numeric.
    """
    from src.invoices.validation import normalize_columns, validate_records

    init_history(db_path)
    records = _records(lines)
    error_records = _records(errors)
    # Reuse review validation at the write boundary, even for direct API callers.
    # Legacy history permits unknown prices and repeated lines without explicit
    # line IDs; explicit line identities and all other invariants remain strict.
    canonical_records = normalize_columns(pd.DataFrame(records)).to_dict("records") if records else []
    validated, validation_errors = validate_records(
        canonical_records, allow_missing_price=True, allow_repeated_lines=True)
    if validation_errors:
        details = "; ".join(error.message for error in validation_errors[:5])
        raise ValueError(f"Invalid invoice lines: {details}")
    normalized = []
    for record, line in zip(canonical_records, validated):
        row = _json_value(record)
        canonical = _json_value(asdict(line))
        # Keep exact source decimal/string representations in the audit payload.
        # A return changes its signed quantity; retain the source value separately.
        source_quantity = row.get("quantity")
        if Decimal(str(source_quantity)) != line.quantity:
            row["source_quantity"] = source_quantity
            row["quantity"] = canonical["quantity"]
        canonical.pop("quantity")
        canonical.pop("unit_price")
        row.update(canonical)
        row["invoice_date"] = _timestamp(line.invoice_date)
        row["unit_price"] = None if line.unit_price is None else row.get("unit_price")
        row["source_row"] = record.get("source_row") if record.get("source_row") is not None else line.source_row
        row["source_file"] = line.source_file
        normalized.append(row)
    content_hash = _hash({"lines": normalized, "errors": error_records})
    batch_key = content_hash if file_hash is None else _required_text(file_hash, "file_hash")
    with closing(connect(db_path)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        existing = _existing_id(con, "import_batch", "batch_id", "file_hash", batch_key, content_hash)
        if existing is not None:
            return existing
        # Serialize duplicate detection and writes so concurrent uploads cannot
        # both admit the same invoice. Do not mutate the hashed request payload.
        saved_errors = list(error_records)
        duplicate_ids = set()
        accepted = []
        for row in normalized:
            invoice = row["invoice_id"]
            if invoice in duplicate_ids:
                continue
            if con.execute("SELECT 1 FROM import_invoice WHERE invoice_id=? LIMIT 1", (invoice,)).fetchone():
                duplicate_ids.add(invoice)
                saved_errors.append(dict(row_number=row.get("source_row"), field="invoice_id",
                                         code="duplicate_invoice", value=invoice,
                                         message=f"Invoice {invoice!r} has already been imported."))
            else:
                accepted.append(row)
        batch_id = con.execute(
            "INSERT INTO import_batch(source_name,file_hash,content_hash,row_count,error_count) VALUES (?,?,?,?,?)",
            (str(source_name), batch_key, content_hash, len(accepted), len(saved_errors)),
        ).lastrowid
        invoices = {}
        for number, row in enumerate(accepted, 1):
            header = tuple(row.get(key) for key in ("customer_id", "invoice_date", "country", "status"))
            invoice = row["invoice_id"]
            if invoice in invoices:
                invoice_pk, original_header = invoices[invoice]
                if header != original_header:
                    raise ValueError(f"Inconsistent invoice header: {invoice}")
            else:
                invoice_pk = con.execute(
                    "INSERT INTO import_invoice(batch_id,invoice_id,customer_id,invoice_date,country,status) "
                    "VALUES (?,?,?,?,?,?)", (batch_id, invoice, *header),
                ).lastrowid
                invoices[invoice] = invoice_pk, header
            con.execute(
                "INSERT INTO import_line(batch_id,invoice_pk,line_number,product_id,description,quantity,unit_price,line_json) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (batch_id, invoice_pk, number, row.get("product_id"), row.get("description"),
                 float(row["quantity"]), None if row.get("unit_price") is None else float(row["unit_price"]),
                 _json({**row, "source_file": row.get("source_file") or str(source_name)})),
            )
        for number, error in enumerate(saved_errors, 1):
            con.execute("INSERT INTO import_error(batch_id,error_number,row_number,error_json) VALUES (?,?,?,?)",
                        (batch_id, number, error.get("row_number"), _json(error)))
        return batch_id


def list_import_batches(limit=100, db_path=None):
    return query("SELECT * FROM import_batch ORDER BY batch_id DESC LIMIT ?", (int(limit),), db_path)


def list_import_errors(batch_id, db_path=None):
    """Return persisted row-level errors for one import batch."""
    saved = query(
        "SELECT row_number, error_json FROM import_error WHERE batch_id=? ORDER BY error_number",
        (int(batch_id),), db_path,
    )
    if saved.empty:
        return pd.DataFrame(columns=["row_number", "field", "code", "message", "value"])
    records = []
    for _, row in saved.iterrows():
        error = json.loads(row["error_json"])
        error.setdefault("row_number", row["row_number"])
        records.append(error)
    return pd.DataFrame(records)


def load_invoice_lines(batch_id=None, db_path=None):
    """Load normalized source lines in upload order, optionally for just one batch."""
    sql = "SELECT line_json FROM import_line"
    params = ()
    if batch_id is not None:
        sql += " WHERE batch_id = ?"
        params = (batch_id,)
    saved = query(sql + " ORDER BY batch_id,line_number", params, db_path)
    records = [json.loads(value) for value in saved["line_json"]]
    if records:
        frame = pd.DataFrame(records)
        for field in ("quantity", "unit_price"):
            frame[field] = pd.to_numeric(frame[field], errors="coerce")
        return frame
    return pd.DataFrame(columns=["customer_id", "invoice_id", "invoice_date", "product_id",
                                 "description", "quantity", "unit_price", "country", "status"])


def _unique_records(records, key_fields):
    """Collapse exact retries while rejecting conflicting values at the same key."""
    unique = {}
    for record in records:
        row = _json_value(record)
        for field in key_fields:
            row[field] = _required_text(row.get(field), field)
        key = tuple(row[field] for field in key_fields)
        if key in unique and _json(unique[key]) != _json(row):
            raise ValueError(f"Conflicting duplicate {key_fields}: {key}")
        unique[key] = row
    return list(unique.values())


def save_analysis_run(features, results, analysis_date, feature_version="reconstructed-v1", db_path=None,
                      *, run_key=None, batch_id=None, comparisons=None, diagnostics=None):
    """Save snapshots, model results and comparisons in one transaction; return run ID.

    Features accept a DataFrame or records with Customer ID (or customer_id).
    Results accept a DataFrame or records with customer_id/model_name and arbitrary
    JSON result fields; comparisons use customer_id/model_a/model_b. Missing
    feature values are saved as JSON null. A snapshot per customer and a result
    per customer/model are permitted per run; exact repeated records collapse,
    conflicting ones raise. Content-derived run keys make repeated saves safe;
    an explicit run_key also detects mismatched retries. Model results must refer
    to a saved customer and comparisons to two results in this same run.
    """
    init_history(db_path)
    date_value = _timestamp(analysis_date)
    version = _required_text(feature_version, "feature_version")
    feature_rows = _records(features)
    if diagnostics is None and isinstance(features, pd.DataFrame):
        diagnostics = features.attrs.get("diagnostics", {})
    normalized = []
    for record in feature_rows:
        row = dict(record)
        customer_id = row.get("Customer ID", row.get("customer_id"))
        row["customer_id"] = _required_text(customer_id, "customer_id")
        row.setdefault("Customer ID", _json_value(customer_id))
        if "snapshot" in row and _timestamp(row["snapshot"]) != date_value:
            raise ValueError("Feature snapshot differs from analysis_date")
        row["snapshot"] = date_value
        normalized.append(row)
    feature_rows = _unique_records(normalized, ("customer_id",))
    result_rows = _unique_records(_records(results), ("customer_id", "model_name"))
    comparison_rows = _unique_records(_records(comparisons), ("customer_id", "model_a", "model_b"))
    # Stable ordering makes equivalent DataFrames independent of row order.
    feature_rows.sort(key=lambda row: row["customer_id"])
    result_rows.sort(key=lambda row: (row["customer_id"], row["model_name"]))
    comparison_rows.sort(key=lambda row: (row["customer_id"], row["model_a"], row["model_b"]))
    content_hash = _hash(dict(features=feature_rows, results=result_rows, comparisons=comparison_rows,
                              analysis_date=date_value, feature_version=version, batch_id=batch_id,
                              diagnostics=diagnostics or {}))
    key = content_hash if run_key is None else _required_text(run_key, "run_key")
    with closing(connect(db_path)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        existing = _existing_id(con, "analysis_run", "run_id", "run_key", key, content_hash)
        if existing is not None:
            return existing
        run_id = con.execute(
            "INSERT INTO analysis_run(run_key,content_hash,batch_id,analysis_date,feature_version,customer_count,diagnostics_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (key, content_hash, batch_id, date_value, version, len(feature_rows), _json(diagnostics or {})),
        ).lastrowid
        for row in feature_rows:
            payload = {field: value for field, value in row.items() if field != "customer_id"}
            con.execute(
                "INSERT INTO feature_snapshot(run_id,customer_id,analysis_date,feature_version,features_json) "
                "VALUES (?,?,?,?,?)", (run_id, row["customer_id"], date_value, version, _json(payload)),
            )
        for row in result_rows:
            con.execute(
                "INSERT INTO model_prediction(run_id,customer_id,model_name,result_json) VALUES (?,?,?,?)",
                (run_id, row["customer_id"], row["model_name"], _json(row)),
            )
        for row in comparison_rows:
            con.execute(
                "INSERT INTO model_comparison(run_id,customer_id,model_a,model_b,comparison_json) VALUES (?,?,?,?,?)",
                (run_id, row["customer_id"], row["model_a"], row["model_b"], _json(row)),
            )
        return run_id


def list_analysis_runs(limit=100, db_path=None):
    return search_history(limit=limit, db_path=db_path)


def search_history(customer_id=None, start_date=None, end_date=None, model_name=None,
                   limit=100, db_path=None):
    """Return distinct run metadata matching optional exact customer/model/date filters.

    Date bounds are inclusive instants, interpreted as UTC. All filter values are
    bound parameters. Results are newest saved run first.
    """
    clauses, params = [], []
    if customer_id is not None:
        clauses.append("EXISTS (SELECT 1 FROM feature_snapshot s WHERE s.run_id=r.run_id AND s.customer_id=?)")
        params.append(str(customer_id))
    if start_date is not None:
        clauses.append("r.analysis_date >= ?")
        params.append(_timestamp(start_date))
    if end_date is not None:
        clauses.append("r.analysis_date <= ?")
        params.append(_timestamp(end_date))
    if model_name is not None:
        clause = "EXISTS (SELECT 1 FROM model_prediction p WHERE p.run_id=r.run_id AND p.model_name=?"
        params.append(str(model_name))
        if customer_id is not None:
            clause += " AND p.customer_id=?"
            params.append(str(customer_id))
        clauses.append(clause + ")")
    sql = "SELECT r.* FROM analysis_run r"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    params.append(int(limit))
    return query(sql + " ORDER BY r.run_id DESC LIMIT ?", tuple(params), db_path)


def load_run(run_id, db_path=None):
    """Load one run as metadata, feature DataFrame, result/comparison lists and diagnostics.

    Returns None for an unknown run. Reads use one transaction to keep the payload
    consistent, and never require the original models or uploaded files.
    """
    with closing(connect(db_path, readonly=True)) as con, con:
        con.execute("BEGIN")
        row = con.execute("SELECT * FROM analysis_run WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        metadata = dict(row)
        features = [json.loads(row[0]) for row in con.execute(
            "SELECT features_json FROM feature_snapshot WHERE run_id=? ORDER BY snapshot_id", (run_id,))]
        results = [json.loads(row[0]) for row in con.execute(
            "SELECT result_json FROM model_prediction WHERE run_id=? ORDER BY prediction_id", (run_id,))]
        comparisons = [json.loads(row[0]) for row in con.execute(
            "SELECT comparison_json FROM model_comparison WHERE run_id=? ORDER BY comparison_id", (run_id,))]
        return dict(run=metadata, features=pd.DataFrame(features), results=results,
                    comparisons=comparisons, diagnostics=json.loads(metadata["diagnostics_json"]))


if __name__ == "__main__":
    print("Database:", DB_PATH, f"({DB_PATH.stat().st_size / 1_048_576:.1f} MB)")
    print("\nTables & views:")
    print(tables().to_string(index=False))
    print("\nSegment summary:")
    print(segment_summary().to_string(index=False))
    print("\nTop 10 at-risk customers:")
    print(risk_list(10).to_string(index=False))
