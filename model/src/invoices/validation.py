"""Column aliases and invoice-atomic validation, independent of optional parsers."""
import math
import re
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, localcontext

from .models import IngestionError, InvoiceLine, RowError, ValidationResult


_ALIASES = {
    "invoice_id": ("invoice", "invoiceno", "invoicenumber", "invoiceid", "orderno", "orderid"),
    "customer_id": ("customer", "customerid", "customerno", "customernumber", "clientid"),
    "invoice_date": ("invoicedate", "date", "orderdate", "transactiondate"),
    "line_id": ("lineid", "lineno", "linenumber", "line", "itemno"),
    "product_id": ("productid", "stockcode", "sku", "itemcode", "productcode"),
    "description": ("description", "product", "productname", "item", "itemdescription"),
    "quantity": ("quantity", "qty", "units"),
    "unit_price": ("unitprice", "price", "unitcost"),
    "country": ("country", "billingcountry"),
    "status": ("status", "invoicestatus", "orderstatus"),
    "is_return": ("isreturn", "return", "returned"),
    "is_cancelled": ("iscancelled", "iscanceled", "cancelled", "canceled", "cancellation"),
    "source_row": ("sourcerow",),
    "source_file": ("sourcefile", "filename"),
    "parser": ("parser",),
    "confidence": ("confidence",),
    "currency": ("currency", "currencycode"),
}
_LOOKUP = {alias: canonical for canonical, aliases in _ALIASES.items() for alias in aliases}
LINE_COLUMNS = list(InvoiceLine.__dataclass_fields__)
ERROR_COLUMNS = list(RowError.__dataclass_fields__)


def column_name(value):
    key = re.sub(r"[^\w]", "", str(value).strip().lower().lstrip("\ufeff")).replace("_", "")
    return _LOOKUP.get(key, re.sub(r"\W+", "_", str(value).strip().lower()).strip("_"))


def normalized_headers(headers, mapping=None):
    mapping = mapping or {}
    names = [column_name(mapping.get(name, name)) for name in headers]
    if len(set(names)) != len(names):
        raise IngestionError("Ambiguous columns: multiple headers map to the same field; supply an unambiguous mapping.")
    return names


def normalize_columns(frame, mapping=None):
    """Return a copy, mapping source headers to canonical names; reject collisions.

    ``mapping`` maps source column names to canonical names. Identifiers and all
    raw values are preserved for the validation/review step.
    """
    result = frame.copy()
    result.columns = normalized_headers(list(frame.columns), mapping)
    return result


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    # DataFrame missing scalars must not become customer IDs like '<NA>'/'NaT'.
    if type(value).__name__ in {"NAType", "NaTType"}:
        return ""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _number(value):
    if isinstance(value, bool):
        raise ValueError("must be numeric, not a boolean")
    text = _text(value)
    if not text:
        raise ValueError("is required")
    if len(text) > 100:
        raise ValueError("has too many digits")
    try:
        number = Decimal(text)
    except InvalidOperation:
        raise ValueError("must be a number") from None
    if not number.is_finite() or abs(number.adjusted()) > 28:
        raise ValueError("must be finite and within 28 digits")
    return number


def _flag(value):
    text = _text(value).lower()
    if not text:
        return None
    if text in {"true", "yes", "y", "1"}:
        return True
    if text in {"false", "no", "n", "0"}:
        return False
    raise ValueError("must be true/false, yes/no, or 1/0")


def _date(value, date_format):
    if not _text(value):
        raise ValueError("is required")
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    text = _text(value)
    try:
        # Do not silently guess whether 01/02 means January 2 or February 1.
        return datetime.strptime(text, date_format) if date_format else datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("must be a valid ISO date/time, or specify date_format") from None


def validate_records(records, row_numbers=None, *, known_invoice_ids=(), date_format=None,
                     allow_missing_price=False, allow_repeated_lines=False):
    """Return (lines, errors); any error withholds the entire affected invoice.

    Repeated invoice IDs are valid for distinct lines within one batch. Across
    batches, an already imported invoice ID is a duplicate regardless of lines.
    Explicit line IDs must be unique; without them exact repeated lines fail.
    Sequence line IDs are positional identities, never invented invoice/product IDs.
    """
    errors = []
    candidates = []
    invalid_invoices = set()
    known = {_text(value) for value in known_invoice_ids}
    headers_by_invoice = {}
    line_keys = defaultdict(set)
    sequences = defaultdict(int)
    records = [dict(zip(normalized_headers(list(record)), record.values())) for record in records]
    reserved_ids = defaultdict(set)
    for record in records:
        explicit = _text(record.get("line_id"))
        if explicit:
            reserved_ids[_text(record.get("invoice_id"))].add(explicit)
    row_numbers = list(row_numbers) if row_numbers is not None else list(range(1, len(records) + 1))
    if len(row_numbers) != len(records):
        raise ValueError("source row metadata must match the number of records")
    for record, row_number in zip(records, row_numbers):
        invoice_id = _text(record.get("invoice_id"))
        start = len(errors)

        def error(field, code, message):
            errors.append(RowError(row_number, field, code, message, record.get(field)))
            if invoice_id:
                invalid_invoices.add(invoice_id)

        def parse(field, parser):
            try:
                return parser(record.get(field))
            except (ValueError, TypeError, OverflowError) as exc:
                error(field, "invalid_value", f"{field}: {exc}")
                return None

        customer_id = _text(record.get("customer_id"))
        for field, value in (("invoice_id", invoice_id), ("customer_id", customer_id)):
            if not value:
                error(field, "required", f"{field} is required.")
            elif isinstance(record.get(field), (bool, dict, list)):
                error(field, "invalid_value", f"{field} must be a scalar identifier.")
        invoice_date = parse("invoice_date", lambda value: _date(value, date_format))
        quantity = parse("quantity", _number)
        price = (None if allow_missing_price and not _text(record.get("unit_price"))
                 else parse("unit_price", _number))
        confidence = None
        if _text(record.get("confidence")):
            confidence = parse("confidence", _number)
            if confidence is not None and not 0 <= confidence <= 1:
                error("confidence", "invalid_value", "confidence must be between zero and one.")
        currency = _text(record.get("currency")).upper()
        if currency and not re.fullmatch(r"[A-Z]{3}", currency):
            error("currency", "invalid_value", "currency must be a three-letter code, such as GBP.")
        returned = parse("is_return", _flag)
        cancelled = parse("is_cancelled", _flag)
        if quantity is not None and quantity == 0:
            error("quantity", "invalid_value", "quantity must be nonzero; returns use a negative quantity or return flag.")
        if price is not None and price < 0:
            error("unit_price", "invalid_value", "unit_price must be nonnegative; represent returns with quantity or status.")
        product_id = _text(record.get("product_id"))
        description = _text(record.get("description"))
        explicit_line = _text(record.get("line_id"))
        if not (product_id or description):
            error("line", "required", "StockCode or Description is required.")
        status = _text(record.get("status")).lower()
        if status not in {"", "sale", "paid", "open", "completed", "return", "returned", "cancelled", "canceled"}:
            error("status", "invalid_value", "Unknown invoice status; use sale, paid, open, completed, returned, or cancelled.")
        inferred_cancel = invoice_id.upper().startswith("C") or status in {"cancelled", "canceled"}
        if cancelled is False and inferred_cancel:
            error("is_cancelled", "conflicting_value", "Cancellation flag contradicts the invoice number or status.")
        is_cancelled = bool(cancelled or inferred_cancel)
        inferred_return = is_cancelled or status in {"return", "returned"} or (quantity is not None and quantity < 0)
        if returned is False and inferred_return:
            error("is_return", "conflicting_value", "Return flag contradicts the quantity, cancellation, or status.")
        is_return = bool(returned or inferred_return)
        if invoice_id in known:
            error("invoice_id", "duplicate_invoice", f"Invoice {invoice_id!r} has already been imported.")
        normalized_status = "cancelled" if is_cancelled else "returned" if is_return else status or "sale"
        if invoice_id and customer_id and invoice_date is not None:
            signature = (customer_id, invoice_date, _text(record.get("country")), normalized_status, currency)
            previous = headers_by_invoice.setdefault(invoice_id, signature)
            if previous != signature:
                error("invoice_id", "invoice_conflict", "Lines for one invoice must have the same customer, date, country, and status.")
        if quantity is not None:
            quantity = quantity.copy_abs().copy_negate() if is_return else quantity
            identity = (("id", explicit_line) if explicit_line else
                        ("row", row_number) if allow_repeated_lines else
                        ("values", product_id, description, quantity, price, is_return, is_cancelled))
            if identity in line_keys[invoice_id]:
                error("line_id", "duplicate_line", "Duplicate line identity within the invoice; review before importing.")
            line_keys[invoice_id].add(identity)
        sequences[invoice_id] += 1
        if not explicit_line:
            while str(sequences[invoice_id]) in reserved_ids[invoice_id]:
                sequences[invoice_id] += 1
        if len(errors) != start:
            continue
        with localcontext() as context:
            context.prec = max(100, len(quantity.as_tuple().digits) +
                               (len(price.as_tuple().digits) if price is not None else 0))
            total = quantity * price if price is not None else None
        candidates.append(InvoiceLine(
            invoice_id=invoice_id, customer_id=customer_id, invoice_date=invoice_date,
            line_id=explicit_line or str(sequences[invoice_id]), product_id=product_id,
            description=description, quantity=quantity, unit_price=price,
            country=_text(record.get("country")), status=normalized_status,
            is_return=is_return, is_cancelled=is_cancelled, line_total=total, source_row=row_number,
            source_file=_text(record.get("source_file")), parser=_text(record.get("parser")),
            confidence=float(confidence) if confidence is not None else None, currency=currency,
        ))
    accepted = []
    for line in candidates:
        if line.invoice_id in invalid_invoices:
            errors.append(RowError(line.source_row, "invoice_id", "invoice_rejected", "Another line of this invoice has errors; correct the whole invoice before importing.", line.invoice_id))
        else:
            accepted.append(line)
    return accepted, errors


def validate_lines(frame, *, known_invoice_ids=(), date_format=None):
    """Validate a DataFrame for review, returning accepted/error DataFrames.

    Rows are numbered from 1 unless the parser provided ``source_row`` metadata.
    No state or database is changed. Decimal values and string IDs are preserved.
    """
    import pandas as pd

    normalized = normalize_columns(frame)
    row_numbers = normalized.attrs.get("source_rows")
    if "source_row" in normalized.columns:
        row_numbers = list(normalized["source_row"])
    elif row_numbers is not None and len(row_numbers) != len(normalized):
        # Edits may add/remove rows while pandas retains the parser's attrs.
        # Never associate stale positional metadata with a different row set.
        row_numbers = None
    records = normalized.to_dict("records")
    for record in records:
        for field in ("source_file", "parser", "confidence"):
            if field in normalized.attrs:
                record[field] = normalized.attrs[field]
    lines, errors = validate_records(records, row_numbers, known_invoice_ids=known_invoice_ids, date_format=date_format)
    return ValidationResult(pd.DataFrame([asdict(line) for line in lines], columns=LINE_COLUMNS), pd.DataFrame([asdict(error) for error in errors], columns=ERROR_COLUMNS))
