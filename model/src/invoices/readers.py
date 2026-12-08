"""Excel-only invoice input. No database, inference, images or document parsers."""
from datetime import date, datetime
import io
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

import pandas as pd

from .models import IngestionError, OptionalDependencyError, UploadResult
from .validation import normalized_headers

DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_ROWS = 25_000
SUPPORTED_EXTENSIONS = (".xlsx", ".xls")


def load_source(source, filename=None, max_file_bytes=DEFAULT_MAX_FILE_BYTES):
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        with path.open("rb") as stream:
            data = stream.read(max_file_bytes + 1)
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    elif hasattr(source, "read"):
        filename = filename or getattr(source, "name", None)
        position = source.tell()
        source.seek(0)
        data = source.read(max_file_bytes + 1)
        source.seek(position)
    else:
        raise IngestionError("Choose an Excel file (.xlsx or .xls).")
    if not filename or Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise IngestionError("Excel files only: .xlsx or .xls.")
    if not isinstance(data, bytes) or not data:
        raise IngestionError("The Excel file is empty.")
    if len(data) > max_file_bytes:
        raise IngestionError("Excel file exceeds the 25 MB limit.")
    return data, str(filename)


def _value(value, number_format=""):
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer():
            number = str(int(value))
            # Preserve an explicit Excel zero mask; never guess missing zeros.
            if re.fullmatch(r"0+", number_format or "") and value >= 0:
                return number.zfill(len(number_format))
            return number
    return str(value)


def read_upload(source, filename=None, *, sheet_name=0, max_rows=DEFAULT_MAX_ROWS):
    data, filename = load_source(source, filename)
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".xlsx":
            import openpyxl
            with ZipFile(io.BytesIO(data)) as archive:
                members = archive.infolist()
                if len(members) > 2000 or sum(x.file_size for x in members) > 128 * 1024 * 1024:
                    raise IngestionError("Excel workbook is too large to expand safely.")
            book = openpyxl.load_workbook(io.BytesIO(data), read_only=True,
                                         data_only=False, keep_links=False)
            try:
                sheet = book.worksheets[sheet_name] if isinstance(sheet_name, int) else book[sheet_name]
                rows = []
                for row in sheet.iter_rows():
                    if any(cell.data_type == "f" for cell in row):
                        raise IngestionError("Replace Excel formulas with values before importing.")
                    rows.append([_value(cell.value, cell.number_format) for cell in row])
                    if len(rows) > max_rows + 1:
                        raise IngestionError(f"Use a workbook with at most {max_rows:,} rows.")
            finally:
                book.close()
        else:
            import xlrd
            book = xlrd.open_workbook(file_contents=data, formatting_info=True, on_demand=True)
            try:
                sheet = book.sheet_by_index(sheet_name) if isinstance(sheet_name, int) else book.sheet_by_name(sheet_name)
                if sheet.nrows > max_rows + 1:
                    raise IngestionError(f"Use a workbook with at most {max_rows:,} rows.")
                rows = []
                for r in range(sheet.nrows):
                    values = []
                    for cell in sheet.row(r):
                        value = (xlrd.xldate_as_datetime(cell.value, book.datemode)
                                 if cell.ctype == xlrd.XL_CELL_DATE else cell.value)
                        fmt = book.format_map[book.xf_list[cell.xf_index].format_key].format_str
                        values.append(_value(value, fmt))
                    rows.append(values)
            finally:
                book.release_resources()
    except ImportError as exc:
        engine = "openpyxl" if suffix == ".xlsx" else "xlrd"
        raise OptionalDependencyError(f"{engine} is unavailable. Start with run_cirp.cmd.") from exc
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("Cannot read this Excel workbook. Check the file and sheet.") from exc
    if not rows or len(rows) < 2:
        raise IngestionError("The selected sheet has no invoice rows.")
    width = max(len(row) for row in rows)
    headers = rows[0]
    # Ignore only trailing empty worksheet columns, not unnamed data columns.
    while headers and not headers[-1] and not any(row[len(headers)-1:len(headers)] != [""] for row in rows[1:]):
        headers.pop()
    if not headers or any(not str(header).strip() for header in headers):
        raise IngestionError("Every data column needs a header in the first row.")
    names = normalized_headers(headers)
    records, positions = [], []
    for number, row in enumerate(rows[1:], 2):
        if not any(str(value).strip() for value in row):
            continue
        records.append((row + [""] * len(names))[:len(names)])
        positions.append(number)
    frame = pd.DataFrame(records, columns=names, dtype=object)
    frame.attrs.update(source_rows=positions, source_file=filename, parser=suffix[1:])
    return UploadResult(frame, "", [], suffix[1:], 1.0)
