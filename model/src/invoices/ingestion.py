"""Pure Excel reading/validation; persistence is always a separate operation."""
import hashlib
from .models import IngestionResult
from .readers import read_upload
from .validation import validate_records


class InvoiceIngester:
    def __init__(self, *, known_invoice_ids=(), date_format=None):
        self.known_invoice_ids = known_invoice_ids
        self.date_format = date_format

    def ingest(self, source, filename=None):
        upload = read_upload(source, filename)
        lines, errors = validate_records(upload.frame.to_dict("records"),
            upload.frame.attrs["source_rows"], known_invoice_ids=self.known_invoice_ids,
            date_format=self.date_format)
        return IngestionResult(lines=lines, errors=errors, parser=upload.parser)


def ingest_invoice_file(source, filename=None, **options):
    return InvoiceIngester(**options).ingest(source, filename)
