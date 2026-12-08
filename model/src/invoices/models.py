"""Public result types. Monetary values remain Decimal until a caller converts them."""
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any


class IngestionError(ValueError):
    """A file could not be read safely or has no usable invoice structure."""


class OptionalDependencyError(IngestionError):
    """An optional file parser is unavailable."""


@dataclass(frozen=True)
class RowError:
    row_number: int | None
    field: str
    code: str
    message: str
    value: Any = None


@dataclass(frozen=True)
class InvoiceLine:
    invoice_id: str
    customer_id: str
    invoice_date: datetime
    line_id: str
    product_id: str
    description: str
    quantity: Decimal
    unit_price: Decimal | None
    country: str = ""
    status: str = "sale"
    is_return: bool = False
    is_cancelled: bool = False
    line_total: Decimal | None = Decimal("0")
    source_row: int = 0
    source_file: str = ""
    parser: str = ""
    confidence: float | None = None
    currency: str = ""


@dataclass
class IngestionResult:
    lines: list[InvoiceLine] = field(default_factory=list)
    errors: list[RowError] = field(default_factory=list)
    file_hash: str = ""
    duplicate_file: bool = False
    warnings: list[str] = field(default_factory=list)
    parser: str = ""
    confidence: float = 1.0
    raw_text: str = ""

    def to_dataframe(self):
        """Convert accepted dataclass lines to canonical columns, preserving types."""
        from dataclasses import asdict
        import pandas as pd

        return pd.DataFrame([asdict(line) for line in self.lines], columns=list(InvoiceLine.__dataclass_fields__))

    @property
    def ok(self) -> bool:
        return bool(self.lines) and not self.errors


@dataclass
class UploadResult:
    frame: Any
    raw_text: str
    warnings: list[str]
    parser: str
    confidence: float


@dataclass
class ValidationResult:
    accepted: Any
    errors: Any

    @property
    def ok(self) -> bool:
        return not self.accepted.empty and self.errors.empty
