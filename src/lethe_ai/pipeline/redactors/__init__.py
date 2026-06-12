"""Format-specific redactors. Each takes the original bytes and the fused
list of spans, and returns the redacted bytes with a count of applied redactions.
"""

from .csv_red import redact_csv
from .docx_red import redact_docx
from .pdf_red import redact_pdf
from .xlsx_red import redact_xlsx

__all__ = ["redact_csv", "redact_docx", "redact_pdf", "redact_xlsx"]
