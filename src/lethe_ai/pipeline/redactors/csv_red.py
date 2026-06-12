"""CSV redaction (stdlib only)."""

from __future__ import annotations

import csv
import io

from lethe_ai.exceptions import RedactionError
from lethe_ai.models import RedactMode, SpanInternal

from ._common import replace_all_occurrences


def redact_csv(
    data: bytes,
    spans: list[SpanInternal],
    mode: RedactMode = RedactMode.BLACK,
) -> tuple[bytes, int]:
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception as ex:  # pragma: no cover
        raise RedactionError(f"Not a valid CSV: {ex}") from ex

    reader = csv.reader(io.StringIO(text))
    out_text = io.StringIO()
    writer = csv.writer(out_text)

    total = 0
    for row in reader:
        new_row: list[str] = []
        for cell in row:
            redacted, count = replace_all_occurrences(cell, spans, mode)
            total += count
            new_row.append(redacted)
        writer.writerow(new_row)

    return out_text.getvalue().encode("utf-8"), total
