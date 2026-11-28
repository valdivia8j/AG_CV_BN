"""Enmascarado de datos sensibles para logs: credenciales, correos y teléfonos.

Reutiliza los detectores del guardrail de salida (EMAIL_RE y PHONE_FINDER): no se duplican.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.guardrails.output import EMAIL_RE
from app.guardrails.phone import PHONE_FINDER, is_phone_hit

MASK = "[dato omitido]"
CREDENTIAL_MASK = "[REDACTED]"
# Tope del texto analizado: los límites de entrada ya acotan cada texto a 8000.
MAX_SCAN_CHARS = 2000

# Formas de credenciales propias del servicio y genéricas.
CREDENTIAL_PATTERNS = re.compile(
    r"cvk_live_[A-Za-z0-9_\-]+"
    r"|cvs_[A-Za-z0-9_.\-]+"
    r"|sk-ant-[A-Za-z0-9_\-]+"
    r"|Bearer\s+[A-Za-z0-9._~+/=\-]+",
    re.IGNORECASE,
)


def mask_credentials(text: str) -> str:
    return CREDENTIAL_PATTERNS.sub(CREDENTIAL_MASK, text)


def mask_pii(text: str, allowed_emails: Iterable[str] = ()) -> str:
    """Enmascara correos (salvo los permitidos) y teléfonos en `text`."""
    allowed = {e.lower() for e in allowed_emails}
    spans: list[tuple[int, int]] = []
    for match in EMAIL_RE.finditer(text):
        # Misma normalización que el redactor de salida (guion bajo de Markdown pegado).
        if match.group(0).lstrip("._%+-").lower() not in allowed:
            spans.append(match.span())
    spans.extend(hit.span() for hit in PHONE_FINDER.finditer(text) if is_phone_hit(hit))
    if not spans:
        return text
    spans.sort()
    out: list[str] = []
    pos = 0
    for start, end in spans:
        if start < pos:  # traslape con un tramo ya enmascarado
            if end > pos:
                pos = end
            continue
        out.append(text[pos:start])
        out.append(MASK)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def redact_preview(text: str, allowed_emails: Iterable[str] = ()) -> str:
    """Texto seguro para un log: sin credenciales, correos ni teléfonos. Va ANTES de truncar."""
    return mask_pii(mask_credentials(text[:MAX_SCAN_CHARS]), allowed_emails)
