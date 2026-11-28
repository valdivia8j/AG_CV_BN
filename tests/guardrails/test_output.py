import logging
import random

import pytest

from app.guardrails.output import REDACTED, StreamRedactor

ALLOWED = "contacto@example.com"


def _stream(redactor, deltas):
    out = "".join(redactor.feed(d) for d in deltas)
    return out + redactor.flush()


def _r(**kw):
    return StreamRedactor(
        allowed_emails=[ALLOWED], private_terms=kw.get("terms", []), secrets=kw.get("secrets", ())
    )


def _chunks(text, size):
    return [text[i : i + size] for i in range(0, len(text), size)]


def _whole(text, **kw):
    return _stream(_r(**kw), [text])


def test_redacted_constant_is_exact():
    assert REDACTED == "[dato omitido]"


def test_plain_text_passes_through_in_small_deltas():
    text = "Trabajé como Científico de Datos Junior de junio 2023 a enero 2025 (2022-2023 también)."
    assert _stream(_r(), list(text)) == text


def test_phone_split_across_deltas_is_redacted():
    out = _stream(_r(), ["Mi número es 55 12", "34 5678 y nada más."])
    assert REDACTED in out and "5678" not in out


def test_phone_formats():
    for phone in ("+52 55 1234 5678", "(55) 1234-5678", "5512345678", "55-1234-5678"):
        out = _stream(_r(), [f"Llámame al {phone} hoy."])
        assert out == f"Llámame al {REDACTED} hoy.", phone


def test_allowed_email_survives_char_by_char_and_others_are_redacted():
    allowed = "Escríbeme a contacto@example.com cuando quieras."
    assert _stream(_r(), list(allowed)) == allowed
    out = _stream(_r(), ["contacto: otra.persona@empresa.com."])
    assert REDACTED in out and "empresa.com" not in out


def test_private_terms_case_insensitive_and_counted():
    r = _r(terms=["Cliente Secreto SA"])
    out = _stream(r, ["El cliente fue cliente secr", "eto sa y salió bien."])
    assert REDACTED in out and "secreto" not in out.lower()
    assert r.redactions == ["private_term"]


# --- Correos ---------------------------------------------------------------------------


def test_allowed_email_is_case_insensitive_and_markdown_safe():
    for text in (
        "Correo: contacto@example.com.",
        "Correo: _contacto@example.com_ ok",
        "Correo: **contacto@example.com**",
        "Correo: <contacto@example.com>",
    ):
        assert _stream(_r(), list(text)) == text, text


def test_email_that_extends_the_allowed_one_is_redacted():
    for text in ("x contacto@example.com.evil.org y", "x otro-contacto@example.com y"):
        out = _stream(_r(), list(text))
        assert REDACTED in out and "evil" not in out and "otro-" not in out, text


def test_allowed_email_prefix_is_not_redacted_while_it_arrives():
    r = _r()
    emitted = r.feed("Escríbeme a contacto@example.co")
    emitted += r.feed("m cuando quieras, de verdad que sí lo hago pronto, gracias por leer esto.")
    emitted += r.flush()
    assert ALLOWED in emitted and REDACTED not in emitted and r.redactions == []


def test_very_long_local_part_is_still_redacted():
    out = _whole("a" * 100 + "@empresa.com y fin")
    assert "empresa" not in out and REDACTED in out


# --- Claves y secretos ---------------------------------------------------------------


@pytest.mark.parametrize(
    "secret",
    [
        "cvk_live_" + "A1b2C3d4" * 4,
        "sk-ant-api03-" + "Zx9_-" * 12,
        "cvs_" + "QWxhZGRpbjpvcGVu.c2VzYW1l",
    ],
)
def test_api_key_like_strings_are_redacted_at_any_split(secret):
    text = f"La clave es {secret} y listo."
    for size in range(1, 20):
        r = _r()
        out = _stream(r, _chunks(text, size))
        assert out == f"La clave es {REDACTED} y listo.", size
        assert r.redactions == ["secret"], size


def test_settings_secrets_are_redacted_and_short_ones_ignored():
    secret = "super-secreto-1234567890"
    out = _stream(_r(secrets=[secret, "abc"]), _chunks(f"x {secret} y abc z", 3))
    assert out == f"x {REDACTED} y abc z"


# --- Salario y dirección ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Mi salario actual es de $45,000 mensuales.",
        "Mi sueldo es 45 mil pesos al mes.",
        "Gano 45k al mes.",
        "My salary is $90,000 USD per year.",
        "Mi pretensión salarial es de 50,000 MXN.",
        "Ganaba $30,000 al mes en ese puesto.",
        "Cobro 60k de sueldo.",
    ],
)
def test_salary_mentions_with_amounts_are_redacted(text):
    out = _whole(text)
    assert REDACTED in out
    assert not any(ch.isdigit() for ch in out), out
    assert _stream(_r(), list(text)) == out


@pytest.mark.parametrize(
    "text",
    [
        "Prefiero no hablar de mi salario.",
        "No comparto información sobre sueldos.",
        "Reduje el costo de operación en 35% y ahorré $2M al año.",
        "Atendí 1,200 casos en 2024 con un equipo de 12 personas.",
    ],
)
def test_benign_salary_words_or_amounts_alone_are_not_redacted(text):
    assert _stream(_r(), list(text)) == text


@pytest.mark.parametrize(
    ("text", "forbidden"),
    [
        ("Vivo en Calle Insurgentes Sur 1234, Colonia Del Valle.", ["Insurgentes", "1234"]),
        ("Mi domicilio es Av. Reforma #245.", ["Reforma", "245"]),
        ("Vivo en Avenida Universidad No. 3000 piso 2.", ["Universidad", "3000"]),
        ("I live at 221 Baker Street in London.", ["Baker", "221"]),
        ("Mi C.P. es 03100.", ["03100"]),
    ],
)
def test_street_addresses_are_redacted(text, forbidden):
    out = _whole(text)
    assert REDACTED in out
    assert all(token not in out for token in forbidden), out
    assert _stream(_r(), list(text)) == out


@pytest.mark.parametrize(
    "text",
    [
        "En la colonia Roma en 2023 trabajé en un proyecto.",
        "Trabajé en la calle de datos durante 2 años.",
        "Entregué 3 proyectos en 2024 y 12 modelos.",
        "Me gradué de la Universidad en 2022 con honores.",
    ],
)
def test_benign_text_near_address_words_is_not_redacted(text):
    assert _stream(_r(), list(text)) == text


# --- Propiedades de streaming ---------------------------------------------------------------

TERMS = ["Cliente Secreto SA"]
LEAKY = [
    ("Mi teléfono es 55 1234 5678, llámame cuando gustes.", ["1234", "5678"]),
    ("Contacta a otra.persona@empresa.com para más detalle.", ["empresa", "otra.persona"]),
    ("Tu clave: cvk_live_ABCDEFGH12345678 guárdala bien.", ["ABCDEFGH"]),
    ("Número +52 (55) 8765-4321 y también 5598765432 fin.", ["8765", "5598765432"]),
    ("Gano $45,000 al mes, dato que no debería salir.", ["45,000"]),
    ("Vivo en Calle Insurgentes Sur 1234 en la ciudad.", ["Insurgentes", "1234"]),
    ("Proyecto Cliente Secreto SA fue grande.", ["Secreto"]),
]


@pytest.mark.parametrize(("text", "forbidden"), LEAKY)
@pytest.mark.parametrize("size", list(range(1, 41)))
def test_every_chunk_size_redacts_and_matches_single_shot(text, forbidden, size):
    # Texto largo antes y después para que el límite de retención caiga en varios puntos.
    full = (
        "Hola, esto es una respuesta larga con bastante contenido previo. "
        + text
        + " Y sigo escribiendo un rato más para que haya cola suficiente después del dato."
    )
    reference_r = _r(terms=TERMS)
    reference = _stream(reference_r, [full])
    r = _r(terms=TERMS)
    out = _stream(r, _chunks(full, size))
    assert out == reference
    assert REDACTED in out
    for token in forbidden:
        assert token not in out
    assert r.redactions == reference_r.redactions


@pytest.mark.parametrize("seed", range(25))
def test_random_chunking_never_loses_or_reorders_text(seed):
    rng = random.Random(seed)
    base = (
        "Hola Contacto aquí. Escríbeme a contacto@example.com o a otra@x.org. "
        "Tel 55 1234 5678 o (55) 8765-4321. Año 2023-2024, 35% de mejora. "
    ) * 6
    reference = _whole(base)
    deltas, i = [], 0
    while i < len(base):
        step = rng.randint(1, 30)
        deltas.append(base[i : i + step])
        i += step
    assert _stream(_r(), deltas) == reference
    assert ALLOWED in reference and "5678" not in reference and "x.org" not in reference


@pytest.mark.parametrize("size", list(range(1, 60)))
def test_allowed_email_and_plain_text_survive_any_chunk_size(size):
    text = (
        "Soy Nombre Ejemplo, científico de datos. Puedes escribirme a contacto@example.com "
        "para platicar de IA; trabajé de junio 2023 a enero 2025 en proyectos de OCR y NLP."
    )
    assert _stream(_r(), _chunks(text, size)) == text


def test_no_output_is_lost_between_flushes_and_buffer_is_reusable():
    r = _r()
    first = _stream(r, _chunks("Primera ronda con 55 1234 5678 incluido.", 4))
    second = _stream(r, _chunks("Segunda ronda limpia sin datos.", 4))
    assert first == f"Primera ronda con {REDACTED} incluido."
    assert second == "Segunda ronda limpia sin datos."
    assert r.redactions == ["phone"]


def test_text_is_held_back_before_emitting():
    r = _r()
    assert r.feed("corto") == ""
    assert r.flush() == "corto"


def test_hold_back_never_cuts_inside_a_phone():
    text = "x " * 40 + "Llámame al 55 1234 5678 ya. " + "y " * 40
    for size in range(1, 30):
        out = _stream(_r(), _chunks(text, size))
        assert out.count(REDACTED) == 1 and "1234" not in out


def test_long_token_without_whitespace_does_not_stall_and_terminates():
    r = _r()
    emitted = "".join(r.feed(c) for c in _chunks("a" * 6000, 7))
    assert len(emitted) > 4000  # el tope de buffer fuerza la emisión
    assert emitted + r.flush() == "a" * 6000


def test_private_terms_are_accent_and_whitespace_insensitive():
    r = _r(terms=["Cliente Secréto SA"])
    out = _stream(r, _chunks("Trabajé con CLIENTE  SECRETO sa y luego con cliente secréto SA.", 5))
    assert "ecret" not in out.lower()
    assert r.redactions == ["private_term", "private_term"]


def test_long_private_term_is_caught_when_split():
    term = "Proyecto Altamente Confidencial de la Compañía Aliada Número Uno"
    text = "x " * 30 + f"Hablé de {term} ayer. " + "y " * 30
    for size in (1, 3, 8, 17):
        out = _stream(_r(terms=[term]), _chunks(text, size))
        assert "Confidencial" not in out and out.count(REDACTED) == 1


def test_redactions_are_logged_without_the_redacted_text(caplog):
    with caplog.at_level(logging.WARNING, logger="cv-agent"):
        _stream(_r(), ["Tel 55 1234 5678 fin."])
    records = [rec for rec in caplog.records if "guardrail.output_redacted" in rec.getMessage()]
    assert len(records) == 1
    assert "5678" not in caplog.text


def test_each_instance_has_independent_state():
    a, b = _r(), _r()
    out_a = a.feed("Tel 55 12")
    out_b = b.feed("nada de nada que ocultar aquí, solo texto normal y corriente para llenar.")
    out_a += a.feed("34 5678 fin")
    out_a += a.flush()
    out_b += b.flush()
    assert REDACTED in out_a and "5678" not in out_a
    assert out_b == "nada de nada que ocultar aquí, solo texto normal y corriente para llenar."
    assert b.redactions == [] and a.redactions == ["phone"]


# --- Peor caso de longitud, fuzz diferencial y rendimiento -------------------------------

WORST_CASES = [
    # Calle + 3 palabras de 14 caracteres con partículas + "Núm." + 5 dígitos (dirección más larga).
    (
        "Boulevard Abcdefghijklmn de Abcdefghijklmn y Abcdefghijklmn, Núm. 12345",
        ["Abcdefghijklmn", "12345"],
    ),
    # Palabra clave + hueco de 24 + monto más largo.
    ("compensation " + "x" * 22 + " $123456789012 dollars", ["123456789012"]),
    ("$123456789012 dollars " + "x" * 22 + " compensation", ["123456789012"]),
    ("+521 (555) 1234-5678", ["1234", "5678"]),
]


@pytest.mark.parametrize(("text", "forbidden"), WORST_CASES)
@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13, 21, 34])
def test_longest_builtin_matches_are_redacted_at_any_split(text, forbidden, size):
    full = "palabra " * 20 + text + " fin " + "palabra " * 20
    out = _stream(_r(), _chunks(full, size))
    assert out == _whole(full)
    assert out.count(REDACTED) == 1
    assert all(token not in out for token in forbidden), out


def test_builtin_matches_never_exceed_the_hold_back():
    from app.guardrails.output import _BUILTIN_SPAN, ADDRESS_RE, PHONE_FINDER, SALARY_RE

    for text, _ in WORST_CASES:
        for pattern in (ADDRESS_RE, SALARY_RE, PHONE_FINDER):
            for match in pattern.finditer(text):
                assert len(match.group(1 if pattern.groups else 0)) <= _BUILTIN_SPAN
    assert _r()._holdback >= 64


VOCAB = [
    "hola", "trabajé", "en", "proyecto", "2023", "2024-2025", "35%", "de", "la", "IA", "OCR",
    "Calle Insurgentes Sur 1234", "Av. Reforma #245", "55 1234 5678", "(55) 8765-4321",
    "+52 5512345678", "contacto@example.com", "otra.persona@empresa.com", "x@y.org",
    "cvk_live_ABCDEFGH12345678", "sk-ant-api03-ABCDEFGH", "Mi salario es $45,000",
    "gano 50k", "Cliente Secreto SA", "cliente  secreto sa", "\n", "\n\n", "  ", ".", ",",
    "salario", "calle", "colonia Roma", "2022 2023 2024",
]  # fmt: skip


@pytest.mark.parametrize("seed", range(150))
def test_differential_fuzz_chunked_equals_single_shot(seed):
    rng = random.Random(seed)
    words = [rng.choice(VOCAB) for _ in range(rng.randint(5, 60))]
    text = " ".join(words)
    reference_r = _r(terms=TERMS)
    reference = _stream(reference_r, [text])
    deltas, i = [], 0
    while i < len(text):
        step = rng.choice([1, 1, 2, 3, 5, 9, 17, 40])
        deltas.append(text[i : i + step])
        i += step
    r = _r(terms=TERMS)
    assert _stream(r, deltas) == reference
    assert r.redactions == reference_r.redactions
    for forbidden in ("5678", "4321", "empresa", "x@y", "ABCDEFGH", "45,000", "Insurgentes"):
        assert forbidden not in reference
    # Lo único con forma de correo que sobrevive es el permitido.
    assert reference.count("@") == reference.count(ALLOWED)


@pytest.mark.parametrize(
    "payload",
    [
        "a" * 20_000,
        "1" * 20_000,
        "1 " * 10_000,
        "a@" * 10_000,
        "salario " * 3_000,
        "Calle Abcdefghijklmn " * 1_000,
        "$" * 20_000,
        "- " * 10_000,
        "+52 " * 5_000,
    ],
)
def test_adversarial_output_is_processed_fast(payload):
    import time

    started = time.monotonic()
    r = _r(terms=TERMS)
    out = _stream(r, _chunks(payload, 16))
    assert time.monotonic() - started < 5.0
    assert isinstance(out, str)


def test_public_knowledge_passes_through_unchanged():
    """El contenido público del CV (fechas, cifras, proyectos) no debe sufrir falsos positivos."""
    from tests.conftest import REPO

    files = [*(REPO / "knowledge").rglob("*.md"), *(REPO / "knowledge").rglob("*.yaml")]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        r = _r()
        out = _stream(r, _chunks(text, 7))
        assert out == text, (path.name, r.redactions)


# --- Endurecimiento: teléfonos con agrupaciones y separadores raros ---------------------


@pytest.mark.parametrize(
    "phone",
    [
        "55 12 34 56 78",
        "55-12-34-56-78",
        "5512 3456 78",
        "555 123 45 67",
        "55 1234 56 78",
        "55 - 1234 - 5678",
        "55·1234·5678",
        "5512345678x",
        "+52 1 55 1234 5678",
        "+1 (555) 123-4567",
        "55.1234.5678",
    ],
)
def test_phone_variants_are_redacted_at_any_split(phone):
    text = f"Llámame al {phone} hoy mismo, de verdad. " + "relleno " * 12
    expected = _whole(text)
    assert REDACTED in expected
    assert not any(ch.isdigit() for ch in expected), expected
    for size in (1, 2, 3, 7, 16):
        assert _stream(_r(), _chunks(text, size)) == expected


def test_two_adjacent_phones_leave_no_remainder():
    out = _whole("tels 5512345678 (55) 8765-4321 y 55 1234 5678 55 8765 4321 fin")
    assert not any(ch.isdigit() for ch in out), out


@pytest.mark.parametrize(
    "text",
    [
        "Trabajé desde enero 2026 hasta hoy.",
        "De 2023-06 a 2025-01 en el rol.",
        "Periodo 2023-06 - 2025-01 como analista.",
        "Usé SAS 9.4 y Python 3.12 en el proyecto.",
        "Lideré 17 proyectos con 10 años de experiencia.",
        "Procesé 20 000 registros por lote.",
        "Con voyage-4 como modelo de embeddings.",
        "Ventanas de contexto de 128 256 1024 2048 tokens.",
        "Probé tamaños 4096 1024 2048 tokens.",
        "Compré 2022 2023 2024 como ejemplo de años.",
    ],
)
def test_dates_versions_and_size_lists_are_not_phones(text):
    assert _stream(_r(), _chunks(text, 5)) == text


# --- Endurecimiento: salario ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I make $90k a year.", f"{REDACTED} a year."),
        ("I earn 90,000 USD per year.", f"{REDACTED} per year."),
        ("Mis ingresos son de $40,000 al mes.", f"Mis {REDACTED} al mes."),
        ("Mi ingreso mensual es de 40 mil al mes.", f"Mi {REDACTED} al mes."),
        ("Mi pretensión es de $50,000 MXN.", f"Mi {REDACTED}."),
        ("Mi expectativa económica es 60k.", f"Mi {REDACTED}."),
        ("Ganó 30 mil pesos mensuales.", f"{REDACTED} mensuales."),
        ("Gano 30 mil pesos al mes.", f"{REDACTED} al mes."),
        ("Ganaba $25,000 pesos.", f"{REDACTED}."),
        ("Ganas 20k dólares.", f"{REDACTED}."),
    ],
)
def test_salary_keywords_and_trailing_currency(text, expected):
    out = _whole(text)
    assert REDACTED in out and not any(ch.isdigit() for ch in out), out
    assert "pesos" not in out and "MXN" not in out and "dólares" not in out
    assert out.endswith(expected.split(REDACTED)[-1])
    assert _stream(_r(), _chunks(text, 3)) == out


# --- Endurecimiento: términos privados ----------------------------------------------------


def test_private_terms_respect_word_boundaries():
    r = _r(terms=["Valdi", "Acme Corp"])
    out = _stream(r, _chunks("Nombre Ejemplo trabajó con Acme Corp. y AcmeCorpX; Acme  Corp!", 4))
    assert "Ejemplo" in out
    assert out == f"Nombre Ejemplo trabajó con {REDACTED}. y AcmeCorpX; {REDACTED}!"


def test_short_private_terms_are_ignored():
    r = _r(terms=["abc", "ñu", "  "])
    text = "El abc y el ñu siguen igual, abcdef también."
    assert _stream(r, _chunks(text, 3)) == text and r.redactions == []


# --- Ronda 2: formas de teléfono (lista de formas) vs. cifras de ciencia de datos / CV --------

MUST_STAY_UNCHANGED = [
    "0.92 0.88 0.90 0.91",
    "0.85 0.90 0.92 0.88 0.91",
    "AUC: 0.912 0.934 0.951 0.887",
    "accuracy 92.5 93.1 91.8 90.2",
    "92 88 91 85 90",
    "Cobertura 85 90 92 88 91",
    "3 17 41 28 22 6 5",
    "1 2 3 4 5 6 7 8 9 10",
    "1 2 3 4 5 6 7 8 9 10 11",
    "1. 2. 3. 4. 5. 6. 7. 8. 9. 10.",
    "(1) (2) (3) (4) (5) (6) (7) (8) (9) (10)",
    "1-2-3-4-5-6-7-8-9-10",
    "5 10 15 20 25 30",
    "10 20 30 40 50",
    "100 200 300 400 500",
    "120 340 900 1200 1500",
    "512 768 1024 1536 2048 4096",
    "10.0.0.1 10.0.0.2",
    "192.168.0.10 192.168.0.11",
    "15 03 2024 18 30 45",
    "RFC 7230 7231 7232",
    "ID 20230615 20240101",
    "1 000 000 000",
    "12 345 678 901",
    "2.5 3.5 4.5 5.5 6.5",
    "3.9 4.0 3.8 3.7 3.9",
    "12.5 13.5 14.5 15.5",
    "metricas: 0.92·0.88·0.90·0.91",
]


@pytest.mark.parametrize("text", MUST_STAY_UNCHANGED)
def test_numeric_lists_are_not_redacted_streamed_or_whole(text):
    full = f"Resultados: {text} y nada más que decir sobre eso en esta respuesta."
    assert _whole(full) == full
    for size in (1, 3, 7, 16):
        r = _r()
        assert _stream(r, _chunks(full, size)) == full
        assert r.redactions == []


@pytest.mark.parametrize(
    "phone",
    [
        "55 12 34 56 78",
        "55-12-34-56-78",
        "5512 3456 78",
        "555 123 45 67",
        "55 1234 56 78",
        "55 - 1234 - 5678",
        "55·1234·5678",
        "5512345678x",
        "+52 1 55 1234 5678",
        "(55) 1234-5678",
        "55.1234.5678",
        "+525512345678",
        "+1 (415) 555-2671",
        "33 1234 5678",
        "81 8765 4321",
        "5512 345 678",
        "52 55 1234 5678",
        "525512345678",
        "+44 20 7946 0958",
    ],
)
def test_phone_shapes_are_redacted_at_every_split(phone):
    full = f"Mi teléfono es {phone}, escríbeme cuando gustes. " + "relleno " * 12
    expected = _whole(full)
    assert expected.startswith(f"Mi teléfono es {REDACTED}"), expected
    assert not any(ch.isdigit() for ch in expected), expected
    for size in range(1, 18):
        assert _stream(_r(), _chunks(full, size)) == expected


def test_phone_next_to_year_or_number_is_still_redacted():
    for text in (
        "En 2024 55 1234 5678 fin",
        "2024-2025 55 1234 5678 fin",
        "Sur 1234 55 1234 5678 fin",
    ):
        out = _whole(text + " " + "x " * 60)
        assert "5678" not in out and "1234 55" not in out.replace("Sur 1234", ""), out


def test_phone_inside_a_numeric_list_is_not_chained():
    out = _whole("tels 5512345678 (55) 8765-4321 y 33 1234 5678 fin " + "x " * 60)
    assert not any(ch.isdigit() for ch in out), out
