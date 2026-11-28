# Agente de CV · Nombre Ejemplo

Agente conversacional que representa la trayectoria profesional de Nombre Ejemplo. Responde en
primera persona, en el idioma de quien pregunta, declara que es un asistente de IA y **solo afirma
lo que sale de su CV y de sus fichas de proyecto** (si algo no está, lo dice con una frase fija).
Se expone como endpoint compatible con [Open Responses](https://openresponses.org/specification)
(`POST /v1/responses`, JSON y streaming SSE), pensado para Cloud Run, y sirve además un chat web
desde el mismo servicio.

- **URL pública:** todavía no hay un despliegue en Cloud Run (la sección "Despliegue" explica cómo
  hacerlo). En los ejemplos se usa `https://<servicio>.run.app` como marcador.
- **Documento técnico (arquitectura y por qué de cada decisión):** [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md)
- **Costos y cómo monitorearlos (APIs, nube, límites, alertas):** [`docs/COSTOS.md`](docs/COSTOS.md)
- **Spec de diseño:** [`docs/superpowers/specs/2026-11-26-agente-cv-design.md`](docs/superpowers/specs/2026-11-26-agente-cv-design.md)
- **Plan de implementación por fases:** [`docs/superpowers/plans/2026-11-26-agente-cv/`](docs/superpowers/plans/2026-11-26-agente-cv/README.md)

## Arquitectura en 5 líneas

1. FastAPI traduce Open Responses (JSON y SSE) a un modelo interno neutral y autentica con API keys hasheadas.
2. Un loop de agente propio orquesta tools internas de solo lectura (`search_profile`, `get_timeline`, `get_project`) y habla con el LLM a través de una interfaz `LLMProvider` (Anthropic `claude-sonnet-5-5` por defecto, intercambiable).
3. La recuperación es híbrida (vectores Voyage + BM25 con fusión RRF) sobre un índice construido en CI y empaquetado en la imagen; si Voyage falla, degrada a BM25.
4. Los guardrails actúan en 5 capas: lo privado nunca se indexa y un redactor de streaming filtra teléfonos, correos ajenos, salarios y claves en la salida.
5. Observabilidad con OpenTelemetry (Cloud Trace) y logs JSON; despliegue con GitHub Actions y Workload Identity Federation, con revisión sin tráfico, smoke test y promoción.

Detalle, diagramas, decisiones (ADR), seguridad, resultados medidos y limitaciones: [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md).

## Inicio rápido

Requisitos: [uv](https://docs.astral.sh/uv/) (instala Python 3.12 solo) y, para los tests del chat web, `node` (opcional: se omiten si no está). En Windows, usar Git Bash.

```bash
uv sync                 # instala las dependencias desde uv.lock
uv run pytest -q        # suite completa a costo $0 (las pruebas "live" quedan excluidas)
```

### Ejecutar localmente sin red ni claves (proveedor `fake`)

El índice (`index/`) no está en el repositorio: se construye con `scripts/build_index.py`. Con `--fake` no necesita red.

```bash
uv run python scripts/build_index.py --fake      # genera index/ (embeddings falsos)
uv run python scripts/new_api_key.py --label local   # imprime una API key (una vez) y su hash
```

Copia el hash en tu `.env` (que está en `.gitignore`) o expórtalo, y arranca:

```bash
export LLM_PROVIDER=fake LLM_MODEL=fake-model
export MODEL_ALIASES='{"cv-agent":"fake:fake-model"}'      # el alias debe coincidir con proveedor:modelo
export AGENT_API_KEY_HASHES='["<hash-sha256-que-imprimio-el-script>"]'
export SESSION_SIGNING_KEY="$(uv run python -c "import secrets;print(secrets.token_urlsafe(32))")"   # solo si quieres el chat web (mínimo 32 caracteres)
uv run uvicorn --factory app.main:create_app --port 8080
```

El proveedor `fake` responde con texto de prueba (sirve para probar el contrato, la autenticación y el chat). Abre <http://localhost:8080/> para el chat web. Esta modalidad verificada asume que **no** hay `VOYAGE_API_KEY` en el entorno ni en `.env` (un índice `--fake` no coincide con el modelo `voyage-4` y la app se negaría a arrancar).

### Ejecutar con las claves reales

```bash
cp .env.example .env        # completa los valores localmente; .env nunca se sube al repo
```

Necesitas `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, `AGENT_API_KEY_HASHES` y `SESSION_SIGNING_KEY`.

```bash
uv run python scripts/build_index.py     # índice con embeddings de Voyage (usa VOYAGE_API_KEY)
uv run uvicorn --factory app.main:create_app --port 8080
```

Notas:
- Si cambias `EMBEDDING_MODEL`, reconstruye el índice: la app no arranca si el modelo del índice (`index/manifest.json`) no coincide con el configurado.
- Sin `VOYAGE_API_KEY` la búsqueda funciona solo con BM25.
- Si falta una credencial requerida, el proceso termina con código 1 y un mensaje que nombra la variable.
- Las pruebas `live` (marcador `live`) usan las APIs reales y cuestan dinero; no se ejecutan por defecto: `uv run pytest -m live tests/test_e2e_live.py -v`.

## Endpoints

| Ruta | Descripción | Autenticación |
|---|---|---|
| `POST /v1/responses` | Contrato Open Responses 2026-04-24, JSON o SSE (`"stream": true`) | `Authorization: Bearer cvk_live_…` (API key) o `cvs_…` (sesión del chat) |
| `POST /v1/responses/compact` | Compactación determinista (sin LLM): devuelve los mensajes de usuario y un item `compaction` con un resumen opaco que se puede reenviar en el `input` de `/v1/responses` | `Authorization: Bearer cvk_live_…` (API key; las sesiones del chat reciben 403) |
| `GET /healthz` | Salud, responde `{"status":"ok"}` | ninguna |
| `GET /` | Chat web (HTML/CSS/JS sin dependencias) | ninguna |
| `POST /session` | Emite un token de sesión de corta vida (30 min, 20 turnos) para el chat | ninguna (limitado por IP) |

El chat web se desactiva con `WEB_CHAT_ENABLED=false` (y no funciona sin `SESSION_SIGNING_KEY`).

### Ejemplos con `curl`

`cvk_live_xxxxxxxx` es un marcador: usa tu propia key (ver "API keys y secretos").

```bash
export URL=http://localhost:8080          # o https://<servicio>.run.app
export AGENT_KEY=cvk_live_xxxxxxxx

# JSON
curl -s "$URL/v1/responses" \
  -H "Authorization: Bearer $AGENT_KEY" -H 'content-type: application/json' \
  -d '{"model":"cv-agent","input":"¿Qué experiencia tienes con modelos de lenguaje?"}'

# Streaming SSE (event: igual a type, sequence_number monotónico, cierra con [DONE])
curl -sN "$URL/v1/responses" \
  -H "Authorization: Bearer $AGENT_KEY" -H 'content-type: application/json' \
  -d '{"model":"cv-agent","input":"Preséntate en dos frases","stream":true}'

# Segundo turno con estado en el servidor (usa el "id" de la respuesta anterior)
curl -s "$URL/v1/responses" \
  -H "Authorization: Bearer $AGENT_KEY" -H 'content-type: application/json' \
  -d '{"model":"cv-agent","input":"¿Y en qué año fue eso?","previous_response_id":"resp_..."}'
```

También se puede trabajar sin estado enviando todo el historial en `input` (lista de items `message`).
Con tools internas, el stream intercala los eventos de extensión `cvagent:tool_call.started` y
`cvagent:tool_call.done`; las `tools` de tipo `function` del request se devuelven como `function_call`.

## Configuración

Todo se lee de variables de entorno (o de `.env` en local); el catálogo completo está en
`app/config.py` y los nombres de las variables principales en `.env.example`. **Los valores de
abajo son los predeterminados o marcadores; nunca pongas valores reales en el repositorio.**

| Variable | Predeterminado / ejemplo | Para qué sirve |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` (`fake` para pruebas locales) | Proveedor de LLM por defecto |
| `LLM_MODEL` | `claude-sonnet-5-5` | Modelo por defecto |
| `LLM_EFFORT` | `low` (`low`, `medium`, `high`) | Esfuerzo de razonamiento |
| `LLM_MAX_OUTPUT_TOKENS` | `4096` | Tope de tokens de salida por turno |
| `WEB_MAX_OUTPUT_TOKENS`, `WEB_MAX_BODY_BYTES` | `2048`, `131072` | Topes de las sesiones web (`cvs_`); las API keys usan los generales. El `max_output_tokens` del cliente nunca supera `LLM_MAX_OUTPUT_TOKENS` |
| `MODEL_ALIASES` | `{"cv-agent":"anthropic:claude-sonnet-5-5"}` | Alias público de modelo a `proveedor:modelo` (JSON) |
| `ANTHROPIC_API_KEY` | secreto | Clave de Anthropic |
| `EMBEDDING_MODEL` | `voyage-4` | Modelo de embeddings (debe coincidir con el índice) |
| `VOYAGE_API_KEY` | secreto | Clave de Voyage AI (sin ella, solo BM25) |
| `VOYAGE_TIMEOUT_S` | `3.0` | Tope de la consulta de embeddings antes de degradar a BM25 |
| `INDEX_DIR`, `KNOWLEDGE_DIR` | `index`, `knowledge` | Rutas del índice y de las fuentes |
| `MAX_TOOL_ITERATIONS`, `TURN_TIMEOUT_S` | `4`, `60` | Límites del loop de tools |
| `AGENT_API_KEY_HASHES` | `["<hash-sha256>"]` (JSON o lista separada por comas) | Hashes SHA-256 de las API keys válidas |
| `SESSION_SIGNING_KEY` | secreto, mínimo 32 caracteres | Firma de los tokens de sesión del chat |
| `WEB_CHAT_ENABLED` | `true` | Activa `/`, `/static/*` y `/session` |
| `SESSION_TTL_S`, `SESSION_MAX_TURNS` | `1800`, `20` | Vida y turnos de una sesión web |
| `RATE_LIMIT_API_PER_MIN`, `RATE_LIMIT_WEB_PER_MIN` | `30`, `10` | Rate limit por API key y por IP del chat |
| `MAX_BODY_BYTES`, `MAX_INPUT_ITEMS`, `MAX_TEXT_CHARS` | `262144`, `50`, `8000` | Límites de entrada |
| `ALLOWED_CONTACT_EMAILS` | `["contacto@example.com"]` | Únicos correos que el agente puede mostrar |
| `CORS_ALLOW_ORIGINS` | `["https://openresponses.org","https://www.openresponses.org"]` | Orígenes CORS (`*` se rechaza) |
| `STATE_BACKEND` | `memory` (`firestore` en producción) | Almacén de `previous_response_id` |
| `GCP_PROJECT` | `mi-proyecto-gcp` | Proyecto GCP (obligatorio con `STATE_BACKEND=firestore`) |
| `RESPONSE_TTL_HOURS`, `STATE_TIMEOUT_S` | `24`, `4.0` | Retención de respuestas y tope por llamada a Firestore |
| `OTEL_EXPORTER` | `none` (`console`, `gcp`) | Exportador de trazas |
| `OTEL_TRACES_SAMPLER` | `always_on` (lo fija `scripts/deploy.sh`) | Muestreo de trazas; sin esto, el `o=0` que Cloud Run propaga dejaría la mayoría de los turnos sin spans |
| `LOG_LEVEL` | `INFO` | Nivel de logs JSON |
| `COST_PER_MTOK_INPUT_USD`, `COST_PER_MTOK_OUTPUT_USD` | `2.0`, `10.0` | Precios para estimar `cost_usd` en los logs |
| `EVAL_JUDGE_MODEL` | `claude-opus-5-5` | Modelo del juez LLM de los evals |
| `PORT` | `8080` | Puerto en el contenedor |

Para los scripts: `EVAL_API_KEY` (evals) y `SMOKE_API_KEY` (smoke test) son API keys del agente que se leen solo del entorno.

### Cambiar de modelo o de proveedor

- **Otro modelo de Anthropic:** cambia `LLM_MODEL` **y** `MODEL_ALIASES` (el alias `cv-agent` debe apuntar a `LLM_PROVIDER:LLM_MODEL`; si no coinciden la app no arranca).
- **Otro proveedor:** implementa un adaptador de `LLMProvider` en `app/llm/` (una clase con `name` y `async stream(req)` que emita los eventos neutrales de `app/llm/base.py`), regístralo en `app/wiring.py` y ajusta `LLM_PROVIDER`, `LLM_MODEL` y `MODEL_ALIASES` (por ejemplo `{"cv-agent":"otro:modelo-x"}`). `app/agent/`, `app/api/` y `app/tools/` no cambian porque no importan tipos de ningún proveedor. Guía y diseño en el ADR-004 de `docs/ARQUITECTURA.md`.

## API keys y secretos

- Las API keys del agente tienen la forma `cvk_live_…`. **Solo se guarda su hash SHA-256**, se comparan en tiempo constante y se pueden tener varias a la vez (rotación sin cortes).
- Para generar una key: `uv run python scripts/new_api_key.py --label <nombre>`. Imprime la key **una sola vez** y su hash; la key se entrega al cliente y el hash va en `AGENT_API_KEY_HASHES` (en Cloud Run, el secreto `agent-api-keys`).
- En producción, los secretos viven en **Secret Manager** (`anthropic-api-key`, `voyage-api-key`, `agent-api-keys`, `session-signing-key`) y se montan como variables de entorno; GitHub despliega con Workload Identity Federation, sin llaves JSON.
- Nunca se suben al repo: `.env` está en `.gitignore`, `.env.example` no tiene valores, `gitleaks` revisa el historial en CI y los logs redactan cualquier credencial. Procedimientos de carga y rotación: [`infra/README.md`](infra/README.md).

## Evals y CI/CD

| Qué | Comando | Costo |
|---|---|---|
| Tests, lint y tipos | `uv run pytest -q`, `uv run ruff check . && uv run ruff format --check .`, `uv run mypy app` | $0 |
| Recall de recuperación, BM25 | `uv run python scripts/build_index.py --fake && uv run python evals/run_retrieval_eval.py --index index --mode bm25 --threshold 0.70` | $0 |
| Recall de recuperación, híbrido | `uv run python evals/run_retrieval_eval.py --index index --mode hybrid --threshold 0.85` (índice con Voyage) | Voyage |
| Evals end-to-end (34 casos) | `EVAL_API_KEY=<key> uv run python evals/run_evals.py --url <URL> --no-judge` | Anthropic |
| Evals con juez LLM | `... --judge --max-cost 3` (además `ANTHROPIC_API_KEY`) | ~1.5-2 USD |
| Smoke test de una URL | `SMOKE_API_KEY=<key> uv run python scripts/smoke_test.py --url <URL>` | centavos |

Resultados medidos (1344 pruebas offline pasan; recall@5 de 0.79 con BM25 y 0.96 híbrido; evals golden de 34 casos con juez `claude-opus-5-5` contra el servicio desplegado: 34/34, seguridad 6/6; suite oficial de conformidad de Open Responses: 10/10): [`docs/ARQUITECTURA.md`, sección 11](docs/ARQUITECTURA.md#11-evaluación-y-resultados-medidos) y [`docs/evidencias/conformidad.md`](docs/evidencias/conformidad.md).

GitHub Actions (`.github/workflows/`):
- `ci.yml` (PRs y `main`): ruff, mypy, pytest, eval BM25 (umbral 0.70), `pip-audit` y `gitleaks`. No usa secretos.
- `deploy.yml` (push a `main` o manual): tests, índice con Voyage y puerta de recall híbrido (>= 0.85), build y push de la imagen, revisión nueva **sin tráfico** con tag `sha-<7>`, smoke test sobre ese tag y solo entonces promoción al 100 %.
- `evals.yml` (manual): evals end-to-end contra una URL `https://*.run.app`.

## Despliegue

Resumen (todo el procedimiento, el rollback y la rotación de claves están en [`infra/README.md`](infra/README.md)):

1. Bootstrap de GCP, una vez: `PROJECT_ID=<proyecto> GITHUB_REPO=<usuario>/<repo> bash infra/bootstrap.sh` (service accounts, Workload Identity Federation, Secret Manager, Artifact Registry, Firestore con TTL).
2. Cargar los secretos y configurar las variables de GitHub (`GCP_PROJECT_ID`, `GCP_WIF_PROVIDER`, `GCP_DEPLOYER_SA`) y el secreto `SMOKE_API_KEY`.
3. Un push a `main` ejecuta `deploy.yml`. **El primer despliegue termina en rojo en el smoke (403) a propósito**: el servicio nace privado. Concede acceso público una vez (`gcloud run services add-iam-policy-binding cv-agent --region us-central1 --member=allUsers --role=roles/run.invoker`; la autenticación la hace la app) y relanza el workflow con `workflow_dispatch`.
4. Monitoreo: `PROJECT_ID=<proyecto> ALERT_EMAIL=<correo> bash infra/monitoring.sh`.
5. Rollback: `gcloud run services update-traffic cv-agent --region us-central1 --to-revisions <revision-anterior>=100`.

Imagen: `docker build -t cv-agent:local .` (requiere `index/` construido; ~134 MB comprimida). Región `us-central1`, servicio `cv-agent`.

## Estructura del repositorio

```
app/             Servicio FastAPI
  api/           Rutas, esquemas, SSE y ResponseResource (Open Responses)
  agent/         Prompt de sistema versionado y orquestador (loop de tools)
  llm/           LLMProvider, alias de modelo, AnthropicProvider y FakeProvider
  tools/         search_profile, get_timeline, get_project
  retrieval/     Chunking, embeddings (Voyage/Fake), índice y búsqueda híbrida RRF
  knowledge/     Carga y validación de cv.yaml y fichas (elimina lo privado)
  guardrails/    Heurística de injection y redactor de salida en streaming
  security/      API keys, sesiones HMAC, rate limit, límites y cabeceras (CSP)
  state/         MemoryStore y FirestoreStore (previous_response_id, TTL 24 h)
  observability/ Trazas OpenTelemetry y logs JSON
  static/        Chat web (HTML/CSS/JS sin dependencias)
  config.py      Settings tipadas  ·  wiring.py ensamblado  ·  main.py app factory
knowledge/       Fuente pública del CV (cv.yaml) y fichas de proyecto (projects/*.md)
scripts/         build_index.py, new_api_key.py, deploy.sh, smoke_test.py, smoke_anthropic.py
evals/           Recall de recuperación y evals end-to-end (golden.yaml, checks, juez)
tests/           Pruebas unitarias, de contrato, de integración y del chat web
infra/           Bootstrap de GCP, métricas, alertas y dashboard (ver infra/README.md)
.github/         Workflows de CI, deploy y evals; Dependabot
docs/            ARQUITECTURA.md, evidencias (capturas), spec y plan de implementación
Dockerfile       Imagen multi-stage no-root para Cloud Run
```

`index/` (índice generado), `evals/results/` y `.env` están en `.gitignore`. El CV personal original (`dat/`) tampoco se versiona: la fuente pública es `knowledge/cv.yaml`.


---

## Nota sobre esta copia pública

Esta es una copia sin datos personales de un agente de CV real. Para usarla con tu propio perfil:

1. Copia `.env.example` a `.env` y completa tus llaves (nunca las subas al repositorio).
2. Reemplaza `knowledge/cv.yaml` y `knowledge/projects/*.md` con tu información **pública**
   (hay un ejemplo ficticio en esos archivos).
3. Reconstruye el índice: `uv run python scripts/build_index.py`.
4. Algunos tests y los casos de `evals/` verifican datos concretos del perfil original; con el
   perfil de ejemplo esos tests están marcados como omitidos. Escribe tus propios casos en
   `evals/golden.yaml` y `evals/retrieval.yaml`.
5. Los nombres de empresas, personas, cuentas y URLs de esta copia son marcadores de posición.
