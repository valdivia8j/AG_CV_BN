#!/usr/bin/env bash
# Despliega IMAGE como revisión etiquetada TAG y escribe la URL del tag en .tag_url.
# - Si el servicio ya existe, la revisión nueva NO recibe tráfico (--no-traffic); un paso posterior
#   (update-traffic --to-tags) la promueve solo si el smoke test pasa.
# - Si no existe (primer despliegue), se crea con el 100 % del tráfico (no hay revisión previa).
# - No usa --allow-unauthenticated: el deployer solo tiene roles/run.developer (sin setIamPolicy).
#   El acceso público (roles/run.invoker para allUsers) se concede una sola vez, a mano (T22).
# Uso: GCP_PROJECT_ID=... bash scripts/deploy.sh IMAGE TAG
# Opcionales: REGION, SERVICE, MIN_INSTANCES (0), MAX_INSTANCES (3), CONCURRENCY (60),
#             MEMORY (1Gi), PYTHON_BIN (python3)
# Nota: tras un `gcloud run deploy` manual sin --tag/--no-traffic la revisión nueva puede quedar con
# 0 % si el servicio ya existía con tráfico fijado; usa `update-traffic --to-latest` o `--to-tags`.
set -euo pipefail

IMAGE="${1:?Uso: deploy.sh IMAGE TAG}"
TAG="${2:?Uso: deploy.sh IMAGE TAG}"
: "${GCP_PROJECT_ID:?Define GCP_PROJECT_ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-cv-agent}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"   # 1 durante la evaluación evita el arranque en frío
MAX_INSTANCES="${MAX_INSTANCES:-3}"   # acota costo y radio de daño (sin CPU throttling)
CONCURRENCY="${CONCURRENCY:-60}"      # ADR-023: 40-80 con un solo worker
MEMORY="${MEMORY:-1Gi}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNTIME_SA="cv-agent-runtime@${GCP_PROJECT_ID}.iam.gserviceaccount.com"
ERR_FILE="$(mktemp)"
trap 'rm -f "$ERR_FILE"' EXIT

for n in MIN_INSTANCES MAX_INSTANCES CONCURRENCY; do
  if [[ ! "${!n}" =~ ^[0-9]{1,4}$ ]]; then
    echo "$n debe ser un entero (recibido: ${!n})" >&2
    exit 1
  fi
done
if [[ ! "$TAG" =~ ^[a-z][a-z0-9-]{0,45}$ ]]; then
  echo "TAG inválido (minúsculas, dígitos y guiones; debe empezar por letra): $TAG" >&2
  exit 1
fi
if [[ ! "$IMAGE" =~ ^[a-z0-9.-]+/[A-Za-z0-9._/-]+(:[A-Za-z0-9._-]+)?(@sha256:[a-f0-9]+)?$ ]]; then
  echo "IMAGE con formato inesperado: $IMAGE" >&2
  exit 1
fi

# Los secretos se montan desde Secret Manager (nunca en --set-env-vars ni en el repo).
# agent-api-keys contiene una lista JSON de hashes SHA-256 (Settings la acepta como JSON).
SECRETS="ANTHROPIC_API_KEY=anthropic-api-key:latest,VOYAGE_API_KEY=voyage-api-key:latest"
SECRETS+=",AGENT_API_KEY_HASHES=agent-api-keys:latest,SESSION_SIGNING_KEY=session-signing-key:latest"
ENVVARS="LLM_PROVIDER=anthropic,LLM_MODEL=claude-sonnet-5-5,LLM_EFFORT=low"
ENVVARS+=",EMBEDDING_MODEL=voyage-4,STATE_BACKEND=firestore,GCP_PROJECT=${GCP_PROJECT_ID}"
ENVVARS+=",OTEL_EXPORTER=gcp,OTEL_TRACES_SAMPLER=always_on,LOG_LEVEL=INFO"

ARGS=(
  --image "$IMAGE" --region "$REGION" --project "$GCP_PROJECT_ID"
  --service-account "$RUNTIME_SA"
  --set-secrets "$SECRETS" --set-env-vars "$ENVVARS"
  --cpu 1 --memory "$MEMORY" --port 8080 --timeout 120
  --concurrency "$CONCURRENCY" --min-instances "$MIN_INSTANCES" --max-instances "$MAX_INSTANCES"
  --cpu-boost --no-cpu-throttling
  --tag "$TAG" --quiet
)

# Fail closed: solo "lista vacía con el comando exitoso" significa que el servicio no existe.
# Cualquier error de gcloud (permisos, cuota, red) aborta SIN desplegar, para no saltarse la
# puerta de --no-traffic por un fallo transitorio.
if ! EXISTING="$(gcloud run services list --region "$REGION" --project "$GCP_PROJECT_ID" \
  --filter="metadata.name=${SERVICE}" --format='value(metadata.name)' 2>"$ERR_FILE")"; then
  echo "No se pudo consultar si el servicio ${SERVICE} existe; se aborta sin desplegar:" >&2
  cat "$ERR_FILE" >&2
  exit 1
fi
if [[ -n "$EXISTING" ]]; then
  gcloud run deploy "$SERVICE" "${ARGS[@]}" --no-traffic
else
  echo "El servicio ${SERVICE} no existe: primer despliegue (100 % del tráfico)."
  gcloud run deploy "$SERVICE" "${ARGS[@]}"
fi

gcloud run services describe "$SERVICE" --region "$REGION" --project "$GCP_PROJECT_ID" \
  --format=json \
  | "$PYTHON_BIN" -c "import json,sys; d=json.load(sys.stdin); print(next(t['url'] for t in d['status']['traffic'] if t.get('tag')==sys.argv[1]))" "$TAG" \
  > .tag_url
echo "Revisión ${TAG} en $(cat .tag_url)"
