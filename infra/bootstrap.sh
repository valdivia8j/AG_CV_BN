#!/usr/bin/env bash
# Prepara el proyecto de GCP para cv-agent. Idempotente: puede ejecutarse varias veces.
# Uso: PROJECT_ID=mi-proyecto GITHUB_REPO=usuario/repo bash infra/bootstrap.sh
set -euo pipefail

: "${PROJECT_ID:?Define PROJECT_ID}"
: "${GITHUB_REPO:?Define GITHUB_REPO como owner/repo}"
REGION="${REGION:-us-central1}"
RUNTIME_SA="cv-agent-runtime@${PROJECT_ID}.iam.gserviceaccount.com"
DEPLOYER_SA="cv-agent-deployer@${PROJECT_ID}.iam.gserviceaccount.com"
POOL="github-pool"
PROVIDER="github-provider"

if [[ ! "$GITHUB_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  echo "GITHUB_REPO debe tener formato owner/repo (respeta mayúsculas/minúsculas de GitHub)" >&2
  exit 1
fi

# No modifica la configuración global de gcloud del usuario.
export CLOUDSDK_CORE_PROJECT="$PROJECT_ID"

echo "==> APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com firestore.googleapis.com cloudtrace.googleapis.com \
  logging.googleapis.com monitoring.googleapis.com iam.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com

echo "==> Artifact Registry"
gcloud artifacts repositories describe cv-agent --location "$REGION" >/dev/null 2>&1 \
  || gcloud artifacts repositories create cv-agent --repository-format=docker --location="$REGION"

echo "==> Firestore (nativo) + TTL"
gcloud firestore databases describe --database="(default)" >/dev/null 2>&1 \
  || gcloud firestore databases create --location="$REGION" --type=firestore-native
gcloud firestore fields ttls update expire_at --collection-group=responses --enable-ttl --async --quiet \
  || echo "AVISO: TTL no aplicado en responses.expire_at; reejecuta" >&2
# messages_json (historial como un string de hasta ~900 KB) no se consulta: se exime del índice
# de campo único para no pagar escrituras de índice ni acercarse a los límites de entradas.
gcloud firestore indexes fields update messages_json --collection-group=responses --disable-indexes --async --quiet \
  || echo "AVISO: exención de índice no aplicada en responses.messages_json; reejecuta" >&2

echo "==> Service accounts"
create_sa() {
  gcloud iam service-accounts describe "$1@${PROJECT_ID}.iam.gserviceaccount.com" >/dev/null 2>&1 \
    || gcloud iam service-accounts create "$1" --display-name "$2"
}
create_sa cv-agent-runtime "cv-agent runtime"
create_sa cv-agent-deployer "cv-agent deployer (GitHub WIF)"

for role in roles/datastore.user roles/cloudtrace.agent roles/logging.logWriter roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${RUNTIME_SA}" \
    --role "$role" --condition=None >/dev/null
done

gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${DEPLOYER_SA}" \
  --role roles/run.developer --condition=None >/dev/null
gcloud artifacts repositories add-iam-policy-binding cv-agent --location "$REGION" \
  --member "serviceAccount:${DEPLOYER_SA}" --role roles/artifactregistry.writer >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" \
  --member "serviceAccount:${DEPLOYER_SA}" --role roles/iam.serviceAccountUser >/dev/null

echo "==> Secretos (contenedores vacíos; los valores los carga el usuario)"
for secret in anthropic-api-key voyage-api-key agent-api-keys session-signing-key; do
  gcloud secrets describe "$secret" >/dev/null 2>&1 \
    || gcloud secrets create "$secret" --replication-policy=automatic
  gcloud secrets add-iam-policy-binding "$secret" --member "serviceAccount:${RUNTIME_SA}" \
    --role roles/secretmanager.secretAccessor >/dev/null
done
# CI lee voyage (construir el índice) y anthropic (juez de evals).
for secret in voyage-api-key anthropic-api-key; do
  gcloud secrets add-iam-policy-binding "$secret" --member "serviceAccount:${DEPLOYER_SA}" \
    --role roles/secretmanager.secretAccessor >/dev/null
done

echo "==> Workload Identity Federation para GitHub (solo ${GITHUB_REPO}, rama main)"
gcloud iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1 \
  || gcloud iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub"
ATTR_MAPPING="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref"
ATTR_CONDITION="assertion.repository=='${GITHUB_REPO}' && assertion.ref=='refs/heads/main' && assertion.event_name in ['push','workflow_dispatch']"
if gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
  --workload-identity-pool="$POOL" >/dev/null 2>&1; then
  # Si ya existe, actualiza mapeo y condición para que un GITHUB_REPO corregido sustituya al anterior.
  gcloud iam workload-identity-pools providers update-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --attribute-mapping="$ATTR_MAPPING" \
    --attribute-condition="$ATTR_CONDITION"
else
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="$ATTR_MAPPING" --attribute-condition="$ATTR_CONDITION"
fi
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" >/dev/null

echo
echo "Listo. Configura estas *variables* (no secretos) en GitHub → Settings → Variables:"
echo "  GCP_PROJECT_ID=${PROJECT_ID}"
echo "  GCP_WIF_PROVIDER=projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"
echo "  GCP_DEPLOYER_SA=${DEPLOYER_SA}"
