#!/usr/bin/env bash
# Crea métricas basadas en logs, canal de notificación (opcional), alertas PromQL y dashboard.
# Idempotente: puede reejecutarse (métricas y políticas se actualizan; el dashboard se recrea).
#
# Uso:
#   PROJECT_ID=<proyecto> [ALERT_EMAIL=tu@correo | NOTIFICATION_CHANNEL=projects/../notificationChannels/..] \
#     [COST_ALERT_USD=5] bash infra/monitoring.sh
#
# Sin ALERT_EMAIL ni NOTIFICATION_CHANNEL las políticas se crean sin canal (no notifican a nadie).
# No contiene secretos ni los lee: solo usa gcloud con tu sesión activa.
set -euo pipefail

: "${PROJECT_ID:?Define PROJECT_ID}"
COST_ALERT_USD="${COST_ALERT_USD:-5}"
ALERT_EMAIL="${ALERT_EMAIL:-}"
CHANNEL="${NOTIFICATION_CHANNEL:-}"

if [[ ! "$COST_ALERT_USD" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "COST_ALERT_USD debe ser un número (p. ej. 5 o 2.5)" >&2
  exit 1
fi

# No modifica la configuración global de gcloud del usuario.
export CLOUDSDK_CORE_PROJECT="$PROJECT_ID"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "==> Métricas basadas en logs"
for file in "$DIR"/metrics/*.yaml; do
  name="cv_agent_$(basename "$file" .yaml)"
  if gcloud logging metrics describe "$name" >/dev/null 2>&1; then
    gcloud logging metrics update "$name" --config-from-file="$file"
  else
    gcloud logging metrics create "$name" --config-from-file="$file"
  fi
done

echo "==> Canal de notificación"
if [ -z "$CHANNEL" ] && [ -n "$ALERT_EMAIL" ]; then
  # VERIFY: filtro por labels.email_address y `gcloud beta monitoring channels` (comandos beta).
  CHANNEL="$(gcloud beta monitoring channels list --filter="labels.email_address=${ALERT_EMAIL}" \
    --format='value(name)' | head -1)"
  if [ -z "$CHANNEL" ]; then
    CHANNEL="$(gcloud beta monitoring channels create --display-name="cv-agent alertas" --type=email \
      --channel-labels=email_address="$ALERT_EMAIL" --format='value(name)')"
  fi
fi
if [ -z "$CHANNEL" ]; then
  echo "AVISO: sin ALERT_EMAIL ni NOTIFICATION_CHANNEL; las alertas se crean sin canal de notificación." >&2
else
  echo "Canal: $CHANNEL"
fi

echo "==> Políticas de alerta"
for policy in "$DIR"/policies/*.json; do
  tmp="$(mktemp)"
  if [ -n "$CHANNEL" ]; then
    sed -e "s#CHANNEL_PLACEHOLDER#${CHANNEL}#g" -e "s#COST_PLACEHOLDER#${COST_ALERT_USD}#g" "$policy" > "$tmp"
  else
    # Sin canal: "notificationChannels": [] (se quita el marcador entre comillas).
    sed -e 's#"CHANNEL_PLACEHOLDER"##g' -e "s#COST_PLACEHOLDER#${COST_ALERT_USD}#g" "$policy" > "$tmp"
  fi
  # El displayName es la primera línea con esa clave (2 espacios de sangría) y es estable.
  display="$(sed -n 's/^  "displayName": "\(.*\)",$/\1/p' "$tmp" | head -1)"
  if [ -z "$display" ]; then
    echo "AVISO: no se pudo leer displayName de $policy; se omite" >&2
    rm -f "$tmp"
    continue
  fi
  # VERIFY: --filter con displayName exacto y `gcloud monitoring policies list/update/create` (GA).
  existing="$(gcloud monitoring policies list --filter="displayName=\"${display}\"" \
    --format='value(name)' | head -1)"
  if [ -n "$existing" ]; then
    gcloud monitoring policies update "$existing" --policy-from-file="$tmp" \
      || echo "AVISO: no se pudo actualizar '$display'; revísala en la consola" >&2
  else
    gcloud monitoring policies create --policy-from-file="$tmp"
  fi
  rm -f "$tmp"
done

echo "==> Dashboard"
# VERIFY: dashboards update exige etag; por eso se borra el dashboard previo y se recrea.
old="$(gcloud monitoring dashboards list --filter='displayName="cv-agent"' --format='value(name)' | head -1)"
if [ -n "$old" ]; then
  gcloud monitoring dashboards delete "$old" --quiet \
    || echo "AVISO: no se pudo borrar el dashboard previo ($old); puede quedar duplicado" >&2
fi
gcloud monitoring dashboards create --config-from-file="$DIR/dashboard.json"

echo "Listo: métricas, alertas y dashboard 'cv-agent' (proyecto $PROJECT_ID)."
