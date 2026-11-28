# Infraestructura (GCP)

## Prerrequisitos
1. Instalar Google Cloud CLI: https://cloud.google.com/sdk/docs/install
2. `gcloud auth login` y crear un proyecto con facturación habilitada (de preferencia dedicado a este servicio).
3. Crear el repositorio de GitHub (público o privado).
4. La cuenta que ejecuta el script necesita rol Owner en el proyecto, o roles de administración equivalentes para: IAM y service accounts, Service Usage (habilitar APIs), Workload Identity Federation, Secret Manager, Artifact Registry y Firestore.

## Bootstrap (una vez)
```bash
PROJECT_ID=<tu-proyecto> GITHUB_REPO=<usuario>/<repo> bash infra/bootstrap.sh
```

- `GITHUB_REPO` debe respetar exactamente las mayúsculas y minúsculas de GitHub (`owner/repo`); el script falla si el formato no es válido.
- El script es idempotente: es seguro volver a ejecutarlo. En la primera ejecución, la consistencia eventual de IAM puede hacer que alguna asignación de rol falle justo después de crear una service account; simplemente vuelve a ejecutarlo.
- Si corriges `GITHUB_REPO` y reejecutas, el provider de WIF se actualiza (la condición anterior se sustituye). Si quedó una asignación `workloadIdentityUser` del repo equivocado, retírala con `gcloud iam service-accounts remove-iam-policy-binding` sobre `cv-agent-deployer`.
- No cambia la configuración global de gcloud (usa `CLOUDSDK_CORE_PROJECT` solo durante la ejecución). Los comandos de abajo asumen que tu proyecto activo es el correcto; si no, añade `--project <tu-proyecto>`.
- La condición de WIF solo acepta el repo indicado, la rama `main` y eventos `push` o `workflow_dispatch`.

### Verificar el TTL de Firestore
El TTL se aplica de forma asíncrona. Comprueba que `responses.expire_at` esté activo (sin esto las conversaciones no expiran a las 24 h):
```bash
gcloud firestore fields ttls list --collection-group=responses
```
Si el script imprimió `AVISO: TTL no aplicado...`, reejecútalo.

### Verificar la exención de índice de `messages_json`
El historial se guarda en un solo string (`responses.messages_json`) que nunca se consulta, así que el script lo exime del índice de campo único (`gcloud firestore indexes fields update messages_json --collection-group=responses --disable-indexes`). Verifica que quedó aplicada:
```bash
gcloud firestore indexes fields list --collection-group=responses
```
TODO (confirmar en el primer despliegue real): la sintaxis de ese comando viene de la documentación de gcloud y no se ha ejecutado contra un proyecto real. Si falla, aplica la exención desde la consola de Firestore (Indexes, Single field, Add exemption) para la colección `responses` y el campo `messages_json`.

### Variables de GitHub
Al final el script imprime tres valores. Configúralos como *variables* (no secretos) en GitHub, Settings, Secrets and variables, Actions, Variables: `GCP_PROJECT_ID`, `GCP_WIF_PROVIDER` y `GCP_DEPLOYER_SA`.

Además hay **un solo secreto de GitHub** (Settings, Secrets and variables, Actions, Secrets): `SMOKE_API_KEY`, una API key del agente (`uv run python scripts/new_api_key.py --label smoke`; su hash va en `agent-api-keys`). Los workflows (`.github/workflows/`, ver ADR-024 en `docs/ARQUITECTURA.md`) no necesitan nada más: no hay llaves JSON de GCP.

### Despliegue y rollback (resumen)
- Un push a `main` ejecuta `deploy.yml`: revisión `sha-<7>` sin tráfico, smoke test sobre su URL y promoción. Si algo falla antes de la promoción, el tráfico sigue en la revisión anterior.
- **Primer despliegue, en tres pasos**: (1) el primer push a `main` crea el servicio (100 % del tráfico, privado): el smoke recibe 403 y el workflow termina **en rojo** (esperado; no se omite el smoke ni se amplía el IAM del deployer). (2) Concede a mano `gcloud run services add-iam-policy-binding cv-agent --region us-central1 --member=allUsers --role=roles/run.invoker` (una política de organización de Domain Restricted Sharing puede bloquearlo: requiere excepción). (3) Relanza con `workflow_dispatch` (Actions, deploy, Run workflow): ahora la revisión sale con `--no-traffic`, el smoke pasa y se promueve (verde).
- `deploy.sh` falla cerrado: si `gcloud run services list` falla (permisos, cuota, red) aborta sin desplegar, en vez de tratarlo como "servicio inexistente".
- `min-instances`: define la variable opcional `MIN_INSTANCES` (por defecto 0) en GitHub Variables para que el pipeline no la reinicie. Tras un `gcloud run deploy` manual la revisión nueva puede quedar en 0 % si el tráfico estaba fijado a revisiones: `gcloud run services update-traffic cv-agent --region us-central1 --to-latest` (o `--to-tags`).
- `deploy.yml` no usa `environment:` (no hay reglas de protección ni secretos de entorno, y los repos privados gratuitos pueden rechazarlo). En un repo público o de pago se puede añadir `environment: production` y mover `SMOKE_API_KEY` a un secreto de ese entorno.
- Pendientes conocidos (no bloquean): limpieza de tags `sha-*` antiguos en Cloud Run; el despliegue no espera a que `ci.yml` pase en el mismo commit (el job `test` repite pruebas, pero no gitleaks ni pip-audit); la imagen de gitleaks está fijada por tag, no por digest.

### Antes del primer despliegue real (checklist)
- [x] Fijadas a SHA de commit las acciones con credenciales (`google-github-actions/auth`, `setup-gcloud`, `get-secretmanager-secrets`, `astral-sh/setup-uv`); `actions/*` siguen por versión mayor: busca el SHA de cada tag con `gh api repos/<owner>/<repo>/git/ref/tags/<tag>` o usa `pin-github-action`; deja el tag en un comentario. Dependabot luego mantiene esos SHA al día.
- Rollback de una revisión ya promovida: `gcloud run services update-traffic cv-agent --region us-central1 --to-revisions <revision-anterior>=100`.
- Para evitar el arranque en frío durante la evaluación: `MIN_INSTANCES=1 bash scripts/deploy.sh <imagen> <tag>` o `gcloud run services update cv-agent --region us-central1 --min-instances 1`.

## Cargar los valores de los secretos (el valor entra por stdin, no queda en el historial)
```bash
read -rs -p 'Anthropic key: ' KEY; echo; printf '%s' "$KEY" | gcloud secrets versions add anthropic-api-key --data-file=- ; unset KEY
read -rs -p 'Voyage key: ' KEY; echo; printf '%s' "$KEY" | gcloud secrets versions add voyage-api-key --data-file=- ; unset KEY
uv run python scripts/new_api_key.py --label plataforma   # imprime la key (una sola vez) y su hash
printf '["<hash1>","<hash2>"]' | gcloud secrets versions add agent-api-keys --data-file=-
uv run python -c "import secrets,sys;sys.stdout.write(secrets.token_urlsafe(32))" | gcloud secrets versions add session-signing-key --data-file=-
```

`scripts/new_api_key.py` existe solo a partir de T16; `agent-api-keys` puede esperar a ese punto.

## Rotar una API key del agente
1. Generar una key nueva con `scripts/new_api_key.py`.
2. Publicar una nueva versión de `agent-api-keys` con los hashes **viejo y nuevo**, y redesplegar.
3. Actualizar la key en la plataforma del reto.
4. Publicar otra versión de `agent-api-keys` con solo el hash nuevo, y redesplegar.

## Rotar claves de proveedor (Anthropic, Voyage) y la clave de firma de sesión
1. Añadir una versión nueva con el comando de la sección anterior.
2. Redesplegar para que el servicio lea la versión nueva.
3. Deshabilitar la versión vieja: `gcloud secrets versions disable <version> --secret=<secreto>`.

Rotar `session-signing-key` invalida las sesiones de chat web activas (duran 30 min).

## Monitoreo: métricas, alertas y dashboard (T19)
Requiere el servicio `cv-agent` desplegado y emitiendo logs (los filtros usan `resource.labels.service_name="cv-agent"`).
```bash
PROJECT_ID=<tu-proyecto> ALERT_EMAIL=tu@correo COST_ALERT_USD=5 bash infra/monitoring.sh
```
- `ALERT_EMAIL` crea (o reutiliza) un canal de correo; alternativamente `NOTIFICATION_CHANNEL=projects/<p>/notificationChannels/<id>`. Sin ninguno, las políticas se crean sin canal y el script avisa.
- `COST_ALERT_USD` (por defecto 5) es el umbral de la alerta de costo estimado de 24 h.
- Es idempotente: las métricas basadas en logs y las políticas (buscadas por `displayName`) se actualizan; el dashboard `cv-agent` se borra y se recrea (puede cambiar su URL). Las métricas `cv_agent_*` aparecen en Cloud Monitoring pocos minutos después del primer log que las alimente.
- Métricas (de `infra/metrics/`): `cv_agent_response_latency_ms`, `cv_agent_response_ttft_ms`, `cv_agent_response_cost_usd` (sobre `response.completed`) y `cv_agent_decision_events` (etiqueta `event`; eventos `guardrail.injection_suspected`, `guardrail.output_redacted`, `retrieval.degraded`, `model.alias_fallback`, `tool_choice.unsatisfied`, `response.failed`).
- Alertas (de `infra/policies/`, PromQL): ratio de 5xx de `run.googleapis.com/request_count` > 5 % en 5 min, y costo estimado de 24 h > `COST_ALERT_USD`. El `displayName` de la alerta de costo es fijo (el umbral va en su documentación) para que cambiar `COST_ALERT_USD` actualice la política en vez de duplicarla.
- `state.trimmed`, `state.too_large` y `tool.error` se emiten como logs pero no están en la métrica de decisión; consúltalos en Logs Explorer (`jsonPayload.event="state.trimmed"`).

### Por verificar en la primera ejecución real (T22)
Nada de esto se ha ejecutado contra GCP (el entorno de desarrollo no tiene `gcloud`). Marcado como `# VERIFY:` en `monitoring.sh`:
0. Permisos de secretos en el primer deploy: `--set-secrets` referencia `agent-api-keys` y `session-signing-key`; `bootstrap.sh` solo concede `secretAccessor` sobre ellos a la service account de runtime. Si el primer despliegue falla con un error de permisos sobre esos secretos, concede `roles/secretmanager.secretAccessor` a `cv-agent-deployer` sobre ambos.
1. Nombres PromQL de las métricas basadas en logs: se asumen `logging_googleapis_com:user_cv_agent_response_latency_ms_bucket`, `..._response_cost_usd_sum` y `..._decision_events` (sin sufijo). Si el panel o la alerta salen vacíos, abre Metrics Explorer (modo PromQL) y comprueba el nombre exacto (para un contador DELTA podría llevar sufijo).
2. Etiqueta `response_code_class="5xx"` y `monitored_resource="cloud_run_revision"` en `run_googleapis_com:request_count`.
3. `gcloud monitoring policies create|update --policy-from-file` con condiciones `conditionPrometheusQueryLanguage` (si la versión de gcloud no lo admite, usar `gcloud alpha monitoring policies ...` o crear la política desde la consola pegando el JSON).
4. `gcloud beta monitoring channels list/create` y el filtro `labels.email_address=`.
5. Filtro `--filter='displayName="..."'` en `policies list` y `dashboards list`.
6. `gcloud monitoring dashboards delete` + `create` (el `update` exige `etag`).
7. Que `mosaicLayout` acepte `prometheusQuery` y `STACKED_BAR` tal como están en `dashboard.json`. Además, `cost_usd` se redondea a 6 decimales en el log, así que respuestas muy baratas pueden sumar 0.
