# Costos y cómo monitorearlos

Todo lo que puede generar un cobro en este proyecto, quién lo consume, cuánto cuesta (medido o
estimado, indicado en cada caso), qué lo limita y dónde se vigila. Las tarifas cambian: las cifras
marcadas como *estimación* usan las tarifas públicas conocidas al escribir esto (2026-11-28) y hay
que confirmarlas en la página de precios de cada proveedor.

## 1. Resumen

| # | Servicio | Qué lo consume | Costo (orden de magnitud) | Dónde se vigila |
|---|---|---|---|---|
| 1 | **Anthropic API: agente** (Sonnet 5.5) | Cada pregunta al agente (API, plataforma, chat web) | **Medido:** ≈ $0.0064 por respuesta (38 respuestas = $0.24) | Consola de Anthropic (Usage y Limits) + métrica propia `cv_agent_response_cost_usd` |
| 2 | **Anthropic API: juez de evals** (Opus 5.5) | Solo cuando se corren los evals con juez | **Medido:** $0.47 por corrida de 34 casos | Consola de Anthropic |
| 3 | **Voyage AI: embeddings** | Construir el índice (en cada despliegue) y embeber cada consulta de búsqueda | Centavos; sin método de pago el límite es 3 RPM (degrada a BM25) | Panel de Voyage |
| 4 | **Cloud Run** | Instancias y peticiones | **Estimación:** ≈ $1.70/día con `min-instances=1` y CPU siempre asignada (≈ $50/mes); con `min-instances=0`, solo uso | Facturación de GCP, filtrado por servicio Cloud Run |
| 5 | **Artifact Registry** | Una imagen nueva por cada despliegue | Centavos; crece si no se limpian imágenes viejas | Facturación de GCP |
| 6 | **Secret Manager** | 4 secretos con versiones activas y accesos al arrancar | Centavos o gratis (capa gratuita) | Facturación de GCP |
| 7 | **Firestore** | Guardar cada respuesta 24 h (TTL) | Gratis al volumen actual (capa gratuita diaria) | Facturación de GCP |
| 8 | **Cloud Logging** | Logs JSON de cada petición | Gratis al volumen actual (primeros 50 GiB/mes) | Facturación de GCP |
| 9 | **Cloud Trace** | Spans de cada turno (muestreo `always_on`) | Gratis al volumen actual (primeros 2.5 M spans/mes) | Facturación de GCP |
| 10 | **Cloud Monitoring** | Dashboard, 2 alertas, 4 métricas basadas en logs | Gratis o centavos | Facturación de GCP |
| 11 | **GitHub Actions** | `ci` (~1 min) y `deploy` (~3 min) por cada push a `main` | Gratis en repos privados dentro de 2,000 min/mes | Settings → Billing de GitHub |
| 12 | **Tráfico de salida (egress)** | Respuestas HTTP | Despreciable | Facturación de GCP |

No tienen costo: Dependabot, gitleaks, el dashboard y las alertas en sí, ni `gcloud`/`gh`.

## 2. Detalle por servicio

### 2.1 Anthropic: agente (el costo variable principal)
- **Modelo:** `claude-sonnet-5-5` por defecto (`LLM_MODEL` / `LLM_PROVIDER` lo cambian).
- **Costo por turno medido en producción:** 38 respuestas de la corrida de evals sumaron $0.242 en
  `cost_usd` (≈ $0.0064 cada una). Cada petición entra con ≈ 3,350 tokens (prompt de sistema y
  herramientas) y sale con 50 a 200. Un turno con herramientas puede hacer hasta 4 rondas
  (`MAX_TOOL_ITERATIONS`), así que el peor caso por turno es de unos 4 × ese valor.
- **El costo que calcula la app es una estimación:** usa `COST_PER_MTOK_INPUT_USD=2.0` y
  `COST_PER_MTOK_OUTPUT_USD=10.0` (`app/config.py`). Si Anthropic cambia las tarifas, actualiza esas
  dos variables, porque de ahí salen la métrica y la alerta de costo. **La cifra oficial es la de la
  consola de Anthropic.**
- **Topes que acotan el gasto (ya implementados):**
  - API key: `RATE_LIMIT_API_PER_MIN=30` por key.
  - Chat web anónimo: `RATE_LIMIT_WEB_PER_MIN=10` por cliente (IPv6 por /64), 20 turnos por sesión
    (`SESSION_MAX_TURNS`), sesión de 30 min, salida máxima `WEB_MAX_OUTPUT_TOKENS=2048`, cuerpo
    máximo 128 KB, sin herramientas del cliente.
  - Servidor: `LLM_MAX_OUTPUT_TOKENS=4096` y cuerpo máximo 256 KB para cualquier cliente.
- **Dónde vigilarlo:** console.anthropic.com → *Usage* y *Limits*. **Fija un límite de gasto mensual
  ahí** (por ejemplo $20): es la única barrera que ningún bug de la app puede saltarse.

### 2.2 Anthropic: juez de evals
- Solo al ejecutar `evals/run_evals.py` con juez (`--no-judge` lo evita), ya sea en local o desde el
  workflow `evals` (que es solo manual, `workflow_dispatch`).
- **Medido:** $0.47 por corrida completa (34 casos). Más el agente: ≈ $0.24. Total ≈ $0.71.

### 2.3 Voyage AI
- **Construcción del índice:** `scripts/build_index.py` corre en cada despliegue (`deploy.yml`) y al
  desarrollar. Son ≈ 67 fragmentos de texto corto: unos pocos miles de tokens por construcción.
- **Búsqueda:** cada llamada a `search_profile` embebe una consulta corta (hasta 4 por turno).
- **Sin método de pago**, Voyage limita a **3 peticiones por minuto**: con tráfico real la búsqueda
  híbrida degrada a BM25 (el log `retrieval.degraded` lo indica). Con método de pago el límite sube
  y el consumo sigue siendo de centavos.
- **Dónde vigilarlo:** dashboard de Voyage AI (Usage).

### 2.4 Cloud Run
- Servicio `cv-agent`, `us-central1`, 1 vCPU, 1 GiB, **CPU siempre asignada** (`--no-cpu-throttling`),
  `max-instances=3`, `min-instances` controlado por la variable de GitHub `MIN_INSTANCES`.
- **Con `min-instances=1`:** una instancia está facturada las 24 h. *Estimación* con tarifas de
  `us-central1` (facturación por instancia): ≈ 1 vCPU × $0.000018/s + 1 GiB × $0.000002/s ≈
  **$1.70/día ≈ $12/semana ≈ $50/mes**. Con `min-instances=0` solo se paga por el tiempo de uso (casi
  cero a este volumen) pero el primer turno tras un rato sin tráfico sufre un arranque en frío de
  varios segundos.
- **Alternativa más barata** (no aplicada): activar el throttling de CPU con instancia mínima. Baja
  el costo de la instancia inactiva a ≈ $0.2/día, pero hay que verificar que la exportación de
  trazas en segundo plano no se pierda.
- **Cómo bajar o subir:** variable de GitHub `MIN_INSTANCES` (0 o 1) y relanzar el despliegue, o
  `gcloud run services update cv-agent --region us-central1 --min-instances N`.

### 2.5 Resto de servicios de GCP (centavos)
- **Artifact Registry:** el repositorio `cv-agent` guarda una imagen por despliegue y no tiene
  política de limpieza: crece despacio. Conviene una política que conserve solo las últimas ~10.
- **Secret Manager:** 4 secretos (`anthropic-api-key`, `voyage-api-key`, `agent-api-keys`,
  `session-signing-key`). Cada versión activa y cada acceso cuestan fracciones de centavo; la capa
  gratuita cubre este volumen.
- **Firestore:** colección `responses` con TTL de 24 h. Muy por debajo de la capa gratuita diaria.
- **Logging, Trace, Monitoring:** dentro de las capas gratuitas con el tráfico actual. Si el tráfico
  creciera mucho, el muestreo de trazas (`OTEL_TRACES_SAMPLER=always_on` en `scripts/deploy.sh`) es la
  primera perilla.

## 3. Riesgo principal: el chat web es público
La URL del servicio es pública y el chat de la raíz (`/`) **no pide API key**: cualquier persona con
la URL puede hacer preguntas que se pagan a Anthropic.
- Por cliente, los topes dejan el gasto máximo en ≈ 10 turnos/min × $0.0064 ≈ **$3.8 por hora y por
  IP** si alguien lo martilla.
- **No hay un tope global del chat web** (muchas IPs distintas sumarían). Está registrado como
  pendiente conocido en `docs/ARQUITECTURA.md`.
- **Mitigaciones ya disponibles:** (1) el límite de gasto mensual de Anthropic (2.1), (2) la alerta
  de costo (sección 4) y (3) apagar el chat web con `WEB_CHAT_ENABLED=false` (la API con key sigue
  funcionando, que es lo que usa la plataforma del reto).
- **Mejora pendiente si se mantiene público:** un presupuesto global de turnos web por hora.

## 4. Cómo monitorearlo (lista de verificación)
1. **Anthropic:** console.anthropic.com → fija *límite de gasto mensual*; revisa *Usage* cada semana.
2. **Voyage:** registra un método de pago (evita el límite de 3 RPM) y revisa *Usage*.
3. **GCP, presupuesto:** Facturación → *Presupuestos y alertas* → crea un presupuesto mensual (por
   ejemplo $20) con alertas al 50 %, 90 % y 100 %.
4. **GCP, informe:** Facturación → *Informes*, agrupa por *Servicio* para ver qué cobra cada uno.
5. **Alerta propia (ya creada):** `cv-agent: costo estimado 24 h sobre el umbral diario (USD)`
   (umbral `COST_ALERT_USD`, por defecto $5/día). Usa la métrica `cv_agent_response_cost_usd`, que
   se alimenta del `cost_usd` estimado de cada respuesta (sección 2.1).
6. **Alerta propia de errores:** `cv-agent: tasa de 5xx > 5% (5 min)`.
7. **Dashboard:** Monitoring → Dashboards → `cv-agent` (costo, latencia y eventos).
8. **GitHub:** Settings → Billing and plans → minutos de Actions.

## 5. Estado y recordatorios
| Acción | Estado |
|---|---|
| Alertas propias de costo y de 5xx | Creadas |
| Límite de gasto en Anthropic | **Por hacer (tuyo)** |
| Método de pago en Voyage | **Por hacer (tuyo)** |
| Presupuesto en facturación de GCP | **Por hacer (tuyo)** |
| Bajar `MIN_INSTANCES` a 0 tras la evaluación | **Por hacer (después de la evaluación del reto)** |
| Política de limpieza de imágenes en Artifact Registry | Pendiente (opcional) |
| Tope global del chat web | Pendiente (opcional) |
