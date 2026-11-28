# Conformidad con Open Responses (suite oficial)

Suite: https://openresponses.org/compliance (modo "Browser Runnable", 10 pruebas). Servicio:
`https://cv-agent-xxxx-uc.a.run.app` (Base URL de la suite con `/v1` al final), modelo
`cv-agent`, cabecera `Authorization` con prefijo Bearer.

## Resultado final (2026-11-28)

**10 pasaron, 0 fallaron**, contra la revisión desplegada tras el commit `b815ef2`.

| Prueba | Resultado |
|---|---|
| Basic Text Response | ✓ |
| Assistant Message Phase | ✓ |
| Response Output Phase Schema | ✓ |
| Streaming Response | ✓ |
| System Prompt | ✓ |
| Tool Calling | ✓ |
| Image Input | ✓ |
| Multi-turn Conversation | ✓ |
| Compaction Endpoint | ✓ |
| Compaction Missing Required Model | ✓ |

## Historial de intentos (qué se corrigió en cada uno)

| Intento | Resultado | Causa | Corrección |
|---|---|---|---|
| 1 | 1 de 10 (solo la prueba de esquema, que no usa red) | El preflight CORS del navegador pedía cabeceras fuera de la lista y recibía 400 ("Failed to fetch") | Dejar de limitar las cabeceras de petición; la barrera es el origen (`612dfa1`) |
| 2 | 1 de 10 | La suite se sirve desde `https://www.openresponses.org`; solo estaba permitido el dominio sin `www` (visto en el `Referer` de los logs de Cloud Run) | Añadir el origen `www` (`cda56f2`) |
| 3 | 1 de 10 | Error de configuración en la prueba: la Base URL se pegó sin `/v1`, la suite llama a `<Base URL>/responses` y la app devolvió 404 | Usar `.../v1` como Base URL (sin cambio de código) |
| 4 | 8 de 10 | `POST /v1/responses/compact` no existía (404 en las 2 pruebas de compactación) | Implementar el endpoint (ADR-027, `b815ef2`) |
| 5 | **10 de 10** | | |

## Qué se aprendió
- Las fallas de las pruebas desde navegador no llegan a la app si el preflight falla: el diagnóstico
  salió de los logs de Cloud Run (`httpRequest.requestUrl`, `referer`, estatus), no del mensaje
  "Failed to fetch".
- `/healthz` está reservado por el frontend público de Cloud Run (404 de Google); la sonda externa
  usa `/health`.
