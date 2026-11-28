// Funciones puras del chat (sin DOM): armado del historial dentro de los límites del servidor y
// validación del estado guardado en sessionStorage.
(function (root) {
  "use strict";

  const MAX_ITEMS = 50; // máximo de items de `input` por petición
  const MAX_TEXT = 8000; // máximo de caracteres por texto

  // Recorta a `max` caracteres (marcador "…" incluido) sin partir un par sustituto.
  function clip(text, max = MAX_TEXT) {
    if (text.length <= max) return text;
    let end = max - 1;
    const code = text.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) end -= 1;
    return `${text.slice(0, end)}…`;
  }

  // Historial para reenviar sin previous_response_id: a lo sumo MAX_ITEMS items, cada texto recortado
  // (se conserva el inicio, que es donde está la respuesta), descartando los turnos más antiguos.
  function buildHistoryInput(messages) {
    const items = messages
      .filter((m) => m.text)
      .map((m) => ({ type: "message", role: m.role, content: clip(m.text) }))
      .slice(-MAX_ITEMS);
    while (items.length > 1 && items[0].role !== "user") items.shift();
    return items;
  }

  const isStr = (v) => typeof v === "string";

  // Devuelve el estado si tiene la forma esperada; si no, null (el llamador empieza de cero).
  function validState(raw) {
    if (!raw || typeof raw !== "object" || !Array.isArray(raw.conversations)) return null;
    if (raw.activeId !== null && !isStr(raw.activeId)) return null;
    for (const c of raw.conversations) {
      if (!c || typeof c !== "object" || !isStr(c.id) || !isStr(c.title)) return null;
      if (c.previousResponseId != null && !isStr(c.previousResponseId)) return null;
      if (!Array.isArray(c.messages)) return null;
      for (const m of c.messages) {
        if (!m || typeof m !== "object") return null;
        if (m.role !== "user" && m.role !== "assistant") return null;
        if (!isStr(m.text) || (m.note !== undefined && !isStr(m.note))) return null;
      }
    }
    return { conversations: raw.conversations, activeId: raw.activeId };
  }

  const api = { MAX_ITEMS, MAX_TEXT, clip, buildHistoryInput, validState };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CVUtil = api;
})(typeof window !== "undefined" ? window : globalThis);
