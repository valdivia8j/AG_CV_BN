// Chat web: consume POST /v1/responses (Open Responses, SSE) con un token de sesión de corta vida.
// El texto del modelo solo entra al DOM por textContent o por CVMarkdown.render (nodos, sin HTML).
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const els = {
    app: $("app"), main: $("main"), sidebar: $("sidebar"), history: $("history"), greeting: $("greeting"),
    empty: $("empty"), thread: $("thread"), live: $("live"), composer: $("composer"),
    input: $("input"), send: $("send"), stop: $("stop"), chips: $("chips"), newChat: $("new-chat"),
    clearAll: $("clear-all"), collapse: $("collapse"), expand: $("expand"),
    openSidebar: $("open-sidebar"), scrim: $("scrim"), aboutBtn: $("about-btn"), about: $("about"),
  };
  const STORE_KEY = "cvagent.conversations.v1";
  const MAX_STORED = 30; // conversaciones guardadas en la pestaña
  const GENERIC = "Ocurrió un error inesperado. Inténtalo de nuevo.";
  const TOOL_LABELS = {
    search_profile: "Consultando el perfil…",
    get_timeline: "Revisando la trayectoria…",
    get_project: "Abriendo la ficha del proyecto…",
  };
  const ERRORS = {
    rate_limit_exceeded: "Enviaste muchas preguntas seguidas. Espera un momento e inténtalo de nuevo.",
    model_unavailable: "El modelo no respondió. Inténtalo de nuevo.",
    limit_exceeded: "Tu mensaje es demasiado largo (máximo 8000 caracteres).",
    session_expired: "La sesión expiró. Inténtalo de nuevo.",
    session_exhausted: "Se alcanzó el máximo de preguntas de esta sesión. Inténtalo de nuevo.",
  };

  class ChatError extends Error {
    constructor(message, code) {
      super(message);
      this.code = code;
    }
  }

  // --- Estado (sessionStorage: vive solo mientras dure la pestaña) ---
  const emptyState = () => ({ conversations: [], activeId: null });
  function loadState() {
    try {
      // Si el JSON guardado no tiene la forma esperada se descarta entero (nunca lanza al arrancar).
      const valid = window.CVUtil.validState(JSON.parse(sessionStorage.getItem(STORE_KEY)));
      if (valid) return valid;
    } catch { /* almacenamiento bloqueado o corrupto: se empieza de cero */ }
    return emptyState();
  }
  let state = loadState();
  function saveState() {
    try {
      state.conversations = state.conversations.slice(-MAX_STORED);
      sessionStorage.setItem(STORE_KEY, JSON.stringify(state));
    } catch { /* sin persistencia: el chat sigue funcionando en memoria */ }
  }
  const activeConversation = () => state.conversations.find((c) => c.id === state.activeId) || null;
  const newId = () => (crypto.randomUUID ? crypto.randomUUID() : `c${Date.now()}${Math.random()}`);

  let session = null; // { token, expiresAt } solo en memoria
  let controller = null; // AbortController del turno en curso
  let sessionPromise = null;

  function greeting() {
    const h = new Date().getHours();
    if (h >= 5 && h < 12) return "Buenos días";
    return h >= 12 && h < 19 ? "Buenas tardes" : "Buenas noches";
  }

  // --- Sesión ---
  async function fetchSession() {
    let r;
    try {
      r = await fetch("/session", { method: "POST" });
    } catch {
      throw new ChatError("No hay conexión con el servidor. Revisa tu red e inténtalo de nuevo.");
    }
    if (r.status === 429) throw new ChatError(await waitMessage(r));
    if (!r.ok) throw new ChatError("No fue posible iniciar la sesión del chat.");
    const data = await r.json();
    session = { token: data.token, expiresAt: data.expires_at };
    return session.token;
  }
  function getToken(force = false) {
    if (!force && session && session.expiresAt * 1000 - Date.now() > 30000) {
      return Promise.resolve(session.token);
    }
    sessionPromise = sessionPromise || fetchSession().finally(() => { sessionPromise = null; });
    return sessionPromise;
  }

  // --- Errores ---
  async function waitMessage(r) {
    const secs = Number.parseInt(r.headers.get("Retry-After") || "", 10);
    return Number.isFinite(secs) && secs > 0
      ? `Enviaste muchas preguntas seguidas. Espera ${secs} s e inténtalo de nuevo.`
      : ERRORS.rate_limit_exceeded;
  }
  const friendly = (error) => (error && ERRORS[error.code]) || GENERIC;
  async function errorFromResponse(r) {
    if (r.status === 429) return new ChatError(await waitMessage(r));
    if (r.status === 401) return new ChatError(ERRORS.session_expired);
    try {
      const error = (await r.json()).error;
      return new ChatError(friendly(error), error && error.code);
    } catch {
      return new ChatError(GENERIC);
    }
  }

  // --- DOM ---
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function messageNode(role, text) {
    const wrap = el("div", `msg ${role}`);
    const bubble = el("div", "bubble");
    if (role === "assistant") {
      const avatar = el("span", "avatar", "JV");
      avatar.setAttribute("aria-hidden", "true");
      const content = el("div", "content");
      bubble.append(window.CVMarkdown.render(text));
      content.append(bubble);
      wrap.append(avatar, content);
    } else {
      bubble.textContent = text;
      wrap.append(bubble);
    }
    return wrap;
  }

  function storedMessageNode(m) {
    const node = messageNode(m.role, m.text);
    if (m.note) node.querySelector(".content").append(el("p", "note", m.note));
    return node;
  }

  function renderHistory() {
    const items = state.conversations.slice().reverse().map((c) => {
      const li = el("li");
      const b = el("button", `history-item${c.id === state.activeId ? " active" : ""}`, c.title);
      b.type = "button";
      if (c.id === state.activeId) b.setAttribute("aria-current", "true");
      b.addEventListener("click", () => {
        if (controller) return;
        state.activeId = c.id;
        saveState();
        render();
        closeDrawer();
        els.input.focus();
      });
      li.append(b);
      return li;
    });
    els.history.replaceChildren(...items);
    els.clearAll.hidden = state.conversations.length === 0;
  }

  function renderThread() {
    const conv = activeConversation();
    const has = Boolean(conv && conv.messages.length);
    els.app.classList.toggle("has-thread", has);
    els.empty.hidden = has;
    els.thread.hidden = !has;
    els.thread.replaceChildren(...(has ? conv.messages.map(storedMessageNode) : []));
    scrollToEnd();
  }

  function render() {
    els.greeting.textContent = greeting();
    renderHistory();
    renderThread();
  }

  const scrollToEnd = () => { els.thread.scrollTop = els.thread.scrollHeight; };
  const announce = (text) => { els.live.textContent = text; };

  function setBusy(busy) {
    els.send.hidden = busy;
    els.stop.hidden = !busy;
  }

  function showError(container, message, onRetry) {
    const box = el("div", "error-box");
    box.setAttribute("role", "alert");
    const retry = el("button", "retry", "Reintentar");
    retry.type = "button";
    retry.addEventListener("click", onRetry);
    box.append(el("span", null, message), retry);
    container.replaceChildren(box);
    retry.focus();
  }

  // --- SSE ---
  // Un bloque SSE son líneas "event:"/"data:" separadas por una línea en blanco.
  function parseBlock(block) {
    const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim());
    const joined = data.join("\n");
    if (!joined || joined === "[DONE]") return null;
    try {
      return JSON.parse(joined);
    } catch {
      return null; // evento malformado: se ignora
    }
  }

  function buildInput(conv, fresh) {
    // Con previous_response_id basta el último mensaje; si no, se reenvía el historial recortado a
    // los límites del servidor (<= 50 items, <= 8000 caracteres por texto).
    const last = conv.messages[conv.messages.length - 1];
    if (fresh || conv.previousResponseId || conv.messages.length === 1) {
      return window.CVUtil.clip(last.text);
    }
    return window.CVUtil.buildHistoryInput(conv.messages);
  }

  // `recovery` lleva una bandera por cada recuperación para que cada una ocurra a lo sumo una vez
  // por turno (ambas pueden darse en el mismo turno, nunca en bucle).
  async function streamResponse(conv, handlers, signal, recovery = {}) {
    const token = await getToken();
    const body = {
      model: "cv-agent", input: buildInput(conv, recovery.fresh), stream: true, store: true,
    };
    if (conv.previousResponseId) body.previous_response_id = conv.previousResponseId;
    let r;
    try {
      r = await fetch("/v1/responses", {
        method: "POST", signal,
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify(body),
      });
    } catch (err) {
      if (err.name === "AbortError") throw err;
      throw new ChatError("No hay conexión con el servidor. Revisa tu red e inténtalo de nuevo.");
    }
    if (r.status === 401 && !recovery.renewed) { // sesión vencida o agotada: se renueva una vez
      await getToken(true);
      return streamResponse(conv, handlers, signal, { ...recovery, renewed: true });
    }
    if (r.status === 404 && conv.previousResponseId && !recovery.history) {
      conv.previousResponseId = null; // la respuesta previa expiró (TTL 24 h): se reenvía el historial
      return streamResponse(conv, handlers, signal, { ...recovery, history: true });
    }
    if (!r.ok) {
      const err = await errorFromResponse(r);
      const last = conv.messages[conv.messages.length - 1].text;
      if (err.code === "limit_exceeded" && last.length <= window.CVUtil.MAX_TEXT && !recovery.fresh) {
        // El mensaje cabe: lo que excede es el contexto acumulado. Se empieza una conversación nueva.
        conv.previousResponseId = null;
        return streamResponse(conv, handlers, signal, { ...recovery, fresh: true });
      }
      throw err;
    }

    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let responseId = null;
    let terminal = false;
    let incomplete = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const ev = parseBlock(buffer.slice(0, cut));
        buffer = buffer.slice(cut + 2);
        if (!ev) continue;
        switch (ev.type) {
          case "response.created":
            responseId = ev.response.id;
            break;
          case "response.completed":
            responseId = ev.response.id;
            terminal = true;
            break;
          case "response.incomplete":
            responseId = ev.response.id;
            terminal = true;
            incomplete = (ev.response.incomplete_details || {}).reason || "unknown";
            break;
          case "cvagent:tool_call.started":
            handlers.onStatus(
              (typeof ev.name === "string" && Object.hasOwn(TOOL_LABELS, ev.name) && TOOL_LABELS[ev.name])
              || "Consultando…",
            );
            break;
          case "cvagent:tool_call.done":
            handlers.onStatus("Preparando la respuesta…");
            break;
          case "response.output_text.delta":
            handlers.onDelta(ev.delta);
            break;
          case "error":
            throw new ChatError(friendly(ev.error));
          case "response.failed":
            throw new ChatError(GENERIC);
          default:
            break;
        }
      }
    }
    if (!terminal) throw new ChatError("La conexión se interrumpió antes de terminar la respuesta.");
    return { responseId, incomplete };
  }

  async function send(raw) {
    const text = raw.trim();
    if (!text || controller) return;
    let conv = activeConversation();
    if (!conv) {
      conv = { id: newId(), title: text.slice(0, 48), previousResponseId: null, messages: [] };
      state.conversations.push(conv);
      state.activeId = conv.id;
    }
    conv.messages.push({ role: "user", text });
    saveState();
    render();

    const node = messageNode("assistant", "");
    const content = node.querySelector(".content");
    const bubble = node.querySelector(".bubble");
    const status = el("div", "tool-status", "Pensando…");
    content.prepend(status);
    els.thread.append(node);
    scrollToEnd();
    announce("Pensando…");

    let answer = "";
    let frame = 0;
    const paint = () => {
      frame = 0;
      bubble.replaceChildren(window.CVMarkdown.render(answer));
      scrollToEnd();
    };
    controller = new AbortController();
    setBusy(true);
    try {
      const result = await streamResponse(conv, {
        onStatus: (label) => { status.textContent = label; },
        onDelta: (delta) => {
          if (!answer) status.hidden = true;
          answer += delta;
          if (!frame) frame = requestAnimationFrame(paint); // a lo sumo un re-render por cuadro
        },
      }, controller.signal);
      if (frame) cancelAnimationFrame(frame);
      paint();
      status.remove();
      const reply = { role: "assistant", text: answer };
      if (result.incomplete) {
        reply.note = result.incomplete === "max_output_tokens"
          ? "La respuesta se cortó por longitud."
          : "La respuesta quedó incompleta.";
        content.append(el("p", "note", reply.note));
      }
      conv.previousResponseId = result.responseId;
      conv.messages.push(reply);
      saveState();
      announce(answer || "Respuesta vacía.");
    } catch (err) {
      if (frame) cancelAnimationFrame(frame);
      status.remove();
      if (err.name === "AbortError") {
        if (answer) {
          paint();
          // La respuesta cortada no se guarda en el servidor: el próximo turno reenvía el historial.
          conv.previousResponseId = null;
          conv.messages.push({ role: "assistant", text: answer, note: "Respuesta detenida." });
          content.append(el("p", "note", "Respuesta detenida."));
          saveState();
        } else {
          // Sin texto aún: no queda burbuja vacía; el mensaje del usuario sigue visible.
          node.className = "msg stopped";
          node.replaceChildren(el("p", "note", "Respuesta detenida."));
        }
        announce("Respuesta detenida.");
      } else {
        const message = err instanceof ChatError ? err.message : GENERIC;
        announce(message);
        showError(content, message, () => {
          node.remove();
          conv.messages.pop(); // el mensaje del usuario se vuelve a enviar
          saveState();
          send(text);
        });
      }
    } finally {
      controller = null;
      setBusy(false);
      renderHistory();
      if (!document.activeElement || document.activeElement === document.body) els.input.focus();
    }
  }

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 200)}px`;
  }

  // Cajón móvil: mientras está abierto, el contenido principal queda inerte (sin foco ni lectores).
  function setMainInert(inert) {
    for (const name of ["inert", "aria-hidden"]) {
      if (inert) els.main.setAttribute(name, name === "inert" ? "" : "true");
      else els.main.removeAttribute(name);
    }
  }
  function openDrawer() {
    els.app.classList.add("sidebar-open");
    els.scrim.hidden = false;
    els.openSidebar.setAttribute("aria-expanded", "true");
    setMainInert(true);
    // El cajón pasa de visibility:hidden a visible: el foco solo es posible unos ms después.
    setTimeout(() => els.newChat.focus(), 50);
  }
  function closeDrawer() {
    const wasOpen = els.app.classList.contains("sidebar-open");
    els.app.classList.remove("sidebar-open");
    els.scrim.hidden = true;
    els.openSidebar.setAttribute("aria-expanded", "false");
    setMainInert(false);
    return wasOpen;
  }
  function trapTab(e) { // Tab y Shift+Tab ciclan dentro del cajón abierto
    if (e.key !== "Tab" || !els.app.classList.contains("sidebar-open")) return;
    const items = [...els.sidebar.querySelectorAll("button:not([hidden])")]
      .filter((n) => n.getClientRects().length);
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    const active = document.activeElement;
    if (!els.sidebar.contains(active) || (e.shiftKey && active === first)) {
      e.preventDefault();
      (e.shiftKey ? last : first).focus();
    } else if (!e.shiftKey && active === last) {
      e.preventDefault();
      first.focus();
    }
  }

  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    if (controller) return;
    const value = els.input.value;
    els.input.value = "";
    autosize();
    send(value);
  });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.composer.requestSubmit();
    }
  });
  els.input.addEventListener("input", autosize);
  els.stop.addEventListener("click", () => controller && controller.abort());
  els.chips.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (chip) send(chip.textContent);
  });
  els.newChat.addEventListener("click", () => {
    if (controller) return;
    state.activeId = null;
    saveState();
    render();
    closeDrawer();
    els.input.focus();
  });
  els.clearAll.addEventListener("click", () => {
    if (controller || !window.confirm("¿Borrar todas las conversaciones de esta pestaña?")) return;
    state = emptyState();
    saveState();
    render();
    closeDrawer();
    els.input.focus();
  });
  els.collapse.addEventListener("click", () => {
    els.app.classList.add("sidebar-collapsed");
    els.collapse.setAttribute("aria-expanded", "false");
    els.expand.hidden = false;
    els.expand.focus();
  });
  els.expand.addEventListener("click", () => {
    els.app.classList.remove("sidebar-collapsed");
    els.collapse.setAttribute("aria-expanded", "true");
    els.expand.hidden = true;
    els.newChat.focus();
  });
  els.openSidebar.addEventListener("click", openDrawer);
  els.scrim.addEventListener("click", () => { closeDrawer(); els.openSidebar.focus(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && closeDrawer()) els.openSidebar.focus();
    trapTab(e);
  });
  // Al pasar a escritorio con el cajón abierto se cierra (para no dejar el contenido inerte).
  window.matchMedia("(min-width: 769px)").addEventListener("change", (e) => {
    if (e.matches) closeDrawer();
  });
  els.aboutBtn.addEventListener("click", () => els.about.showModal());

  render();
  els.input.focus();
})();
