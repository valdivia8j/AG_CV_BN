// Markdown mínimo y seguro.
// parse() es una función pura (texto -> árbol de datos, sin DOM); render() construye nodos DOM solo
// con createElement/createTextNode. El texto del modelo nunca se interpreta como HTML: no hay
// asignación de HTML, así que `<img onerror=...>` se muestra como texto literal.
(function (root) {
  "use strict";

  // Solo http(s) y mailto. Cualquier otro esquema (javascript:, data:, vbscript:...) se rechaza.
  const SAFE_URL = /^(?:https?:\/\/|mailto:)[^\s<>"'`]+$/i;
  const safeUrl = (url) => SAFE_URL.test(url);

  // Topes para que ninguna entrada (p. ej. 50 000 corchetes) vuelva cuadrática la expresión regular.
  const MAX_INPUT = 20000; // más allá de esto el texto se muestra como párrafos de texto plano
  const MAX_INLINE = 5000; // largo máximo de una línea que pasa por el análisis en línea

  // Orden de las alternativas: negrita, código, enlace [t](u), URL suelta, correo, cursiva.
  const INLINE = new RegExp(
    [
      "\\*\\*(?<strong>[^*\\n]{1,500}?)\\*\\*",
      "`(?<code>[^`\\n]{1,500})`",
      "\\[(?<label>[^\\]\\n]{1,200})\\]\\((?<href>[^)\\s]{1,2000})\\)",
      "(?<bare>https?:\\/\\/[^\\s<>\"'`)\\]]*[^\\s<>\"'`)\\].,;:!?])",
      "(?<![\\w.@])(?<mail>[\\w.+-]+@[A-Za-z0-9-]+(?:\\.[A-Za-z0-9-]+)+)",
      "(?<![*\\w])\\*(?<em>[^*\\s](?:[^*\\n]{0,498}[^*\\s])?)\\*(?!\\*)",
    ].join("|"),
    "g",
  );

  function parseInline(text) {
    if (text.length > MAX_INLINE) {
      return [...parseInline(text.slice(0, MAX_INLINE)), { t: "text", v: text.slice(MAX_INLINE) }];
    }
    const out = [];
    let last = 0;
    const pushText = (value) => { if (value) out.push({ t: "text", v: value }); };
    for (const m of text.matchAll(INLINE)) {
      pushText(text.slice(last, m.index));
      last = m.index + m[0].length;
      const g = m.groups;
      if (g.strong !== undefined) out.push({ t: "strong", v: g.strong });
      else if (g.code !== undefined) out.push({ t: "code", v: g.code });
      else if (g.label !== undefined) {
        if (safeUrl(g.href)) out.push({ t: "link", v: g.label, href: g.href });
        else pushText(m[0]); // esquema no permitido: se muestra tal cual, sin enlace
      } else if (g.bare !== undefined) out.push({ t: "link", v: g.bare, href: g.bare });
      else if (g.mail !== undefined) out.push({ t: "link", v: g.mail, href: `mailto:${g.mail}` });
      else out.push({ t: "em", v: g.em });
    }
    pushText(text.slice(last));
    return out;
  }

  // Tramo posterior al tope: solo texto plano, un párrafo por línea no vacía.
  function plainBlocks(text) {
    return text.split("\n").filter((l) => l.trim()).map((l) => ({ t: "p", lines: [[{ t: "text", v: l }]] }));
  }

  function parse(markdown) {
    const source = String(markdown);
    if (source.length > MAX_INPUT) {
      return [...parse(source.slice(0, MAX_INPUT)), ...plainBlocks(source.slice(MAX_INPUT))];
    }
    const blocks = [];
    let para = [];
    let list = null;
    let fence = null;
    const flush = () => {
      if (para.length) blocks.push({ t: "p", lines: para.map(parseInline) });
      para = [];
    };
    for (const raw of source.replace(/\r\n?/g, "\n").split("\n")) {
      if (/^\s*```/.test(raw)) { // bloque de código: puede quedar abierto mientras llega el stream
        if (fence) { blocks.push({ t: "pre", text: fence.join("\n") }); fence = null; }
        else { flush(); list = null; fence = []; }
        continue;
      }
      if (fence) { fence.push(raw); continue; }
      const line = raw.trimEnd();
      const ul = line.match(/^\s*[-*•]\s+(.*)$/);
      const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ul || ol) {
        flush();
        const kind = ul ? "ul" : "ol";
        if (!list || list.t !== kind) { list = { t: kind, items: [] }; blocks.push(list); }
        list.items.push(parseInline((ul || ol)[1]));
        continue;
      }
      list = null;
      if (!line.trim()) { flush(); continue; }
      const heading = line.match(/^#{1,6}\s+(.*)$/);
      if (heading) { flush(); blocks.push({ t: "h", inline: parseInline(heading[1]) }); continue; }
      para.push(line);
    }
    if (fence) blocks.push({ t: "pre", text: fence.join("\n") });
    flush();
    return blocks;
  }

  // --- DOM (solo en el navegador) ---
  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) Object.assign(node, props);
    node.append(...children);
    return node;
  }

  function inlineNodes(items) {
    return items.map((it) => {
      switch (it.t) {
        case "strong": return el("strong", { textContent: it.v });
        case "em": return el("em", { textContent: it.v });
        case "code": return el("code", { textContent: it.v });
        case "link": {
          const a = el("a", { textContent: it.v });
          a.setAttribute("href", it.href);
          a.setAttribute("target", "_blank");
          a.setAttribute("rel", "noopener noreferrer");
          return a;
        }
        default: return document.createTextNode(it.v);
      }
    });
  }

  function render(markdown) {
    const frag = document.createDocumentFragment();
    for (const b of parse(markdown)) {
      if (b.t === "p") {
        const p = el("p");
        b.lines.forEach((line, i) => {
          if (i) p.append(document.createElement("br"));
          p.append(...inlineNodes(line));
        });
        frag.append(p);
      } else if (b.t === "ul" || b.t === "ol") {
        frag.append(el(b.t, null, ...b.items.map((item) => el("li", null, ...inlineNodes(item)))));
      } else if (b.t === "h") {
        frag.append(el("p", { className: "md-heading" }, el("strong", null, ...inlineNodes(b.inline))));
      } else if (b.t === "pre") {
        frag.append(el("pre", null, el("code", { textContent: b.text })));
      }
    }
    return frag;
  }

  const api = { parse, parseInline, safeUrl, render };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CVMarkdown = api;
})(typeof window !== "undefined" ? window : globalThis);
