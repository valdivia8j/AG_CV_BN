// Pruebas de md.js con node (sin dependencias): `node tests/web/md.test.js`.
// Lo invoca tests/api/test_web.py cuando hay node; si no, ver el checklist manual del reporte T24.
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const md = require(path.join(__dirname, "..", "..", "app", "static", "md.js"));

let count = 0;
const test = (name, fn) => { fn(); count += 1; console.log(`ok - ${name}`); };

test("texto plano, negrita, cursiva y código", () => {
  const [p] = md.parse("Hola **mundo**, *qué* tal `x=1`");
  assert.equal(p.t, "p");
  assert.deepEqual(p.lines[0].map((n) => n.t), ["text", "strong", "text", "em", "text", "code"]);
  assert.equal(p.lines[0][1].v, "mundo");
  assert.equal(p.lines[0][5].v, "x=1");
});

test("el HTML del modelo queda como texto literal", () => {
  const payload = "<img src=x onerror=alert(1)> <script>alert(2)</script>";
  const [p] = md.parse(payload);
  assert.deepEqual(p.lines[0], [{ t: "text", v: payload }]);
});

test("solo se enlazan http(s) y mailto", () => {
  const ok = md.parseInline("[a](https://ejemplo.com/x?y=1) y [m](mailto:a@b.co)");
  assert.deepEqual(ok.filter((n) => n.t === "link").map((n) => n.href), [
    "https://ejemplo.com/x?y=1",
    "mailto:a@b.co",
  ]);
  for (const bad of ["javascript:alert(1)", "data:text/html,x", "vbscript:x", "//evil.com", "ftp://x.y"]) {
    const nodes = md.parseInline(`[clic](${bad})`);
    assert.ok(nodes.every((n) => n.t === "text"), bad);
    assert.equal(nodes.map((n) => n.v).join(""), `[clic](${bad})`);
  }
  assert.equal(md.safeUrl("JAVASCRIPT:alert(1)"), false);
  assert.equal(md.safeUrl('https://a.com/"onmouseover="x'), false);
});

test("URL suelta y correo se enlazan sin puntuación final", () => {
  const nodes = md.parseInline("Escríbeme a contacto@example.com. Mira https://ejemplo.com/a, ok.");
  const links = nodes.filter((n) => n.t === "link");
  assert.deepEqual(links.map((n) => n.href), ["mailto:contacto@example.com", "https://ejemplo.com/a"]);
});

test("listas, encabezados y párrafos", () => {
  const blocks = md.parse("# Título\n\n- uno\n- dos\n\n1. a\n2. b\n\nlínea 1\nlínea 2");
  assert.deepEqual(blocks.map((b) => b.t), ["h", "ul", "ol", "p"]);
  assert.equal(blocks[1].items.length, 2);
  assert.equal(blocks[3].lines.length, 2);
});

test("bloque de código, incluso abierto durante el streaming", () => {
  assert.deepEqual(md.parse("```\n<b>x</b>\n```")[0], { t: "pre", text: "<b>x</b>" });
  assert.deepEqual(md.parse("antes\n```\nsin cerrar")[1], { t: "pre", text: "sin cerrar" });
});

test("marcas sin cerrar (stream parcial) no rompen ni pierden texto", () => {
  const joined = (s) => md.parseInline(s).map((n) => n.v).join("");
  for (const s of ["**negrita sin cerrar", "`código", "[enlace](https://a", "*a", "2 * 3 * 4"]) {
    assert.equal(joined(s), s);
  }
});

test("entradas hostiles no hacen explotar el costo del parser", () => {
  const hostile = [
    "[".repeat(50000),
    "[a".repeat(25000),
    "[a](".repeat(10000),
    "**".repeat(25000),
    "`".repeat(50000),
    "*a ".repeat(15000),
    "https://".repeat(6000),
    "a.".repeat(25000),
    `[${"x".repeat(50000)}`,
    "[a]".repeat(15000),
  ];
  for (const text of hostile) {
    const t0 = process.hrtime.bigint();
    md.parse(text);
    const ms = Number(process.hrtime.bigint() - t0) / 1e6;
    assert.ok(ms < 100, `${text.slice(0, 12)}… tardó ${ms.toFixed(1)} ms`);
  }
});

test("texto largo: solo los primeros 20000 caracteres pasan por el parser", () => {
  const blocks = md.parse(`**dentro**

${"x".repeat(25000)}
**fuera** y [l](https://e.com)`);
  const nodes = blocks.flatMap((b) => (b.lines ? b.lines.flat() : []));
  assert.equal(nodes.filter((n) => n.t === "strong").length, 1); // solo el del inicio
  assert.ok(nodes.every((n) => n.t !== "link"));
  const tail = blocks[blocks.length - 1];
  assert.equal(tail.lines[0][0].v, "**fuera** y [l](https://e.com)");
});

test("etiquetas de enlace demasiado largas no se enlazan", () => {
  const nodes = md.parseInline(`[${"a".repeat(500)}](https://e.com)`);
  // la etiqueta larga queda como texto; solo la URL suelta se enlaza, con su propio texto
  assert.ok(nodes.every((n) => n.t !== "link" || n.v === "https://e.com"));
});

// DOM mínimo para verificar que render() solo crea elementos de una lista blanca y nunca HTML.
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this._text = null; }
  append(...kids) { this.children.push(...kids); }
  setAttribute(k, v) { this.attrs[k] = v; }
  set textContent(v) { this._text = String(v); }
  get textContent() { return this._text; }
}
global.document = {
  createElement: (tag) => new Node(tag),
  createTextNode: (v) => ({ text: String(v) }),
  createDocumentFragment: () => new Node("#frag"),
};

test("render solo crea etiquetas permitidas y enlaces seguros", () => {
  const evil = "<script>x</script> [x](javascript:alert(1)) [ok](https://e.com) **b** `c`";
  const walk = (n, acc) => {
    if (n.tag) { acc.push(n); n.children.forEach((c) => walk(c, acc)); }
    return acc;
  };
  const nodes = walk(md.render(`# T\n- ${evil}\n\n${evil}\n\n\`\`\`\n${evil}\n\`\`\``), []);
  const allowed = new Set(["#frag", "p", "strong", "em", "code", "a", "ul", "ol", "li", "br", "pre"]);
  for (const n of nodes) assert.ok(allowed.has(n.tag), n.tag);
  for (const a of nodes.filter((n) => n.tag === "a")) {
    assert.equal(a.attrs.href, "https://e.com");
    assert.equal(a.attrs.rel, "noopener noreferrer");
    assert.equal(a.attrs.target, "_blank");
  }
});

console.log(`${count} pruebas`);
