// Pruebas de util.js con node (sin dependencias): `node tests/web/util.test.js`.
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const u = require(path.join(__dirname, "..", "..", "app", "static", "util.js"));

let count = 0;
const test = (name, fn) => { fn(); count += 1; console.log(`ok - ${name}`); };

test("clip respeta el máximo y marca el recorte", () => {
  assert.equal(u.clip("hola"), "hola");
  const long = "a".repeat(9000);
  const out = u.clip(long);
  assert.equal(out.length, 8000);
  assert.ok(out.endsWith("…"));
  assert.equal(u.clip("x".repeat(8000)).length, 8000);
});

test("clip no parte un par sustituto", () => {
  const out = u.clip("😀".repeat(5000)); // 10000 unidades UTF-16
  assert.ok(out.length <= 8000);
  const body = out.slice(0, -1);
  assert.ok(!/[\ud800-\udbff]$/.test(body));
});

test("historial: máximo 50 items y 8000 caracteres por texto", () => {
  const msgs = [];
  for (let i = 0; i < 80; i++) {
    msgs.push({ role: i % 2 ? "assistant" : "user", text: i % 2 ? "r".repeat(12000) : `p${i}` });
  }
  const items = u.buildHistoryInput(msgs);
  assert.ok(items.length <= 50);
  assert.equal(items[0].role, "user"); // no empieza con una respuesta suelta
  assert.ok(items.every((it) => it.content.length <= 8000 && it.type === "message"));
  assert.equal(items[items.length - 1].content, "r".repeat(7999) + "…");
});

test("historial conserva los turnos recientes y omite textos vacíos", () => {
  const items = u.buildHistoryInput([
    { role: "user", text: "uno" },
    { role: "assistant", text: "" },
    { role: "user", text: "dos" },
  ]);
  assert.deepEqual(items.map((i) => i.content), ["uno", "dos"]);
});

test("validState acepta un estado correcto", () => {
  const ok = {
    conversations: [{ id: "a", title: "t", previousResponseId: null, messages: [{ role: "user", text: "x" }] }],
    activeId: "a",
  };
  assert.deepEqual(u.validState(ok), ok);
  assert.deepEqual(u.validState({ conversations: [], activeId: null }), { conversations: [], activeId: null });
});

test("validState rechaza formas inválidas", () => {
  const conv = (over) => ({ id: "a", title: "t", previousResponseId: null, messages: [], ...over });
  const bad = [
    null, 5, "x", {}, { conversations: {} }, { conversations: [], activeId: 3 },
    { conversations: [null], activeId: null },
    { conversations: [conv({ id: 7 })], activeId: null },
    { conversations: [conv({ title: {} })], activeId: null },
    { conversations: [conv({ messages: "no" })], activeId: null },
    { conversations: [conv({ messages: [{ role: "system", text: "x" }] })], activeId: null },
    { conversations: [conv({ messages: [{ role: "user", text: 5 }] })], activeId: null },
    { conversations: [conv({ messages: [{ role: "user", text: "x", note: 1 }] })], activeId: null },
    { conversations: [conv({ previousResponseId: 4 })], activeId: null },
  ];
  for (const b of bad) assert.equal(u.validState(b), null, JSON.stringify(b));
});

console.log(`${count} pruebas`);
