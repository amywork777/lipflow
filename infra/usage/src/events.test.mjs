import * as NodeAssert from "node:assert/strict";
import * as NodeFS from "node:fs";
import * as NodeTest from "node:test";

import { EVENTS, Invalid, PROPERTIES, rowsOf } from "./events.mjs";
import { batchOf } from "./fixtures.mjs";

const INSTALL = "0b7e4c5a-3c2d-4f6e-9a1b-2c3d4e5f6a7b";
const ID = "01970000-0000-7000-8000-000000000001";
const eventOf = (extra = {}) => ({
  id: ID,
  event: "dictation.completed",
  at: "2026-11-04T16:00:00.000Z",
  properties: { trigger: "hold", durationMs: 2400, words: 12, cleanup: "apple", output: "pasted" },
  ...extra,
});

NodeTest.test("a batch becomes one row per event, with the batch's context", () => {
  NodeAssert.deepEqual(rowsOf(batchOf([eventOf()])), [
    {
      id: ID,
      event: "dictation.completed",
      at: "2026-11-04T16:00:00.000Z",
      install: INSTALL,
      version: "1.2.0",
      platform: "darwin",
      arch: "arm64",
      mode: "mac-app",
      properties: { trigger: "hold", durationMs: 2400, words: 12, cleanup: "apple", output: "pasted" },
    },
  ]);
});

NodeTest.test("refuses what is outside the contract", () => {
  const refused = [
    batchOf([eventOf({ event: "dictation.text" })]),
    batchOf([eventOf({ event: "usage.turned_on", properties: {} })]),
    batchOf([eventOf({ properties: { output: "/Users/someone/notes.txt" } })]),
    batchOf([eventOf({ properties: { output: "C:\\notes\\draft.txt" } })]),
    batchOf([eventOf({ properties: { cleanup: "hello there\nhow are you" } })]),
    batchOf([eventOf({ properties: { words: { a: 1 } } })]),
    batchOf([eventOf({ properties: { "bad key": 1 } })]),
    batchOf([eventOf({ properties: { words: Number.POSITIVE_INFINITY } })]),
    batchOf([eventOf(), eventOf()]),
    batchOf([eventOf({ extra: 1 })]),
    batchOf([eventOf({ at: "yesterday" })]),
    batchOf([eventOf()], { install: "not-an-id" }),
    batchOf([eventOf()], { schema: 2 }),
    batchOf([eventOf()], { name: "someone" }),
    batchOf([]),
  ];
  for (const batch of refused) NodeAssert.throws(() => rowsOf(batch), Invalid);
});

// The "What is sent" section of this receiver's README.md: one line per event, its properties after it.
const listedInReadme = () => {
  const readme = NodeFS.readFileSync(new URL("../README.md", import.meta.url), "utf8");
  const section = readme.split("## What is sent")[1]?.split(/\n## /u)[0] ?? "";
  const listed = {};
  for (const line of section.split("\n")) {
    const found = /^- `([a-z]+(?:\.[a-z_]+)+)`(.*)$/u.exec(line);
    if (found) listed[found[1]] = [...found[2].matchAll(/`([A-Za-z]+)`/gu)].map((name) => name[1]);
  }
  return listed;
};

NodeTest.test("knows exactly the events README.md lists, each with the properties it lists", () => {
  const listed = listedInReadme();
  NodeAssert.deepEqual([...EVENTS].toSorted(), Object.keys(listed).toSorted());
  for (const [event, names] of Object.entries(listed)) {
    NodeAssert.deepEqual(names.toSorted(), PROPERTIES[event].toSorted(), event);
  }
});

NodeTest.test("refuses a short word under a name the event does not carry", () => {
  const refused = [
    { text: "send the report by friday" },
    { transcript: "hello" },
    { file_name: "notes-draft-v2.txt" },
    { window: "Mail" },
    { reason: "no_face" }, // real, but another event's
  ];
  for (const properties of refused) {
    NodeAssert.throws(() => rowsOf(batchOf([eventOf({ properties })])), Invalid);
  }
  NodeAssert.throws(
    () => rowsOf(batchOf([eventOf({ event: "app.launched", properties: { trigger: "hold" } })])),
    Invalid,
  );
});

NodeTest.test("takes every event with what it may carry", () => {
  const events = [
    { event: "app.launched" },
    { event: "app.updated", properties: { from: "1.1.0", to: "1.2.0" } },
    { event: "dictation.started", properties: { trigger: "handsfree" } },
    { event: "dictation.cancelled", properties: { trigger: "hold" } },
    { event: "dictation.failed", properties: { trigger: "hold", reason: "no_lip_movement" } },
    { event: "app.error", properties: { where: "camera", code: "denied" } },
  ].map((event, index) => ({
    id: `01970000-0000-7000-8000-00000000000${index}`,
    at: "2026-11-04T16:00:00Z",
    ...event,
  }));
  NodeAssert.equal(rowsOf(batchOf(events)).length, events.length);
});
