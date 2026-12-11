import * as NodeAssert from "node:assert/strict";
import * as NodeTest from "node:test";

import {
  EVENT_NAMES,
  LABELS,
  pageOf,
  returningOf,
  sinceOf,
  spanOf,
  summaryOf,
  versionsOf,
} from "./page.mjs";

const NOW = Date.parse("2026-11-10T12:00:00Z");

NodeTest.test("names every event Lipflow can send in plain words, and no other", () => {
  NodeAssert.deepEqual(Object.keys(LABELS).sort(), [...EVENT_NAMES].sort());
});

NodeTest.test("offers its spans and falls back to thirty days", () => {
  NodeAssert.equal(spanOf("7"), 7);
  NodeAssert.equal(spanOf("8"), 30);
  NodeAssert.equal(spanOf(null), 30);
  NodeAssert.equal(sinceOf(7, NOW), "2026-11-04");
});

NodeTest.test(
  "keeps every day of the span, a quiet day as a zero, and adds up each event",
  () => {
    const summary = summaryOf(
      [
        { day: "2026-11-10", installs: 2 },
        { day: "2026-11-08", installs: 1 },
      ],
      [
        { day: "2026-11-10", event: "dictation.failed", times: 4, installs: 2 },
        { day: "2026-11-10", event: "dictation.completed", times: 9, installs: 1 },
        { day: "2026-11-08", event: "dictation.completed", times: 3, installs: 1 },
        { day: "2026-11-08", event: "app.error", times: 2, installs: 1 },
      ],
      7,
      NOW,
    );
    NodeAssert.equal(summary.days.length, 7);
    NodeAssert.deepEqual(summary.days.map((day) => [day.day, day.installs]).slice(0, 3), [
      ["2026-11-10", 2],
      ["2026-11-09", 0],
      ["2026-11-08", 1],
    ]);
    NodeAssert.equal(summary.busiest, 2);
    NodeAssert.equal(summary.activeDays, 2);
    NodeAssert.equal(summary.completed, 12);
    NodeAssert.equal(summary.failed, 4);
    NodeAssert.equal(summary.errors, 2);
    NodeAssert.deepEqual(summary.features[0], {
      event: "dictation.completed",
      times: 12,
      days: 2,
      most: 1,
    });
  },
);

NodeTest.test("draws the counts, and says so when there are none", () => {
  const html = pageOf({
    days: 14,
    installs: [{ day: "2026-11-10", installs: 1 }],
    events: [{ day: "2026-11-10", event: "dictation.started", times: 18, installs: 1 }],
    now: NOW,
  });
  NodeAssert.match(html, /<title>Lipflow usage<\/title>/);
  NodeAssert.match(html, /Dictation started/);
  NodeAssert.match(html, /aria-current="page">14 days/);
  NodeAssert.match(pageOf({ days: 7, installs: [], events: [], now: NOW }), /Nothing was counted/);
});

NodeTest.test(
  "counts installs per version, newest first, an install that updated under both",
  () => {
    NodeAssert.deepEqual(
      versionsOf([
        { version: "0.1.9", install: "a" },
        { version: "0.1.9", install: "a" },
        { version: "0.1.10", install: "a" },
        { version: "0.1.9", install: "b" },
        { version: "0.1.8", install: "c" },
      ]),
      [
        { version: "0.1.10", installs: 1 },
        { version: "0.1.9", installs: 2 },
        { version: "0.1.8", installs: 1 },
      ],
    );
  },
);

NodeTest.test(
  "shows dictations finished and failed, errors and versions, and says when launches ran out",
  () => {
    const html = pageOf({
      days: 7,
      installs: [{ day: "2026-11-10", installs: 1 }],
      events: [
        { day: "2026-11-10", event: "dictation.completed", times: 5, installs: 1 },
        { day: "2026-11-10", event: "dictation.failed", times: 2, installs: 1 },
        { day: "2026-11-10", event: "app.error", times: 3, installs: 1 },
      ],
      launches: { rows: [{ version: "0.1.10", install: "a" }], complete: false },
      now: NOW,
    });
    NodeAssert.match(html, /<b>5<\/b><span>dictations finished/);
    NodeAssert.match(html, /<b>2<\/b><span>dictations failed/);
    NodeAssert.match(html, /<b>3<\/b><span>errors/);
    NodeAssert.match(html, /<td>0\.1\.10<\/td><td class="n">1<\/td>/);
    NodeAssert.match(html, /From the first 1 launches/);
    NodeAssert.doesNotMatch(html, /"a"|>a</);
  },
);

NodeTest.test("lists failed dictations by why and errors by where, counting installs", () => {
  const html = pageOf({
    days: 7,
    installs: [{ day: "2026-11-10", installs: 2 }],
    events: [],
    failures: {
      reasons: [
        { install: "a", reason: "no_face" },
        { install: "b", reason: "no_face" },
        { install: "a", reason: "too_short" },
        { install: "a", reason: "brand_new_reason" },
      ],
      errors: [
        { install: "a", where: "camera", code: "denied" },
        { install: "a", where: "camera", code: "denied" },
        { install: "b", where: "paste", code: "blocked" },
      ],
    },
    now: NOW,
  });
  NodeAssert.match(html, /<td>No face in view<\/td><td class="n">2<\/td><td class="n">2<\/td>/);
  NodeAssert.match(html, /<td>Too short<\/td><td class="n">1<\/td>/);
  NodeAssert.match(html, /<td>brand_new_reason<\/td><td class="n">1<\/td>/);
  NodeAssert.match(html, /<td>Camera<\/td><td>denied<\/td><td class="n">2<\/td><td class="n">1<\/td>/);
  NodeAssert.match(html, /<td>Pasting<\/td><td>blocked<\/td><td class="n">1<\/td>/);
  NodeAssert.doesNotMatch(html, />b</);
  const none = pageOf({ days: 7, installs: [], events: [], now: NOW });
  NodeAssert.doesNotMatch(none, /<h2>Why dictations failed/);
  NodeAssert.doesNotMatch(none, /<h2>Errors by where/);
});

NodeTest.test("counts installs that come back, and those still opening it a week later", () => {
  const launch = (install, at) => ({ version: "0.1.10", install, at });
  const rows = [
    launch("a", "2026-11-01T09:00:00Z"),
    launch("a", "2026-11-01T18:00:00Z"),
    launch("a", "2026-11-09T09:00:00Z"),
    launch("b", "2026-11-02T09:00:00Z"),
    launch("b", "2026-11-05T09:00:00Z"),
    launch("c", "2026-11-03T09:00:00Z"),
    launch("d", "2026-11-08T09:00:00Z"),
    launch("d", "2026-11-10T09:00:00Z"),
  ];
  NodeAssert.deepEqual(returningOf(rows, NOW), {
    seen: 4,
    cameBack: 3,
    weekOld: 3,
    weekLater: 1,
  });
  const html = pageOf({
    days: 30,
    installs: [],
    events: [],
    launches: { rows, complete: true },
    now: NOW,
  });
  NodeAssert.match(html, /<b>4<\/b><span>installs opened Lipflow/);
  NodeAssert.match(html, /<b>3<\/b><span>opened it on two days or more/);
  NodeAssert.match(html, /<b>1 of 3<\/b><span>still opening it a week after/);
  const fresh = pageOf({
    days: 7,
    installs: [],
    events: [],
    launches: { rows: [launch("d", "2026-11-08T09:00:00Z")], complete: true },
    now: NOW,
  });
  NodeAssert.match(fresh, /no install's first day is a week old yet/);
  NodeAssert.doesNotMatch(
    pageOf({ days: 7, installs: [], events: [], now: NOW }),
    /<h2>Coming back/,
  );
});

NodeTest.test("escapes what the database hands it", () => {
  const html = pageOf({
    days: 7,
    installs: [{ day: "2026-11-10", installs: 1 }],
    events: [{ day: "2026-11-10", event: "<script>", times: 1, installs: 1 }],
    failures: {
      reasons: [{ install: "a", reason: "<b>" }],
      errors: [{ install: "a", where: "<i>", code: "<u>" }],
    },
    now: NOW,
  });
  NodeAssert.doesNotMatch(html, /<script>|<td><b>|<td><i>|<td><u>/);
  NodeAssert.match(html, /&lt;script&gt;/);
});
