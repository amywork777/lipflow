import * as NodeAssert from "node:assert/strict";
import * as NodeTest from "node:test";

import { databaseStore, missingSettings, READY_TTL_MS, recordOf, settingsOf } from "./store.mjs";

const SETTINGS = settingsOf({
  SUPABASE_URL: "https://abc.supabase.co/",
  SUPABASE_SERVICE_ROLE_KEY: "service",
});
const ROW = {
  id: "01970000-0000-7000-8000-000000000001",
  event: "dictation.failed",
  at: "2026-11-04T16:00:00.000Z",
  install: "0b7e4c5a-3c2d-4f6e-9a1b-2c3d4e5f6a7b",
  version: "1.2.0",
  platform: "darwin",
  arch: "arm64",
  mode: "mac-app",
  properties: { trigger: "hold", reason: "too_short" },
};

function recorder(answer = () => new Response(null, { status: 201 })) {
  const calls = [];
  const fetch = async (url, init) => {
    calls.push({ url, init, body: init?.body ? JSON.parse(init.body) : undefined });
    return answer(url, init);
  };
  return { calls, fetch };
}

NodeTest.test("a row keeps its id, its context, its properties and the country", () => {
  NodeAssert.deepEqual(recordOf(ROW, "DE"), {
    id: ROW.id,
    install: ROW.install,
    event: "dictation.failed",
    at: ROW.at,
    version: "1.2.0",
    platform: "darwin",
    arch: "arm64",
    mode: "mac-app",
    country: "DE",
    properties: { trigger: "hold", reason: "too_short" },
  });
});

NodeTest.test("inserts once per event id, and deletes every row of an install", async () => {
  const { calls, fetch } = recorder();
  const store = databaseStore(SETTINGS, { fetch });
  await store.insert([ROW], { country: "US" });
  await store.forget(ROW.install);
  NodeAssert.equal(calls[0].url, "https://abc.supabase.co/rest/v1/usage_events?on_conflict=id");
  NodeAssert.equal(calls[0].init.method, "POST");
  NodeAssert.match(calls[0].init.headers.prefer, /resolution=ignore-duplicates/);
  NodeAssert.equal(calls[0].init.headers.authorization, "Bearer service");
  NodeAssert.equal(calls[0].body[0].country, "US");
  NodeAssert.equal(
    calls[1].url,
    `https://abc.supabase.co/rest/v1/usage_events?install=eq.${ROW.install}`,
  );
  NodeAssert.equal(calls[1].init.method, "DELETE");
});

NodeTest.test("a database that refuses is a failure named by its status", async () => {
  const { fetch } = recorder(() => new Response(null, { status: 401 }));
  await NodeAssert.rejects(databaseStore(SETTINGS, { fetch }).insert([ROW]), {
    code: "database_401",
  });
});

NodeTest.test("health asks the table at most once a minute", async () => {
  let at = 0;
  const { calls, fetch } = recorder(() => new Response(null, { status: 404 }));
  const store = databaseStore(SETTINGS, { fetch, now: () => at });
  await NodeAssert.rejects(store.ready(), { code: "database_404" });
  await NodeAssert.rejects(store.ready());
  NodeAssert.equal(calls.length, 1);
  at += READY_TTL_MS;
  await NodeAssert.rejects(store.ready());
  NodeAssert.equal(calls.length, 2);
});

NodeTest.test("names the settings a host lacks", () => {
  NodeAssert.deepEqual(missingSettings({ SUPABASE_URL: "http://plain.example" }), [
    "SUPABASE_URL",
    "SUPABASE_SERVICE_ROLE_KEY",
  ]);
});

NodeTest.test(
  "reads the two daily views, lists failed dictations and errors and pages through launches, nothing else",
  async () => {
    const launch = { version: "1.2.0", install: "a" };
    const { calls, fetch } = recorder((url) => {
      if (url.includes("event=eq.dictation.failed")) {
        return Response.json([{ install: "a", reason: "no_face" }]);
      }
      if (url.includes("event=eq.app.error")) {
        return Response.json([{ install: "a", where: "camera", code: "denied" }]);
      }
      if (url.includes("offset=0"))
        return Response.json(Array.from({ length: 1000 }, () => launch));
      if (url.includes("offset=1000")) return Response.json([launch]);
      return Response.json(url.includes("installs") ? [{ day: "2026-11-10", installs: 1 }] : []);
    });
    const numbers = await databaseStore(SETTINGS, { fetch }).numbers("2026-11-04");
    const rest = "https://abc.supabase.co/rest/v1/";
    NodeAssert.deepEqual(calls.map((call) => call.url).sort(), [
      `${rest}usage_daily_events?day=gte.2026-11-04&order=day.desc,times.desc`,
      `${rest}usage_daily_installs?day=gte.2026-11-04&order=day.desc`,
      `${rest}usage_events?select=install,reason:properties->>reason&event=eq.dictation.failed&at=gte.2026-11-04&order=id&limit=1000`,
      `${rest}usage_events?select=install,where:properties->>where,code:properties->>code&event=eq.app.error&at=gte.2026-11-04&order=id&limit=1000`,
      `${rest}usage_events?select=version,install,at&event=eq.app.launched&at=gte.2026-11-04&order=id&limit=1000&offset=0`,
      `${rest}usage_events?select=version,install,at&event=eq.app.launched&at=gte.2026-11-04&order=id&limit=1000&offset=1000`,
    ]);
    NodeAssert.deepEqual(numbers.installs, [{ day: "2026-11-10", installs: 1 }]);
    NodeAssert.deepEqual(numbers.failures, {
      reasons: [{ install: "a", reason: "no_face" }],
      errors: [{ install: "a", where: "camera", code: "denied" }],
    });
    NodeAssert.equal(numbers.launches.rows.length, 1001);
    NodeAssert.equal(numbers.launches.complete, true);
  },
);
