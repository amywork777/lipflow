/**
 * Lipflow's usage receiver, a fetch handler over a `store` so no Lipflow build carries its key: POST
 * /v1/events and /v1/forget (204, or 429 past the limit), GET /v1/health (200, or 503 naming what is
 * missing) and GET / (the numbers page, HTTP Basic `NUMBERS_PASSWORD`). It keeps no IP address and
 * adds only the country the host places the request in.
 */
import * as NodeCrypto from "node:crypto";

import { Invalid, isUuid, MAX_BYTES, rowsOf } from "./events.mjs";
import { pageOf, sinceOf, spanOf } from "./page.mjs";

// The page's own headers: never kept by a cache, never indexed, never framed.
const PAGE_HEADERS = {
  "cache-control": "no-store",
  "x-robots-tag": "noindex, nofollow",
  "x-frame-options": "DENY",
  "referrer-policy": "no-referrer",
};
const page = (status, body, headers = {}) =>
  new Response(body, {
    status,
    headers: { "content-type": "text/html; charset=utf-8", ...PAGE_HEADERS, ...headers },
  });
const ASK = { "www-authenticate": 'Basic realm="Lipflow usage", charset="UTF-8"' };
const digest = (text) => NodeCrypto.createHash("sha256").update(text).digest();

/** The password a Basic `authorization` header carries (any user name), or null when it carries none. */
export function passwordOf(header) {
  const match = /^Basic\s+([A-Za-z0-9+/=]+)\s*$/i.exec(header ?? "");
  if (!match) return null;
  const decoded = Buffer.from(match[1], "base64").toString("utf8");
  const at = decoded.indexOf(":");
  return at < 0 ? null : decoded.slice(at + 1);
}

/** Whether `given` is `password`, compared in constant time. An empty password matches nothing. */
export const passwordMatches = (given, password) =>
  Boolean(password) &&
  typeof given === "string" &&
  NodeCrypto.timingSafeEqual(digest(given), digest(password));

const COUNTRY = /^[A-Z]{2}$/; // ISO 3166-1 alpha-2, as the host gives it; anything else is no country
const JSON_TYPE = /^application\/json\s*(?:;|$)/i;

// No CORS headers, so no page can read a reply, and every POST a browser sends is refused below.
const reply = (status, body) =>
  new Response(body === undefined ? null : JSON.stringify(body), {
    status,
    headers: {
      "cache-control": "no-store",
      ...(body === undefined ? {} : { "content-type": "application/json" }),
    },
  });

// An error by its code or its name only: a service's message can quote what it was sent, an install id among
// them, and the host's logs keep each line beside the caller's IP address.
const codeOf = (error) =>
  (typeof error?.code === "string" && error.code) ||
  (typeof error?.name === "string" && error.name) ||
  "error";

// A refused request is logged with a reason and nothing it carried: an `Invalid` message names a field's
// path or a rule, and only an unknown field's own key, kept when it is a plain name.
const PLAIN_NAME = /^[a-z][a-z_]{0,31}$/;
const KEPT_MESSAGE = /^[A-Za-z0-9_.,:'[\] -]{1,200}$/;
export function reasonOf(message) {
  const reason = String(message).replace(/\bunknown field (.*)$/s, (_, key) =>
    PLAIN_NAME.test(key) ? `unknown field ${key}` : "unknown field",
  );
  return KEPT_MESSAGE.test(reason) ? reason : "invalid";
}
const ENDPOINTS = new Set(["/v1/events", "/v1/forget"]);
const refuse = (status, path, reason) => {
  console.warn(`usage ${ENDPOINTS.has(path) ? path : "request"} refused ${status}: ${reason}`);
  return reply(status, { error: reason });
};

async function json(request) {
  const text = await request.text();
  if (new TextEncoder().encode(text).length > MAX_BYTES)
    throw new Invalid("the batch is too large");
  try {
    return JSON.parse(text);
  } catch {
    throw new Invalid("the body is not JSON");
  }
}

/** @typedef {{ take(key: string): { ok: boolean, retryAfter?: number } }} Limiter */

/**
 * @typedef {{ insert(rows: object[], context: { country: string | null }): Promise<void>,
 *   forget(id: string): Promise<void>, ready(): Promise<void> }} Store
 */

/**
 * @typedef {{ missing?: string[], country?: string | null, limiter?: Limiter, eventsLimiter?: Limiter,
 *   client?: string | null, password?: string, passwordLimiter?: Limiter, now?: number }} Options
 */

/**
 * `client` is the address the host gives; every limiter keys by it (`limiter` by install id too).
 * @param {Request} request
 * @param {Store} store
 * @param {Options} [options]
 */
export async function handle(
  request,
  store,
  {
    missing = [],
    country,
    limiter,
    eventsLimiter,
    client,
    password = "",
    passwordLimiter,
    now = Date.now(),
  } = {},
) {
  const path = new URL(request.url).pathname.replace(/\/+$/, "");
  // Past a limit, a refusal and the seconds to wait. Nothing the request carried is read or kept.
  const limited = (by, key) => {
    const taken = by.take(key);
    if (taken.ok) return null;
    const refused = refuse(429, path, "too many requests");
    refused.headers.set("retry-after", String(taken.retryAfter));
    return refused;
  };
  try {
    // The numbers page. A browser asks first with no password, so only a wrong one counts against the limit.
    if (path === "" && request.method === "GET") {
      if (!password) return page(503, "<p>The numbers page has no password set yet.</p>");
      const given = passwordOf(request.headers.get("authorization"));
      if (!passwordMatches(given, password)) {
        if (
          given !== null &&
          passwordLimiter &&
          client &&
          !passwordLimiter.take(`page ${client}`).ok
        ) {
          console.warn("usage page refused 429: too many wrong passwords");
          return page(429, "<p>Too many wrong passwords. Try again in a few minutes.</p>", {
            "retry-after": "600",
          });
        }
        return page(401, "<p>This page needs its password.</p>", ASK);
      }
      const days = spanOf(new URL(request.url).searchParams.get("days"));
      const numbers = await store.numbers(sinceOf(days, now));
      return page(200, pageOf({ days, ...numbers, now }));
    }
    if (path === "/v1/health" && request.method === "GET") {
      if (missing.length) return reply(503, { ok: false, missing });
      try {
        await store.ready();
      } catch (error) {
        return reply(503, { ok: false, error: codeOf(error) });
      }
      return reply(200, { ok: true });
    }
    // No browser posts here: the Lipflow app sends no Origin header, while a browser sends one with every POST.
    if (request.method === "POST") {
      if (request.headers.has("origin")) return refuse(403, path, "not from a browser");
      if (!JSON_TYPE.test(request.headers.get("content-type") ?? "")) {
        return refuse(415, path, "the body must be application/json");
      }
    }
    // Anyone can post a batch and each one adds rows, so an address may send only so many a minute.
    if (path === "/v1/events" && request.method === "POST") {
      if (eventsLimiter && client) {
        const refused = limited(eventsLimiter, `address ${client}`);
        if (refused) return refused;
      }
      const rows = rowsOf(await json(request));
      await store.insert(rows, { country: COUNTRY.test(country ?? "") ? country : null });
      return reply(204);
    }
    // The id rides in the body, never the path: the host's request logs keep each path beside the
    // caller's IP address. Each deletion spends the personal key, so a caller may ask only so often.
    if (path === "/v1/forget" && request.method === "POST") {
      if (limiter && client) {
        const refused = limited(limiter, `address ${client}`);
        if (refused) return refused;
      }
      const { install } = (await json(request)) ?? {};
      if (!isUuid(install)) return refuse(400, path, "not an install id");
      if (limiter) {
        const refused = limited(limiter, `install ${install.toLowerCase()}`);
        if (refused) return refused;
      }
      await store.forget(install.toLowerCase());
      return reply(204);
    }
    return reply(404, { error: "not found" });
  } catch (error) {
    if (error instanceof Invalid) return refuse(400, path, reasonOf(error.message));
    console.error("usage request failed:", codeOf(error));
    return reply(500, { error: "internal error" });
  }
}
