/**
 * Checks what the Lipflow Mac app sends and turns it into rows, refusing anything outside the contract:
 * an event not in `EVENTS` or a property not in `PROPERTIES` (both held by tests), a value that is
 * not a number, boolean or short word, or a misshapen batch. A short word could be a file name or a
 * line of dictated text, so each value must come under a name kept here.
 */

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
// A word, a version id, a few words of a fixed vocabulary: never a path, a line break or a sentence.
const WORD = /^[A-Za-z0-9_.+:@,()[\]/ -]{0,80}$/;
const PATHLIKE = /^[/~]|\\|^[A-Za-z]:|\/\//;
const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/;
const MAX_EVENTS = 100;
const MAX_PROPERTIES = 40;
export const MAX_BYTES = 256 * 1024;

/** Every event Lipflow can send, as README.md lists them, and the only properties each may carry. */
export const PROPERTIES = {
  // One per launch of the app: installs, coming back and versions in use are counted from it.
  "app.launched": [],
  "app.updated": ["from", "to"],
  // `trigger`: "hold" or "handsfree".
  "dictation.started": ["trigger"],
  // `words` is how many words were read, never the words. `cleanup`: "apple", "claude" or "rules".
  // `output`: "pasted" or "copied".
  "dictation.completed": [
    "trigger",
    "durationMs",
    "frames",
    "words",
    "cleanup",
    "output",
    "latencyMs",
  ],
  "dictation.cancelled": ["trigger"],
  // `reason`: one word, such as no_face, no_lip_movement, too_short, nothing_read or model_error.
  "dictation.failed": ["trigger", "reason"],
  // `where`: camera, models, paste, hotkey, cleanup or permissions. `code`: one short word.
  "app.error": ["where", "code"],
};

export const EVENTS = new Set(Object.keys(PROPERTIES));

/** A batch outside the contract: its message names a field's path or a rule, never the value that broke it. */
export class Invalid extends Error {}

export const isUuid = (value) => typeof value === "string" && UUID.test(value);

const word = (value, at) => {
  if (typeof value !== "string" || !WORD.test(value) || PATHLIKE.test(value)) {
    throw new Invalid(`${at} is not a word`);
  }
  return value;
};

function propertiesOf(properties, allowed, at) {
  if (properties === undefined) return {};
  if (properties === null || typeof properties !== "object" || Array.isArray(properties)) {
    throw new Invalid(`${at} is not an object`);
  }
  const entries = Object.entries(properties);
  if (entries.length > MAX_PROPERTIES) throw new Invalid(`${at} has too many properties`);
  const out = {};
  for (const [key, value] of entries) {
    // Named by the rule, not the key: a refused key is the sender's own text.
    if (!allowed.includes(key)) throw new Invalid(`${at} has a property this event does not carry`);
    if (value === null || typeof value === "boolean") out[key] = value;
    else if (typeof value === "number") {
      if (!Number.isFinite(value)) throw new Invalid(`${at}.${key} is not a number`);
      out[key] = value;
    } else out[key] = word(value, `${at}.${key}`);
  }
  return out;
}

const BATCH_KEYS = new Set(["schema", "install", "version", "platform", "arch", "mode", "events"]);
const EVENT_KEYS = new Set(["id", "event", "at", "properties"]);

/**
 * A batch as rows: one per event, each with the batch's context beside its own properties.
 * @returns {Array<{ id: string, event: string, at: string, install: string, version: string,
 *   platform: string, arch: string, mode: string, properties: Record<string, unknown> }>}
 */
export function rowsOf(batch) {
  if (batch === null || typeof batch !== "object" || Array.isArray(batch)) {
    throw new Invalid("the batch is not an object");
  }
  for (const key of Object.keys(batch)) {
    if (!BATCH_KEYS.has(key)) throw new Invalid(`unknown field ${key}`);
  }
  if (batch.schema !== 1) throw new Invalid("schema is not 1");
  if (!isUuid(batch.install)) throw new Invalid("install is not an id");
  const context = {
    install: batch.install.toLowerCase(),
    version: word(batch.version, "version"),
    platform: word(batch.platform, "platform"),
    arch: word(batch.arch, "arch"),
    mode: word(batch.mode, "mode"),
  };
  if (!Array.isArray(batch.events) || batch.events.length === 0) {
    throw new Invalid("events is not a list of events");
  }
  if (batch.events.length > MAX_EVENTS) throw new Invalid("events has too many events");
  const seen = new Set();
  return batch.events.map((event, index) => {
    const at = `events[${index}]`;
    if (event === null || typeof event !== "object" || Array.isArray(event)) {
      throw new Invalid(`${at} is not an object`);
    }
    for (const key of Object.keys(event)) {
      if (!EVENT_KEYS.has(key)) throw new Invalid(`${at} has unknown field ${key}`);
    }
    if (!isUuid(event.id)) throw new Invalid(`${at}.id is not an id`);
    if (seen.has(event.id.toLowerCase())) throw new Invalid(`${at}.id is sent twice`);
    seen.add(event.id.toLowerCase());
    if (!EVENTS.has(event.event)) throw new Invalid(`${at}.event is not one of Lipflow's events`);
    if (typeof event.at !== "string" || !ISO.test(event.at) || Number.isNaN(Date.parse(event.at))) {
      throw new Invalid(`${at}.at is not a time`);
    }
    return {
      id: event.id.toLowerCase(),
      event: event.event,
      at: event.at,
      ...context,
      properties: propertiesOf(event.properties, PROPERTIES[event.event], `${at}.properties`),
    };
  });
}
