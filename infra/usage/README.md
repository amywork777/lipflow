# Usage receiver

Lipflow's anonymous usage counts go here and nowhere else. It is a Vercel project of its own,
`lipflow-usage`, with Root Directory `infra/usage`. It is a single function, with no npm
dependencies and no build. It keeps the counts in a database of Lipflow's own, not in an
analytics service. That database is a Supabase project's Postgres, reached through its REST API
(`src/store.mjs`). Every batch is checked against the contract in [`src/events.mjs`](src/events.mjs)
before anything is kept. Lipflow's builds name only this receiver's address. Only the receiver
holds the database key.

- `POST /v1/events`: one batch, schema 1, sent by the Mac app:
  `{schema, install, version, platform, arch, mode, events: [{id, event, at, properties}]}`
  → `204` once the rows are kept. `install` is the install's random id. `platform` is `darwin`,
  `arch` is `arm64` or `x86_64`, and `mode` is `mac-app`. Each `event` must be one of the list
  below (a test holds the two together). Each property must be one that event carries
  (`PROPERTIES` in `src/events.mjs`). Its value must be a number, a boolean or a short word. A
  path, a line break or anything longer is refused. Anything outside the contract is `400` and
  keeps nothing. Each event is one row of `usage_events` (schema.sql), keyed by its own id, so a
  batch sent again adds nothing. Beside the batch's context it keeps the country Vercel places the
  request in (`x-vercel-ip-country`), never the address. Each instance allows 120 batches a minute
  per client address (`EVENTS_LIMIT` in `src/limit.mjs`). The app should send at most one batch a
  second, so that is twice what one Mac can send. Past that it answers `429` with `Retry-After`
  and keeps nothing, and the app keeps the batch and tries again later.
- `POST /v1/forget`: `{install}` → `204` once every row under that id is deleted. The app calls
  this when usage data is turned off, and keeps asking until it gets a `2xx`. Each instance allows
  5 calls per 10 minutes per client address and per install id (`src/limit.mjs`). Past that it
  answers `429` with `Retry-After`.
- `GET /` (the site's root, `?days=7`, `14`, `30` or `90`): the numbers page. It shows installs
  per day, how often each event happened, dictations finished and failed, why dictations failed,
  errors by where, how many installs came back, and how many installs opened each version. That
  last one shows whether updates reach people. Installs, coming back and versions are counted from
  `app.launched`. The page counts install ids and never shows one. It shows no other property and
  no country. The browser asks for its password (any user name). The password is the sensitive
  variable `NUMBERS_PASSWORD` on the Vercel project. Without it the page answers `503`. Each
  instance allows 10 wrong passwords per address every 10 minutes (`PASSWORD_LIMIT` in
  `src/limit.mjs`).
- `GET /v1/health`: → `200`, or `503` naming a missing setting, or the database's status when the
  table does not answer to the key.

A `POST` with an `Origin` header (any browser) is refused. The receiver keeps no IP address.

## What is sent

Each event, and the only properties it may carry:

- `app.launched`: nothing. One per launch of the app.
- `app.updated`: `from`, `to` (the versions).
- `dictation.started`: `trigger` (hold or handsfree).
- `dictation.completed`: `trigger`, `durationMs`, `frames`, `words`, `cleanup`, `output`, `latencyMs`. Here words is how many words, not the words. Cleanup is apple, claude or rules. Output is pasted or copied.
- `dictation.cancelled`: `trigger`.
- `dictation.failed`: `trigger`, `reason` (one word, such as no_face, no_lip_movement, too_short, nothing_read or model_error).
- `app.error`: `where`, `code` (where is camera, models, paste, hotkey, cleanup or permissions; code is one short word).

Each batch also carries the install's random id, the app's version, the platform, the chip and
the mode. The receiver adds the country.

Never sent: the text you dictate, camera frames or images, file names, window titles, or your IP
address (the receiver does not keep it).

## Where it runs

https://lipflow-usage.vercel.app: the Vercel project `lipflow-usage` on Amy's personal Vercel,
over its own Supabase project `lipflow-usage`. Release builds (`native/scripts/release-mac.sh`)
send to it; the numbers page is its root, behind `NUMBERS_PASSWORD`. Redeploy with
`vercel deploy --prod` from here.

## Set it up

1. Create a Supabase project (suggested name `lipflow-usage`) and run [`schema.sql`](schema.sql)
   in its SQL editor. It makes the table, with row-level security on and no policy, so only the
   service role key reaches it. It also makes two views to read: `usage_daily_installs`
   (installs per day) and `usage_daily_events` (what happened each day, and for how many installs).
2. Create a Vercel project named `lipflow-usage` from this repository. Set Root Directory to
   `infra/usage` and framework to "Other". `vercel.json` turns off deploy-on-push, so it deploys
   only when asked.
3. Set `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` on the Vercel project. Deploy with
   `vercel deploy --prod` from `infra/usage`. Then check that `GET <url>/v1/health` answers
   `{"ok":true}`.
4. Set the numbers page's password. From `infra/usage` (it asks for the value, then the deploy
   makes it live):

   ```bash
   vercel env add NUMBERS_PASSWORD production --sensitive --force && vercel deploy --prod
   ```

5. Give the app the address. It gets it at build time, from `LIPFLOW_USAGE_URL` passed to
   `native/scripts/build-app.sh`. A build made without it sends nothing.

To see the numbers in a terminal instead, from a machine logged in to the Supabase CLI
(`supabase login`). It prints installs and event counts per day, and nothing else:

```bash
SUPABASE_PROJECT_REF=<ref> node infra/usage/numbers.mjs      # the last 14 days
SUPABASE_PROJECT_REF=<ref> node infra/usage/numbers.mjs 30
```

Run the tests:

```bash
node --test infra/usage/src/*.test.mjs
```
