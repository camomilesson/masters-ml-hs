# Dónde — classroom game

Two synchronized views: `/host` for your projected laptop screen and `/play?room=ABC234` for phones. The laptop runs the existing model live as an outbound worker. There is one prediction per round, not per player.

## Local rehearsal

From the repository root:

```sh
npm ci --prefix project/game
npm run dev --prefix project/game
```

Open <http://localhost:3000/host>. The ignored `.env.local` created during development contains the local rehearsal password `classroom-local`, plus separately generated session and worker secrets. If setting up a new checkout, copy `.env.example` to `.env.local` and generate your own values. For example, `python3 -c 'import secrets; print(secrets.token_hex(32))'` generates one secret; use different values for each setting. Never commit `.env.local`.

Create a room, then run in a second terminal:

```sh
project/.venv/bin/python -u project/scripts/game_worker.py --room ABC234
```

The worker reads `project/game/.env.local`, connects to localhost, loads StreetCLIP on an available accelerator, and shows Ready on the host screen. Pass `--device mps` to require the Mac GPU, or `--device cpu` as a slower fallback. Run outside a sandbox that blocks GPU access. `--url https://your-game.vercel.app` connects to the deployed game. Use `--env-file /path/to/worker.env` for a separate ignored worker configuration containing `WORKER_SECRET`; the laptop does not need Supabase credentials.

For two local players, use separate browser profiles/private sessions. A player identity belongs to that browser. Closing and reopening the same browser session can reconnect after joining closes, as long as its cookie is retained (up to six hours). Clearing cookies or switching browsers loses that identity.

Memory mode is local rehearsal only: rooms disappear if the server restarts, and it is explicitly refused on Vercel. The dev server listens on all interfaces; QR links use the address opened by the host. A `localhost` QR works only on the laptop, so use a reachable LAN address for actual phones during local rehearsal. The final public deployment removes that classroom-network dependency. Basemap tiles still require internet.

## Five-minute flow

1. Host creates a room; projector shows QR, code, joined names and model readiness.
2. Everyone enters a name before Start. Start is enabled once a human has joined and the live worker is ready; it closes joining.
3. Phones show the photo and zoomable Spain map. Students place a pin and submit once.
4. Host sees thinking/submitted statuses. The model shows loading, predicting, submitted or offline/unavailable.
5. Reveal shows truth and named pins, and sorts the list by geographic error. Missing submissions remain unranked at the bottom. Early reveal requires confirmation; late model results are discarded.
6. Next photo advances. After round three, the final ranking uses summed distance error. Players with missed rounds follow those who completed all rounds; completed counts remain visible.

The model is never supplied the true location. It downloads the same metadata-free round image that players see. No predictions are precomputed or read from saved evaluation predictions by the worker.

## Vercel + Supabase setup, after local review

1. Create a dedicated Supabase project and run `supabase/migrations/202612150001_game.sql` in its SQL editor. This creates one RLS-protected table with no anonymous/public access.
2. Create a Vercel project from this repository, with **Root Directory `project/game`** and the Next.js framework preset.
3. Configure server-only environment variables: `GAME_STORE=supabase`, `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, `HOST_PASSWORD`, `SESSION_SECRET` (at least 32 random characters) and `WORKER_SECRET`. Use new production secrets. No variable needs a `NEXT_PUBLIC_` prefix, and no secret belongs in browser code.
4. Deploy and put only `WORKER_SECRET` and optionally `GAME_URL` into a private laptop env file. Start the worker with that file and the room code displayed on the deployed host screen.
5. Test several phones and the projector on the classroom connection. Keep the laptop awake and powered. There is no tunnel or inbound laptop port in the hosted setup.

The browser polls the Vercel API every 1.2 seconds; the worker polls for jobs about once per second and sends a heartbeat every five seconds. Supabase persists state, and conditional version updates prevent concurrent guesses from overwriting one another. We use polling here for a small, short session; no Supabase browser SDK or public database policy is required. Switching to database push notifications later would not change the game rules.

Keep the host password and worker secret private. Host authentication uses a signed HTTP-only cookie; player identity uses a separate signed room cookie. Session cookies use Secure in production and SameSite=Lax. The host can control games, while players can only submit their own current-round guess. Only safe snapshots leave the API: other guesses, actual coordinates, source IDs and model coordinates remain hidden until Reveal. Worker authentication and leased round jobs are separate from player access.

## Photos and maps

The three rehearsal photos are sampled deterministically from the already-used development validation set (seed 20261215), without selecting for model error. This game does not create a new performance benchmark. `gallery.server.json` retains source IDs and truth server-side; only opaque photo keys and pixel-identical, metadata-free PNGs are public. To regenerate from existing local OSV-5M images:

```sh
project/.venv/bin/python project/game/scripts/prepare_gallery.py
```

Photo source: OSV-5M / OpenStreetView, with IDs retained in the server gallery for provenance. Map data and tiles: OpenStreetMap contributors; attribution remains visible on each map. Normal tile browsing requires internet; no offline tile download is performed.

## Checks

```sh
npm test --prefix project/game
npm run typecheck --prefix project/game
npm run build --prefix project/game
```

Browser rehearsal, with the local server running and the project’s model artifacts available:

```sh
PLAYWRIGHT_BROWSERS_PATH="$PWD/project/.cache/playwright" npm exec --prefix project/game -- playwright install chromium
PLAYWRIGHT_BROWSERS_PATH="$PWD/project/.cache/playwright" npm run test:e2e --prefix project/game
```

The browser test opens a landscape projector and two independent phone sessions, starts the actual GPU worker, plays three rounds, tests reconnecting and rejected late joining, checks hidden coordinates, verifies visible pins and ordering, and captures screenshots under ignored `test-results/`. It needs GPU and local browser/network permissions. Supabase adapter concurrency is tested with a mocked REST transport; a real hosted Supabase/Vercel rehearsal is still required once those projects are configured.

## Verified deployment — 16 December 2026

Public game: https://donde-game.vercel.app/. Real Supabase storage and the complete hosted three-round game were verified with two phone sessions and the live MPS worker. See `../results/game_v1/hosted_verification.json`. Run the hosted browser check using `GAME_TEST_URL=https://donde-game.vercel.app GAME_TEST_ENV_FILE=.env.production.local` in addition to the Playwright browser-cache setting above; secrets are read privately. The laptop worker uses `--env-file project/game/.env.worker.production.local`, which contains the production GAME_URL and worker secret.
