# Dónde — one classroom demo

Live game: https://donde-game.vercel.app/ . Host/projector: `/host`. Players: `/play`. The root redirects to `/play`. There are no visible rooms, codes or creation steps.

## Run the live model

From the repository root:

```sh
project/.venv/bin/python -u project/scripts/game_worker.py --env-file project/game/.env.worker.production.local --device mps
```

The ignored worker env file contains `GAME_URL=https://donde-game.vercel.app` and the matching `WORKER_SECRET`. The worker connects outward to the active demo automatically, stays connected across resets, and computes one real prediction per round. It needs no Supabase credentials or inbound network port. Keep the laptop awake and powered. GPU access may require running outside a restricted sandbox; `--device cpu` is an available slower fallback.

Open `/host` and sign in using `HOST_PASSWORD` from the private `game/.env.production.local`. The local rehearsal password is different from the production password. Never commit or print private env files.

## Presentation flow

1. Open `/host`; the lobby and QR appear immediately. QR always opens `/play`.
2. Students enter a display name. Start enables once at least one player has joined and the live worker is ready. Joining closes at Start; existing browser identities may reconnect.
3. Three photos are drawn without replacement from the 1,816-photo mainland official-test set. The model runs live on each photo while players guess.
4. Players tap the photo to open a full-screen viewer. Pinch or use +/− to zoom, drag to pan, and close to return to the same draft map pin. Escape also closes the viewer. Changing rounds dismisses the viewer.
5. Each player places a map pin and submits once. Host sees thinking/submitted statuses, including the model. Guesses and truth stay hidden until Reveal.
6. Reveal shows named pins (tap/hover), highlights selected names and sorts geographic errors. Next photo advances. Final scores show total distance and mean error over submitted rounds. Ranking uses total distance; missed-round counts stay visible and incomplete players follow complete players.
7. **Reset demo** asks for confirmation, clears participants and guesses, draws three new photos avoiding the previous set, and reopens joining. Students re-enter names; the worker stays connected.

A fresh internal session ID is created on reset. Cookies are tied to that session, and all actions and worker jobs identify their session/round, so old tabs or delayed predictions cannot submit into a fresh demo. Internal IDs are not room codes and are never part of the joining URL. Previously deployed room-query links now open the same active demo.

## Local rehearsal

```sh
npm ci --prefix project/game
npm run dev --prefix project/game
```

Development reads ignored `game/.env.local` (`GAME_STORE=memory`, local credentials). The local host password originally created for rehearsal is `classroom-local`. Start a local worker without the production env flag:

```sh
project/.venv/bin/python -u project/scripts/game_worker.py --device mps
```

Use separate browser profiles/private sessions for test players; tabs in the same browser share a player identity. A localhost QR only works on that laptop. To use actual phones locally, open the host via a reachable LAN address and allow that hostname in Next's dev settings if needed. The public deployment avoids that issue. Basemap tiles still require internet.

Memory mode is local-only, disappears on server restart, and is refused on Vercel. Production reads `.env.production.local` locally if present; for production-build rehearsals, explicitly choose the desired environment. The hosted app uses Supabase state.

## Deployment

Vercel uses this repository with **Root Directory `project/game`**, Next.js preset and default build command. Server-only variables:

- `GAME_STORE=supabase`
- `SUPABASE_URL`, `SUPABASE_SECRET_KEY`
- `HOST_PASSWORD`, `SESSION_SECRET` (32+ random characters), `WORKER_SECRET`

No secret has a `NEXT_PUBLIC_` prefix. The schema migration `supabase/migrations/202612150001_game.sql` has already been applied. This version requires **no further migration**: the single active demo uses one fixed internal table row, with session identity inside its JSON state. Historical room rows are not used. RLS denies direct anonymous/public access; the Vercel API authenticates users and exposes filtered snapshots. Conditional version updates protect simultaneous submissions and resets.

The browser polls the API every 1.2 seconds. The laptop worker polls about once per second and sends a heartbeat every five seconds. Host/player sessions use signed HTTP-only cookies; only the host can start, reveal, advance or reset. Worker jobs have separate authentication and leases. The correct location is used only in server scoring, never sent to the model.

## Photos and maps

The pool contains all 1,816 photos in the existing mainland official-test manifest. Selection does not use prediction errors. Each new demo draws three randomly at runtime and avoids its predecessor's photos. The model is frozen and test photos are excluded from its training reference set. These three demonstration rounds are not a population-level accuracy estimate.

`gallery.server.json` retains coordinates, regions and OSV-5M/OpenStreetView source IDs server-side. Public JPEGs have opaque names, preserve original decoded RGB pixels without recompression, and strip metadata. Older PNGs remain available for sessions opened before this change. To rebuild the same pool from local images:

```sh
project/.venv/bin/python project/game/scripts/prepare_gallery.py
```

OpenStreetMap contributor attribution remains visible on the maps. Normal map tiles require internet; no offline tile download is performed.

## Checks

```sh
npm test --prefix project/game
npm run typecheck --prefix project/game
npm run build --prefix project/game
```

Browser rehearsal with a local server running:

```sh
PLAYWRIGHT_BROWSERS_PATH="$PWD/project/.cache/playwright" npm run test:e2e --prefix project/game
```

Use `GAME_TEST_URL=https://donde-game.vercel.app GAME_TEST_ENV_FILE=.env.production.local` to test the hosted app. This resets the active demo: run when no real game is in progress. The test plays three rounds with two independent phones and the real GPU worker; verifies photo enlargement, pinch zoom and preserved draft pins; checks access controls, hidden guesses, reconnects and reset isolation; and saves screenshots under ignored `test-results/`. No holdout/test performance is rescored.

## Retrieved references — host only, after Reveal

Open **Why this guess?** below the host map after revealing a round. Five training-photo references are shown in soft-ranking order, with the selected geographic medoid labelled **Prediction location**. Any reference opens in the full-screen zoom/pan viewer. Visual similarity is a cosine score, not a confidence probability. This is retrieval evidence, not an attribution of individual pixels or proof of causal reasoning.

The worker sends metadata-free JPEG thumbnails (320 px maximum edge) and larger previews (960 px maximum edge) from the exact five returned predictor matches. The coordinate predictor is unchanged. The Vercel API validates ranks, weights, JPEG bounds and that the selected reference's coordinates match the prediction. Images are stored outside shared game state, in private Supabase bucket `geo-references`; snapshots contain only small metadata and guarded image URLs. No new environment variables or SQL migration are required. The bucket has already been created and verified. For a new Supabase project, run `project/.venv/bin/python project/scripts/setup_reference_storage.py` once using its private production configuration.

`/api/reference` requires a host cookie, the current session/round, and a revealed phase. Player and pre-reveal requests are rejected. Old-session URLs stop working after Reset, and stored images are removed on Reset. Full previews load only when opened; thumbnail bytes do not travel in every polling response. If preview storage fails, the coordinate prediction is still submitted without references. Past rounds predicted by an older worker do not retroactively get reference images.

## Presentation mode — three rounds and research explanation

New demos now contain **three** randomly drawn query photos. Reset once after upgrading to replace a previously saved five-round demo. After any Reveal, **End demo here** can finish early with confirmation; final completion counts and totals cover the rounds actually played.

The host reveal map includes four numbered hollow reference markers and a combined GeoGuessr AI/selected-reference marker. **Show reference locations** toggles them; selecting a reference card highlights its map marker, and map selection highlights the corresponding card. Reference metadata remains host-only and reveal-only.

Public presentation companion: `/how-it-works`, linked from the host header. It includes an interactive model pipeline, an explicitly illustrative λ sandbox, a saved median-error development example outside the game gallery, measured experiment figures, separate evaluation-cohort cards, actual notebook excerpts, game architecture and Q&A. It does not call the live model or modify the game. Images and data are exported by `project/scripts/prepare_presentation.py` from existing local artifacts; no new fitting/evaluation is performed. The original notebook computation cells remain in the same order and the full notebook has been executed successfully after the narrative update. Presenter script and detailed explanations: [presenter guide](../docs/PRESENTATION_GUIDE.md).
