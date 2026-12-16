**Final frozen-model test evaluation — 16 December:** `full_expansion_v1`, 58,491 references, all 1,816 official-test photos: median 44.7 km, mean 116.8 km, P90 333.6 km; 36.23% / 52.59% / 66.13% within 25 / 50 / 100 km. Same-photo original model median 99.7 km; paired final-minus-original median difference −54.9 km, approximate sequence-bootstrap 95% interval [−68.7, −43.5]. Previously used test set, no new tuning; not pristine unseen evidence. Model hash unchanged, all 2,000 development predictions reproduced, all test distances independently checked, no shared IDs/sequences and minimum reference separation above 1 km. Results in `results/full_model_test_v1`; notebook Run All passed and How It Works updated.

**Test-photo demo update — 16 December:** each new game now draws five random photos from all 1,816 mainland official-test images, without repeats or reuse of the preceding game’s photos. Model remains frozen. Reset the hosted demo after deployment to replace an already-open development-photo game. Worker accepts metadata-free JPEGs as well as older PNGs. How It Works and presentation notes updated.

# Next-session handoff — 15 December 2026

## Presentation preparation — 16 December 2026

Five user requests implemented: reference pins on host Reveal (four numbered hollow pins plus selected-reference badge on AI marker; toggle; card/map highlighting), five rounds with optional confirmed early finish, revised research-notebook narrative, a presenter guide/Q&A, and public `/how-it-works`.

Notebook opening now separates evaluation identities and shows the development progression. Late expansion is moved into the evaluation narrative; final inference/game section added. All original code cells are preserved in order, and all artifact-reading cells executed successfully. Source metric/model artifacts are unchanged.

`game/components/HowItWorks.tsx` uses `game/research.generated.json` and `game/public/research/`, exported from saved artifacts by `scripts/prepare_presentation.py`. Includes real charts, actual notebook excerpts, an illustrative λ sandbox, a cached median-error example outside the game gallery, evaluation caveats, architecture and questions. `PRESENTATION_GUIDE.md` gives a five-minute script, exact training/inference steps and likely questions. The final encoder is a frozen StreetCLIP ViT-L/14, not ResNet; the scaler/KMeans/logistic classifier are fitted by us.

Local five-round live-GPU rehearsal, explanation-page browser checks, 15 rule/storage tests and production build passed. The presentation version is deployed and the hosted five-round real-MPS rehearsal and explanation-page checks passed. See `results/game_v1/presentation_verification.json`. Reset once after upgrading to replace a saved three-round demo with five. User chose a walkthrough of the whole model. Presenter guide covers training versus inference, scoring, medoid selection, game architecture and likely questions; rehearse together next. Earlier dated sections below are historical.

## Retrieved-reference panel — 16 December 2026

Reveal-only host **Why this guess?** panel implemented with five exact predictor references, selected-medoid highlight, visual cosine scores and enlarge/zoom controls. JPEG bytes are stored in private Supabase bucket `geo-references`, not polled game JSON. Bucket creation, authenticated roundtrip, public-download denial and cleanup passed. No SQL or env changes required. Updated laptop worker sends previews; restart it to use this feature. Local and hosted three-round live-GPU rehearsals passed with image-access controls. The hosted check took 55.4 seconds and verified real private-storage uploads, reference enlargement, selected coordinates and old-session rejection after Reset. The feature is deployed; refreshed host screens show **Why this guess?** after Reveal. Source: `game/lib/references.ts`, `game/app/api/reference/route.ts`, `game/components/ReferencesPanel.tsx`. See `game/README.md`.

## Single-demo update — 16 December 2026

User requested and approved: no visible rooms/codes; one fixed `/play` QR; host opens `/host` directly; confirmed Reset clears players/guesses and reopens joining; player photos enlarge full-screen with pinch/pan; draw 3 random photos without replacement from a geographically spread 30-photo development gallery, avoiding the previous set. Implemented and passed local and hosted real-GPU three-round rehearsals plus 11 tests. Reset rotates internal session/round IDs and invalidates prior player cookies, guesses and worker results. No Supabase migration or environment changes needed.

Worker command now omits room codes: `project/.venv/bin/python -u project/scripts/game_worker.py --env-file project/game/.env.worker.production.local --device mps`. Old `--room` commands are obsolete. Current launch/docs: `game/README.md`. The update is live at https://donde-game.vercel.app and the hosted three-round rehearsal passed in 39.1 seconds with two phones, real pinch/pan, preserved draft pins, reset isolation and three live MPS predictions. See `results/game_v1/single_demo_verification.json`. Earlier room-based instructions below are historical.

## Hosted game verified — 16 December 2026

Live URL: https://donde-game.vercel.app/ (host: `/host`). Vercel deployment is connected to real Supabase. Hosted browser rehearsal passed with two independent phones, three rounds and three real laptop MPS predictions; auth, reconnects, hidden guesses, pins and rankings passed. See `results/game_v1/hosted_verification.json`. Code through the initial deployment checkpoint is pushed as `e71368d`; inspect Git for subsequent verification commits.

For the live laptop worker use `project/.venv/bin/python -u project/scripts/game_worker.py --room CODE --env-file project/game/.env.worker.production.local --device mps`. The ignored worker env file contains the matching production worker secret and GAME_URL. Host password is HOST_PASSWORD in ignored `game/.env.production.local`, not the local rehearsal password. Workers stop if their process/session ends; start one for the room used in class.

Next: user review of the public phone/QR flow, rehearsal on classroom internet, and the course report/presentation. Supabase/Vercel setup is complete. Earlier setup instructions below are historical.

## Deployment progress — 16 December 2026

Supabase project is configured in ignored `game/.env.production.local`. Real REST checks passed for read/insert/conditional update/stale-version rejection; temporary probe row removed. Production HOST_PASSWORD, SESSION_SECRET and WORKER_SECRET were generated privately. Laptop-only worker secret is saved in ignored `game/.env.worker.production.local`. Do not print or commit either file. Next: import the pushed repository into Vercel with Root Directory `project/game`, then import production environment values and deploy. Public hosted rehearsal remains pending. See `results/game_v1/supabase_verification.json`.

## Where we stopped

The local classroom game is built and its production-build rehearsal passed. User explicitly chose **finish locally first**, before creating/configuring Supabase and Vercel projects. No deployment was performed. The pending project checkpoint is being committed/pushed on 16 December; inspect Git for the current hash. Unrelated homework/lab changes must remain outside project commits.

## Agreed game

- Vercel hosts two separate screens: landscape `/host` for the projected laptop, portrait `/play?room=CODE` for students.
- Lobby shows QR, code, names and the model. Everyone joins before host presses Start; joining then closes, but existing browser identities can reconnect.
- Each phone gets the same photo and a zoomable Spain map; pins can move until Submit, then lock.
- Host sees photo, map and player statuses, including the live model. All guesses and truth remain hidden until Reveal.
- Reveal displays coloured pins (names on hover/tap), highlights matching names, sorts by geographic error. Three rounds and a final cumulative-distance ranking.
- Laptop runs StreetCLIP live once per round through an outbound Python worker. No inbound port/tunnel and no precomputed predictions. Worker jobs have round/lease IDs; late results are discarded.

## Local preview / launch

A production server was left running on **http://localhost:3000/host** (it may stop when this session ends). Local host password: **classroom-local**. This password is only for local rehearsal; production needs a new strong password. Session/worker secrets are in ignored `project/game/.env.local`; never print or commit them.

From repository root, if the server is no longer running:

```sh
npm run start --prefix project/game -- --port 3000
```

The production build already exists. After source changes use `npm run dev --prefix project/game` or rebuild before `start`.

Create a room, then run in a second terminal, substituting its code:

```sh
project/.venv/bin/python -u project/scripts/game_worker.py --room ABC234
```

Worker reads the ignored local env file and loads the existing model; GPU access may require running outside the restricted sandbox. There is no worker left running after the automated rehearsal. Start enables after at least one human joins and the worker is ready. Test players need separate browser sessions/profiles; same-browser tabs share a player cookie. A localhost QR only works on this laptop; public QR joining comes with deployment.

## Completed validation

- Production build and TypeScript check passed.
- Nine rule/storage tests passed, including 30 simultaneous local joins and 20 mocked Supabase concurrent joins.
- Browser rehearsal passed against the built production server with two independent 390×844 phone contexts, a 1600×1000 projector, three rounds, and **three real MPS predictions**.
- Checked hidden coordinates, rejected late joins, reconnect after submission, locked pins, host/worker authorization, cross-origin rejection, map pins and sorted errors, phone overflow, and no browser exceptions.
- Screenshots and worker log: ignored `project/game/test-results/`. Durable summary: `project/results/game_v1/verification.json`.
- Real Supabase/Vercel deployment remains untested. Supabase concurrency currently has a mocked REST transport test, not a hosted-database test.

## Next steps, in order

1. Review the local UI with the user; make only requested refinements. Verify actual phone usability if useful.
2. Review Git ignore/staging scope and commit the pending project work separately from coursework. Do not silently include homework/lab edits. Last pushed commit was `cb586f9`.
3. When user is ready, create/select a dedicated Supabase project and apply `project/game/supabase/migrations/202612150001_game.sql`. Table uses RLS with no anonymous/public access; only server-side credentials access full state.
4. Create/select a Vercel project from this repo, **Root Directory `project/game`**. Set server-only env vars: `GAME_STORE=supabase`, `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, `HOST_PASSWORD`, `SESSION_SECRET` (32+ random characters), `WORKER_SECRET`. Use new production secrets; never `NEXT_PUBLIC_*` for these. Memory mode is refused on Vercel.
5. Put only the matching worker secret in a private laptop env file. Run worker with `--env-file /private/path/worker.env --url https://game-domain --room CODE`.
6. Rehearse hosted flow, including classroom internet, several phones, worker disconnection/reconnection, and the projector. Keep laptop awake/powered. Basemap tiles require internet.
7. Finish course report/presentation, keeping model/evaluation identities separate.

## Implementation map

- `project/game/app/host/page.tsx`, `app/play/page.tsx`: host/player screens.
- `game/lib/game.ts`: pure room, round, submission, ranking and worker rules.
- `game/lib/store.ts`: local memory or Supabase REST persistence with conditional version updates.
- `game/lib/auth.ts`, `app/api/game/route.ts`, `app/api/worker/route.ts`: signed HTTP-only sessions, filtered snapshots, host/worker actions.
- `game/components/Map.tsx`: Leaflet map; animations disabled to avoid mobile transform overflow. Highlighted pins rise above overlapping pins.
- `project/scripts/game_worker.py`: outbound polling, heartbeat, model warmup, result retries.
- `project/predictor.py`: existing predictor; this session only added public `warmup()`.
- `game/gallery.server.json`: three deterministic development photos and server-only truth/provenance. Public PNGs preserve original decoded RGB pixels and strip metadata. No gallery selection by error; not a new benchmark.
- `game/README.md`: full launch, architecture, deployment and test instructions.
- `game/AGENTS.md`: generated by installed Next.js; read it and relevant bundled Next docs before further app edits.

## Model status to preserve

Latest model: `full_expansion_v1`, 58,491 eligible references. Development median/mean 36.5/120.0 km; 42.05% within 25 km, 68.55% within 100 km. Previous 26,396 soft model: 37.4/124.1 km. Neither reserved holdout nor official test was rescored by latest model. Older 21.2 km holdout median belongs to the previous soft model; 99.7 km official-test median belongs to the original hard model. Do not transfer those scores to the latest model. Holdouts, sequence exclusions and >=1 km buffers stay preserved. No new training or tuning is needed for the game.
