-- Apply to a dedicated Supabase project. All access goes through the Vercel API.
create table if not exists public.geo_games (
  code text primary key check (code ~ '^[A-Z2-9]{6}$'),
  version bigint not null default 0 check (version >= 0),
  state jsonb not null,
  created_at timestamptz not null default now()
);
alter table public.geo_games enable row level security;
revoke all on public.geo_games from anon, authenticated;
grant select, insert, update, delete on public.geo_games to service_role;
-- No public policies: truth, hidden guesses, worker leases stay server-side.
-- Vercel updates with WHERE code=... AND version=... for atomic concurrency.
