# ytagent: YouTube & Facebook content agent

`ytagent` researches topics, keeps an approval queue, publishes approved videos to YouTube and Facebook, and
syncs analytics back into one database so each week's results can feed the next week's research. This repository
contains **Phase 1 (Foundation)** from the project scope, plus **Module 8**, a code-made satisfying / sensory
kids channel (see [Module 8](#module-8-satisfying--sensory-kids-channel)):

- channel connection and a daily analytics sync (YouTube Data + Analytics APIs, Facebook Graph API)
- trend research and a ranked weekly topic backlog per channel, plus paste-a-URL analysis
- the approval queue (a local web dashboard)
- publishing: private upload, a copyright check confirmed by a human, then scheduling. A manual-upload
  fallback (`YTAGENT_YOUTUBE_API_AUDITED=false`) remains for when API uploads are unavailable.
- a cost ledger, policy-event log, weekly KPI and monthly net-revenue reports, and a monthly policy-page check

**Nothing goes public without a human approval.** That rule, and the other guardrails listed below, are enforced in
code (`src/ytagent/guardrails.py`). The self-improvement loop cannot change them.

---

## Architecture

The scope describes six specialised agents. An orchestrator coordinates them, they share one database, and every
video passes a single human approval step before upload:

| Agent (scope module) | Phase | Code |
|---|---|---|
| Channel connection & analytics (M1) | 1 | `platforms/youtube`, `platforms/facebook`, `analytics/` |
| Trend & topic research (M2) | 1 | `research/` |
| Clipping pipeline, own/licensed videos only (M3) | 2+ | not built yet |
| AI video generation with voice-over (M4) | 2+ | not built yet (Phase 1 videos are registered with `video add`) |
| Thumbnails, titles, SEO, subtitles (M5) | 2+ | not built yet |
| Publishing + approval queue (M6) | 1 | `publishing/`, `approval/` |
| Growth & self-improvement loop (M7) | 2+ | baselines/KPIs in `analytics/`; the tables (`Experiment`, `PlaybookVersion`) are ready |
| Code-made satisfying / sensory animations for kids (M8) | 2 | `production/` (templates, audio, assembly, QA, planner, pipeline) |

```
 research ──► topics (backlog) ──► [you make / register the video] ──► READY_FOR_REVIEW
                                                                           │
                                         approval dashboard (human only) ◄─┘
                                                                           │ APPROVED
            ┌──────────── API audited? ────────────┐                       ▼
            │ yes: publish upload (private)        │ no: publish export ─► upload by hand in Studio
            ▼                                      ▼                       │ publish record-manual
       UPLOADED_PRIVATE ◄──────────────────────────┴───────────────────────┘
            │ human confirms YouTube Studio's copyright "Checks"
            ▼
       SCHEDULED (YouTube + Facebook at the same slot, daily caps enforced) ──► PUBLISHED (publish refresh)
                                                                                   │
                         analytics sync (daily) ◄──────────────────────────────────┘
```

Shared pieces:

| File | Role |
|---|---|
| `config.py` | `Settings` (env `YTAGENT_*` / `.env`) and `ChannelConfig` from `config/channels.yaml` (human-owned) |
| `db/models.py` | every table. Naive-UTC timestamps. SQLite to start, PostgreSQL by changing `YTAGENT_DATABASE_URL` |
| `guardrails.py` | the publish gate `assert_publishable`, daily caps with a hard code ceiling, protected settings |
| `pipeline/states.py` | video state machine. Approvals, reviewer sign-off and copyright confirmation are human-only |
| `audit.py` | append-only audit log. Actors are `human:<name>`, `agent:<module>` or `system` |
| `llm.py` | Claude API wrapper (structured output, refusal fallback, per-call cost to the cost ledger) |
| `secrets.py` | OAuth and Page tokens in the OS keychain (or a file backend for headless servers) |
| `factories.py` | builds the real clients (per-channel YouTube/Facebook, Claude, research collector, `Publisher`) |
| `orchestrator.py` | the multi-channel operations shared by the CLI and the scheduler, one transaction per channel |
| `channels.py` | mirrors `channels.yaml` into `Channel` rows (human actor, audited) |
| `policy_watch.py` | monthly snapshot and diff of the YouTube / Meta policy pages |
| `scheduler.py` | APScheduler jobs: daily sync, weekly research and KPIs, hourly publish refresh, monthly policy check |
| `cli.py` | the `ytagent` command |

---

## Guardrails (mandatory, enforced in code)

| Guardrail | Where |
|---|---|
| Human approval before anything goes public. An agent's "approval" is rejected | `guardrails.check_human_approval`, `states.record_decision` |
| Every publish path calls `assert_publishable` right before the API call | `publishing/publisher.py`, `publishing/manual_export.py`, `platforms/facebook/publisher.publish_approved_video` |
| Hard daily upload cap per channel and format, set only in `channels.yaml` by a human. Code ceiling: 4 long / 8 Shorts | `guardrails.check_daily_cap`, `effective_caps`, `channels.sync_channels` (human only) |
| Synthetic-media disclosure and Made for Kids must be explicit decisions (`video add` requires `--synthetic/--no-synthetic` and `--mfk/--no-mfk`) | `guardrails.check_content` |
| Kids content runs only on the kids channel. A kids channel cannot also be a health or war channel | `guardrails.check_content`, `ChannelConfig` |
| Health: a health-authority or peer-reviewed source, sources listed in the description, and a human reviewer sign-off | `guardrails.check_content`, `ytagent video signoff` |
| War: two independent named news sources, and no AI-realistic footage | `guardrails.check_content` |
| A permission record for every third-party clip or track (CC BY needs attribution; expired permissions block) | `guardrails.check_content`, `ytagent video permission` |
| YouTube's pre-publish copyright check must pass before scheduling | `guardrails.check_publishable`, `states.transition`, `Publisher.schedule` |
| Protected settings (caps, kids, disclosure, approval, niche flags, copyright result, reviewer) can only be changed by a human | `guardrails.PROTECTED_SETTINGS`, `assert_actor_may_modify` |
| Other creators' videos are analysed from public metadata, **never downloaded**. No engagement buying | `research/`, `platforms/youtube/public.py` (read-only) |
| Tokens are kept in the OS keychain, never in the repo or the DB | `secrets.py`, `ytagent youtube auth`, `ytagent facebook set-token` |
| Scheduled jobs never approve, raise caps or change disclosure flags | `scheduler.py` |

The scope's out-of-scope list also applies: no re-uploading other creators' videos, no Content ID evasion, no bought
views or bot accounts, no AI-realistic footage of real wars or news events, no near-identical videos across channels.

---

## Phase 1 runbook (in order)

Google no longer requires an API audit before API uploads can go public (2 November 2026), so YouTube setup takes
an afternoon. Meta's app review (Facebook, optional) takes longer; start it early if you want Facebook.

### 1. Install

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (Git Bash: source .venv/Scripts/activate); macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"           # add ,trends for the optional pytrends source
cp .env.example .env              # then edit
ytagent init                      # creates data/, the database and config/channels.yaml (from the example)
```

The Claude API key comes from `ANTHROPIC_API_KEY` (an environment variable, or a line in `.env`: the CLI copies
`ANTHROPIC_*` names from `.env` into the environment), or run `ant auth login` once.

### 2. Google Cloud project (week 1)

1. Create a Google Cloud project. Enable **YouTube Data API v3** and **YouTube Analytics API**.
2. Configure the **OAuth consent screen** with the scopes `youtube.upload`, `youtube.force-ssl`,
   `yt-analytics.readonly` and `yt-analytics-monetary.readonly`.
3. Create an OAuth client of type **Desktop app**. Download the JSON to `config/client_secret.json` (or set
   `YTAGENT_GOOGLE_CLIENT_SECRETS_FILE`). It is git-ignored.
4. Optional: create an **API key** for public reads (charts, search) and set `YTAGENT_YOUTUBE_API_KEY`. This keeps
   research independent of any channel's OAuth token.
5. **No audit needed for normal use.** Since 2 November 2026 Google no longer locks uploads from unaudited API
   projects to private (YouTube Data API revision history), so `YTAGENT_YOUTUBE_API_AUDITED` now defaults to `true`
   and the agent uploads privately and schedules through the API. The audit is only needed to request more quota.
   Set it to `false` to fall back to manual uploads in YouTube Studio.
6. Quota is granular since June 2026: `videos.insert` and `search.list` each have their own bucket of 100 calls a
   day, and everything else shares 10,000 units (a thumbnail, a playlist insert and captions add about 500 units
   per upload). Six uploads a day fit the defaults. Check `ytagent youtube quota` to see spend.

### 3. Channels

1. Each channel should be owned by a **Brand Account with two-step verification**.
2. **Verify each channel by phone** (YouTube Studio > Settings > Channel > Feature eligibility). This unlocks custom
   thumbnails and uploads longer than 15 minutes.
3. Edit `config/channels.yaml`: niche, persona, timezone, caps, publish slots and research sources. Caps and the
   kids, health and war flags are protected settings that only you change, here.
4. `ytagent channels sync` mirrors the file into the database (as you, audited). Re-run it after every edit.
5. `ytagent youtube auth <channel>` and pick the channel's **Brand Account** on the consent screen. The first time,
   copy the printed `UC...` id into `youtube_channel_id` and sync again. Later auth runs then refuse to store a
   token for the wrong account. Check with `ytagent youtube whoami <channel>`.

### 4. Meta / Facebook (week 1)

1. Create a Meta developer app and link the Facebook Page. Request `pages_manage_posts`, `pages_read_engagement`,
   `pages_show_list`, `read_insights` and `publish_video`. **Publishing needs Meta app review; submit it in week 1.**
2. Set `YTAGENT_META_APP_ID`, `YTAGENT_META_APP_SECRET` (used for `appsecret_proof`) and `YTAGENT_META_GRAPH_VERSION`.
3. Generate a long-lived **Page access token** and store it with `ytagent facebook set-token <page_id>`. You are
   prompted and the input is hidden. The token is checked against the Graph API, then saved to the keychain.
4. Put the Page id in `facebook_page_id` in `channels.yaml` and run `ytagent channels sync`.
5. Earnings detail the API does not expose: export it from the Professional Dashboard and run
   `ytagent analytics import-facebook-csv <file> --channel <key>`.

### 5. First data

```bash
ytagent analytics sync                 # 28 days of YouTube analytics (ending 2 days ago) + Facebook insights
ytagent research run                   # weekly backlog for every channel (uses the Claude API)
ytagent research backlog -c ai_tech
ytagent research url https://youtu.be/<id> -c ai_tech --save   # analyse a public video, draft an original brief
```

### 6. The first 10 videos (manual-export path)

Phase 1 videos are made by hand with the agent's help, then registered and pushed through the same gate:

```bash
ytagent video add render.mp4 -c ai_tech --title "..." --format long --no-synthetic --no-mfk \
    --description-file desc.txt --thumbnail a.png --thumbnail b.png --captions subs.srt
ytagent video cite 1 https://source.example/report --kind primary --publisher "NASA"   # health/war need more
ytagent video permission 1 --source-url https://pexels.com/... --type licensed         # any third-party media
ytagent video submit 1                   # content checks must pass
ytagent approve serve                    # http://127.0.0.1:8765: approve, pick title/thumbnail
ytagent publish export 1                 # package + CHECKLIST.md in data/exports/
#   upload as Private in YouTube Studio, following CHECKLIST.md (disclosure + Made for Kids exactly as listed)
ytagent publish record-manual 1 <youtube_id>
#   wait for Studio's copyright "Checks" to finish
ytagent publish confirm-copyright 1 --passed     # or the dashboard button
ytagent publish manual-schedule 1 --at 2026-12-03T15:00    # channel-local time; runs the full gate incl. caps
#   set exactly that time in Studio (Visibility > Schedule)
ytagent publish schedule 1 --platform facebook   # the same slot on the Facebook Page (needs Meta app review)
ytagent publish refresh                          # marks it PUBLISHED once it is public
```

After publishing, follow the Studio checklist in the export folder for the end screen and pinned comment, which the
API does not support.

### 7. Run the agent

```bash
ytagent scheduler run
```

| Job | When (`YTAGENT_SCHEDULER_TIMEZONE`, default local) |
|---|---|
| analytics sync | daily 06:00 |
| research backlog | Monday 07:00 |
| weekly KPI report (`data/reports/`) | Monday 08:00 |
| publish status refresh | hourly at :05 |
| policy page check | 1st of the month 09:00 |

Each job is isolated: a failure is logged and audited, and the scheduler keeps running.

### 8. Gate to Phase 2

Phase 1 ends when **automated uploads work**. That means:

- `ytagent publish upload <id>` goes through private upload, copyright confirmation and
  `ytagent publish schedule <id>` with no manual steps (`YTAGENT_YOUTUBE_API_AUDITED=true`, the default).
- Meta app review has passed, and Facebook Page videos and Reels schedule through the API.
- The first 10 videos are published, and `analytics sync`, the weekly report and the monthly report run cleanly.
- There are no claims, strikes or policy warnings, or each one has been logged and reviewed
  (`ytagent policy-event add`).

---

## Module 8: satisfying & sensory kids channel

The `production/` package makes the videos for a **Made for Kids** channel (ages 3-10, US audience) entirely in
code: physics animations of multiplying balls in a circle "jar" that finally bursts, balls escaping spinning rings,
growing balls, bubbles, kinetic sand cutting, slime, squishies and oddly satisfying sorting and filling. No camera
footage, no stock media and no generative video model are used. Every sound comes from the physics: each bounce,
cut or pop plays the next note of a public-domain melody or a scale, with optional soft music and an optional
voice that counts and names colors.

**Daily:** 5 Shorts (1080x1920, 60 fps, 30-58 s). **Weekly:** 1 landscape long-form compilation (1920x1080) of the
week's approved Shorts, re-rendered at 16:9 with an intro, "Up next" cards with chapter markers and an outro.
A human approves every video before it can be uploaded, exactly like every other video in this project.

### How a Short is made

```
planner ──► SceneSpec ──► template (physics at 240 Hz) ──► frames ─► FFmpeg (H.264)   ┐
 (rules or Claude:            │                                        frame probe   ├─► mux, -14 LUFS ─► QA ─► uniqueness ─► packaging ─► READY_FOR_REVIEW
  template, palette,          └─► audio events (bounce, pop ...) ──► synthesized mix ┘                                       (title, description, tags)
  hook, melody)
```

1. **Plan** (`planner.py`). One template per slot (never the same template twice in a row, at most 2 a day,
   weighted by `channels.yaml` and a Thompson-sampling bandit on each template's 2-7 day views). Then a palette, a
   hook question the simulation can answer ("Which color fills the jar most?", "How many slices?"), an
   instrument, a melody and a music bed. With the Claude API it proposes these choices and every field is
   validated; without it (or when a call fails) rule-based choices are used. Specs that look too much like a video
   from the last 60 days are re-sampled (fingerprint of template options, palette and hook).
2. **Render** (`templates/*`, `assembly.py`). The same spec gives the same physics, outcome and sounds at any
   size, so the weekly landscape version is an honest re-render, not a crop.
3. **Sound** (`audio/`). Synthesized marimba, xylophone, kalimba, music box, glockenspiel, bells, celesta, pluck
   and ukulele; soft pop, click, squish, crunch, whoosh and sparkle effects; six original music beds; 10 US
   public-domain melodies offered to the planner (Twinkle Twinkle, Mary Had a Little Lamb, Row Row Row Your Boat,
   Frere Jacques, London Bridge, Hot Cross Buns, Old MacDonald, Yankee Doodle, Pop Goes the Weasel, Minuet in G).
   Six more public-domain pieces (Ode to Joy, Brahms' Lullaby, Jingle Bells, Eine kleine Nachtmusik, Fur Elise,
   Pachelbel's Canon) are kept in the registry but not offered, because their famous recordings are matched by
   Content ID so often. Wheels on the Bus, Happy Birthday, Baby Shark and If You're Happy and You Know It are
   banned. Mixes are compressed and limited for kids (no sudden jumps), then normalised to -14 LUFS and -1 dBTP.
4. **Automatic QA** (`qa.py`). A render fails if any check fails; failed slots are re-planned once.
5. **Uniqueness** (`uniqueness.py`). Perceptual hashes of 5 keyframes are compared with the channel's last 60 days.
6. **Packaging** (`packaging.py`). American English titles, descriptions and tags written from the simulation's
   real outcome, never guessed. Rules block clickbait, ALL CAPS, emoji spam, links, calls to action ("comment",
   "subscribe"), requests for a child's name or details, eating or tasting slime/sand, scary or violent words and
   licensed characters or kids brands.
7. **Review**. The Video lands in the approval queue as Made for Kids (inherited from `channels.yaml`) with the
   synthetic-media decision from `production.contains_synthetic_media`.

### Kid-safety QA rules (all automatic, all must pass)

| Check | Rule |
|---|---|
| Flashing (WCAG 2.3.1 / ITU-R BT.1702) | at most 3 flashes in any 1 s, whole frame and each cell of a 3x3 grid; flashing at 2+ per second for more than 5 s also fails |
| Red flashes | at most 3 saturated-red transitions per second |
| Frozen / black picture | no still picture over 1.5 s (3 s at the very end), no black over 1 s |
| Loudness | -16 to -12 LUFS integrated (target -14), true peak <= -1 dBTP |
| Startling sound (kids) | no 100 ms window jumping 10 dB over the program, no moment 6 LU above it |
| Silence | no silent gap over 2.5 s |
| Simulation | any glitch (tunnelling, escapes, NaN, "did not finish before the reveal") fails |
| Shorts | vertical, inside the channel's duration range; a warning over 60 s (a Content ID claim blocks longer Shorts worldwide) |
| Publishing gate | a production video can only be approved/uploaded if its file is the exact file that passed QA |

Templates are kid-safe by construction too: no full-screen flashes (a "blast" is a burst of particles and a soft
whoosh), toy-like tools shown alone (no knives near hands), nothing eaten, calm pacing, honest hooks.

### Setup

1. In `config/channels.yaml`, use the `sensory_kids` entry from `channels.example.yaml`: `made_for_kids: true`,
   `timezone: America/New_York`, `caps.shorts_per_day: 5`, `caps.long_per_day: 1`, Shorts slots
   07:30 / 11:30 / 15:30 / 17:30 / 19:00 Eastern and the long video at 09:00 on Saturday.
2. Decide `production.contains_synthetic_media` (it is `null` in the example, and production refuses to run until
   you decide). Stylised code-made animation with a generic, non-cloned TTS voice is normally `false` under
   YouTube's altered/synthetic content rules; set `true` only for realistic footage or AI-generated music.
3. `ytagent channels sync`.
4. Optional voice (counting and color names, American English, Apache-2.0 Kokoro model, about 350 MB):
   `pip install -e ".[voice]"` then `ytagent produce voice-setup --download`. Without it the videos simply have no
   spoken words. The first time each new phrase is spoken it takes about 2 s to synthesize; it is cached after that.
5. Optional: set `ANTHROPIC_API_KEY` in `.env` (the CLI loads it) so Claude proposes hooks, palettes and titles.
   Everything also works without it.
6. **Where the channel is "based".** Keep the channel's *country of residence* (Studio > Settings > Channel) as the
   country you really live in: it decides which YouTube Partner Program and tax rules apply to you, and AdSense
   verifies it by mail. It does **not** decide who sees your videos or which ads they get. Reach US viewers with
   US English, Eastern-time publishing, US seasonal themes and the Geography report. Submit a W-8BEN in AdSense
   (for an Indian resident the treaty rate on US-viewer earnings is 15% instead of 30%); ask an accountant.

### Daily and weekly flow

```bash
ytagent produce templates                       # what each format does and can answer
ytagent produce preview ball_multiply --seconds 12 --full   # one test render (no database), opens nothing
ytagent produce day                             # tomorrow's 5 Shorts -> approval queue (--date, --count, --dry-run, --no-llm)
ytagent approve serve                           # http://127.0.0.1:8765/batch : review the day's Shorts
ytagent produce schedule-approved               # upload approved Shorts privately via the API (manual packages if disabled)
ytagent produce compilation                     # the weekly landscape compilation of approved Shorts
ytagent produce list --date 2026-12-02          # items and their status; `produce show <id>`, `produce retry <id>`
```

`ytagent scheduler run` adds two jobs: `production_day` at 04:00 (makes the next day's Shorts) and
`production_compilation:<channel>` at 21:00 the evening before `production.compilation_weekday` (needs at least 6
approved Shorts from the previous Monday-Sunday week).

**Reviewing with `/batch`.** The batch page shows one card per Short for a day: a poster frame, the hook and the
real outcome, the template, palette swatches, Made for Kids and disclosure badges, QA warnings and up to three
title options. Tick the cards you want and press "Approve selected" (each one is recorded as your own decision),
or approve, reject or request changes one at a time. Nothing is ever approved by the agent.

**Manual fallback (`YTAGENT_YOUTUBE_API_AUDITED=false`).** `ytagent produce schedule-approved` writes a manual
upload package (`data/exports/...`: the MP4, `CHECKLIST.md` with the exact Made for Kids and disclosure settings,
and `PUBLISH_AT.txt` with a free Eastern-time slot) for every approved video. Upload each one as Private in
YouTube Studio, set Made for Kids = Yes, set the schedule to the printed time, then run
`ytagent publish record-manual <id> <youtube_id>`, confirm the copyright check and
`ytagent publish manual-schedule <id> --at <time>`. That is about 5 minutes per Short. With the default
`YTAGENT_YOUTUBE_API_AUDITED=true` the same command uploads privately through the API instead.

### Render times (Intel Core Ultra 5 135H, CPU only, libx264 veryfast)

Measured end to end (frames, encode, audio, mux, loudness), full resolution at 60 fps, on 12-20 s test clips
(fixed mux/loudness overhead weighs more on short clips; some runs shared the CPU with other jobs):

| Template | 1080x1920 fps | 1920x1080 fps |
|---|---|---|
| ball_multiply | 33 | 28 |
| bubble_pop | 44 | 42 |
| circle_escape | 38 | 38 |
| growing_ball | 31-50 | 31-53 |
| kinetic_sand | 37 | 38 |
| oddly_satisfying | 59 | 58 |
| slime | 27-51 | 29-53 |
| squishy | 45 | 47 |

A full 45 s ball_multiply Short at its heaviest (900 balls on screen) with the real voice and a music bed took
102 s (26.5 fps) including speech synthesis, and passed QA. The budget is 18 fps.

A 45 s Short takes about 1-2.5 minutes end to end, so the 5 daily Shorts take about 5-12 minutes (set
`YTAGENT_RENDER_WORKERS=2` to render two at once). The weekly compilation of 35 Shorts re-renders about 30 minutes
of video at 1920x1080 and takes roughly 30-90 minutes. `YTAGENT_RENDER_ENCODER=h264_qsv` uses the Intel GPU
encoder.

### Honest limits

- Many Shorts a day from templates is exactly what YouTube's "inauthentic content" (formerly "repetitious content")
  policy looks at for monetisation. Variety is built in (8 formats, many options each, 12 palettes, 10 melodies,
  fingerprint and keyframe checks), but YouTube judges the channel as a whole. Review for real variety, and keep
  the formats' beginning-middle-end story.
- Made for Kids turns off comments, the notification bell, end screens, cards and personalised ads, and Made for
  Kids videos are not automatically in the YouTube Kids app. Expect a low RPM (estimates: $0.05-0.35 per 1,000
  views); growth comes from recommendations and search.
- Shorts are kept at 58 s or less so a false Content ID claim on a public-domain melody cannot block them.
- Sound quality was checked numerically, not by ear; listen to a few renders before launch.

---

## Commands

All CLI actions are taken as `human:<YTAGENT_APPROVER_NAME>` and audited. Guardrail, state, credential and quota
errors print a red message and exit with code 1.

| Command | What it does |
|---|---|
| `init` | create data dirs and DB; copy `channels.example.yaml` to `channels.yaml` if missing |
| `channels sync` / `channels list` | mirror channels.yaml (incl. protected caps/flags) / list channels with effective caps |
| `youtube auth <ch> [--port --no-browser]` | OAuth for a channel (Brand Account), token to keychain |
| `youtube whoami <ch>` | which channel the token belongs to (1 unit) |
| `youtube quota` | today's Data API spend (Pacific day) |
| `facebook set-token <page_id> [--no-verify]` | store a Page token (hidden prompt) |
| `analytics sync [-c ch] [--days N]` | sync videos + daily metrics |
| `analytics import-facebook-csv <file> -c ch [--dayfirst]` | Professional Dashboard earnings import |
| `cost add --amount --category --description [--day -c --ref]` | cost ledger entry |
| `policy-event add -c ch --kind claim\|strike\|policy_warning\|monetisation_change [--note --detail k=v --video --platform --date]` | channel-safety log |
| `report weekly [-c ch] [--week-end]` / `report monthly [--year --month -c]` | KPI / net-revenue reports to `data/reports/` |
| `research run [-c ch] [--max-topics]` / `research backlog -c ch [--week]` | weekly backlog |
| `research url <url> [-c ch] [--save]` | paste-a-URL analysis and original brief |
| `video add <file> -c --title --format long\|short --synthetic/--no-synthetic --mfk/--no-mfk [...]` | register a video as DRAFT |
| `video cite <id> <url> --kind --publisher` / `video permission <id> ...` | sources / rights records |
| `video signoff <id> --reviewer NAME` | health reviewer sign-off |
| `video submit <id>` / `video list [--status -c]` / `video show <id>` | queue for review / list / inspect blockers |
| `approve serve [--host --port]` | the approval dashboard (localhost; a token is needed to bind elsewhere) |
| `publish upload <id>` | private API upload |
| `publish export <id> [--out --no-copy-media]` / `publish record-manual <id> <yt_id>` | manual fallback |
| `publish confirm-copyright <id> --passed/--failed` | record Studio's copyright check |
| `publish manual-schedule <id> --at ISO` | record the time you set by hand in Studio (full gate) |
| `publish schedule <id> [--at ISO] [--platform ...]` | schedule on every platform at one slot |
| `publish refresh` | mark scheduled videos published |
| `policy check` | snapshot policy pages, report changes |
| `scheduler run` | background jobs |
| `produce templates` | the animation formats, their hooks and minimum lengths |
| `produce preview <template> [--seconds --seed --palette --landscape --full --voice/--no-voice --out]` | one test render + QA report, no database |
| `produce day [-c ch] [--date --count --dry-run --no-llm]` | plan, render, QA and queue a day's Shorts for review |
| `produce compilation [-c ch] [--week-end --no-llm]` | the weekly landscape compilation of approved Shorts |
| `produce list / show <id> / retry <id>` | production items, their QA findings and files; re-run a failed slot |
| `produce schedule-approved [-c ch]` | upload approved production videos privately via the API (or manual packages when API uploads are disabled) |
| `produce voice-setup [--download]` | check or download the optional Kokoro voice model |

A time without an offset (`--at 2026-12-03T15:00`) is read in the channel's timezone.

## Configuration

Settings come from `YTAGENT_*` environment variables or `.env` (see `.env.example`). The ones you will most likely
change are `YTAGENT_DATABASE_URL`, `YTAGENT_DATA_DIR`, `YTAGENT_CHANNELS_FILE`, `YTAGENT_YOUTUBE_API_AUDITED`,
`YTAGENT_YOUTUBE_API_KEY`, `YTAGENT_YOUTUBE_DAILY_QUOTA`, `YTAGENT_META_*`, `YTAGENT_SECRETS_BACKEND`,
`YTAGENT_APPROVER_NAME`, `YTAGENT_DASHBOARD_TOKEN`, `YTAGENT_SCHEDULER_TIMEZONE`, `YTAGENT_HTTP_USER_AGENT` and
`YTAGENT_LLM_MODEL`. Secrets can also be injected as `YTAGENT_SECRET_<NAME>` environment variables, for example
`YTAGENT_SECRET_FACEBOOK_PAGE_TOKEN_<PAGEID>`.

The policy pages that are watched are listed in `policy_watch.POLICY_PAGES`. To override them without changing
code, add `config/policy_pages.yaml`:

```yaml
pages:
  - {name: youtube_monetization_policies, title: "YouTube channel monetization policies", url: "https://...", platform: youtube}
```

## Known limitations (verify before relying on them)

**YouTube**
- The quota model in `platforms/youtube/quota.py` follows Google's granular quota (June 2026): uploads and searches
  have their own 100-calls-a-day buckets. Re-check it against Google's quota calculator if uploads are refused. Units are recorded when a call is attempted (slight over-count on failures). Quota and LLM-cost rows survive
  a rollback of the surrounding work (`db.usage.rollback_preserving_usage`).
- Impressions and CTR (`videoThumbnailImpressions*`) may not be available from the Analytics API for every channel.
  The group is dropped automatically, so `ctr` can stay empty. CTR is assumed to be a percentage.
- Revenue and RPM need the monetary scope and a monetised channel.
- Retention at 30 s is aggregated over the sync window, not the video's lifetime. Shorts "viewed vs swiped away"
  has no public API metric and is always empty.
- `schedule()` resends the full status part. The publisher now passes Made for Kids and synthetic-media from the
  approved Video row. Whether the API omits `containsSyntheticMedia` when it is false still needs checking.
- The copyright check result is not exposed by the API, so confirming it is always a human step.
- The caption upload mimetype (`application/octet-stream` for SRT) and whether `videos.update` with `publishAt`
  works on a manually uploaded video from an unaudited project are unverified. The CLI therefore routes unaudited
  scheduling through `publish manual-schedule`.

**Facebook**
- No Made for Kids flag and no AI-disclosure flag exist in the Graph API. A warning is raised, and a disclosure line
  is appended to the description when synthetic media is used. Check audience settings in Meta Business Suite.
- The scheduling window constants (10 min to 29 days), the Reels title/caption fields, re-scheduling an existing
  draft Reel, the caption and thumbnail field names, and the insights metric names (Meta deprecated many Page
  metrics in 2025) all need checking against current Meta docs. Most can be configured.
- Video insights are lifetime totals. The sync converts them to daily values, and the first sync of an old video
  stores an opening balance instead of daily counts for that day.
- In the earnings CSV import, Page-level revenue only holds earnings not matched to a known video, and header
  matching is heuristic. Test it with a real export.
- The Facebook path also requires the YouTube copyright check (strict by default). A human should decide whether
  Facebook-only videos need their own check.

**Research**
- The Google News `when:7d` operator is undocumented. Anonymous Reddit JSON access is often blocked; consider
  OAuth. pytrends is unofficial and optional. Score calibration is a first pass.
- Competition searches come out of the separate `search.list` bucket (100 searches a day by default).
- Clipping eligibility accepts any unexpired permission record type.

**Policy watch**
- The policy URLs in `POLICY_PAGES` (especially the Meta ones) move. Failed fetches are reported, not hidden. Pages
  that render their text with JavaScript, or that put a consent wall in front of it, show up as "could not check"
  and must be reviewed by hand. Changes in page chrome can cause false "changed" flags, so the diff is included in
  the report.

**Module 8 (code-made kids videos)**
- QA thresholds (frozen picture, silence, startle) were calibrated on preview renders and 12-20 s full-resolution
  smoke renders, not yet on a month of real 30-58 s output. Flash detection is a simplified WCAG 2.3.1 / BT.1702
  check (whole frame plus a 3x3 grid; no high-contrast stripe-pattern test).
- `YTAGENT_YOUTUBE_API_AUDITED` defaults to `true` because Google lifted the private-only lock for unaudited API
  projects on 2026-11-02 (verified against the YouTube Data API revision history on 2026-11-25). If YouTube ever
  locks an upload as private again, set it to `false` to use the manual path.
- Melody transcriptions were written from memory and have not been checked by ear. Public-domain compositions can
  still receive false Content ID claims against registered recordings; dispute them as "misidentified" or "I have
  all necessary rights" (public domain is not a dispute reason of its own).
- Some formats need a minimum length (circle_escape and oddly_satisfying 20 s, growing_ball 15 s, slime 10 s); the
  planner skips them on channels whose longest Short is shorter.
- Packaging and planning prompts have only been exercised with a scripted LLM, never with a live Claude call.
- The weekly 35-Short compilation has been tested at preview size only; the full-size run time is an estimate.
- The `/batch` page has no "select all" (the page's Content-Security-Policy forbids inline script).

**Platform-wide**
- The dashboard records the health reviewer's sign-off as the approver. Use
  `ytagent video signoff --reviewer NAME` when the reviewer is someone else.
- The sync does not automatically link a manually uploaded video to an imported platform video with the same title.
  It warns instead.
- Publish slots are read from `channels.yaml`, falling back to 15:00. Slots from audience-online data come in Phase 2.

## Development

```bash
.venv/Scripts/python.exe -m pytest          # whole suite, no network (respx / fakes / ScriptedLLM)
.venv/Scripts/python.exe -m ruff check src tests
```
