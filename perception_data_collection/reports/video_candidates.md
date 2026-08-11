# Video Candidates

Compiled via WebSearch/WebFetch research (no YouTube Data API key exists in this repo —
discovery is manual/agent-driven, not programmatic). Each URL below was validated with
`yt-dlp --simulate --skip-download` (see `scripts/search_candidates.py`) to confirm it is
actually public/downloadable before scoring or download.

Query set used: "RoboSub competition underwater AUV camera footage", "RoboSub 2024
qualification run video onboard camera", "autonomous underwater vehicle pool test
underwater camera view", "RoboSub bins pickup underwater footage", "underwater ROV pool
camera navigation obstacle course footage", "RoboSub underwater livestream day 1 2 3
competition pool camera feed", "RoboSub torpedo gate buoy props underwater pool footage
team".

## Scoring rubric (each candidate scored 1-10 total, sub-notes per criterion)

Criteria: underwater camera perspective, continuous footage (minimal cuts), robot-mounted
or robot-observing fixed camera, pool/realistic environment, realistic AUV motion,
competition props visible (gate/buoy/bins/torpedo), useful object scale/distance
variation, overall usefulness for detector training/eval diversity.

## Candidate table

| ID | Title | URL | Channel | Duration | Upload date | Underwater? | Camera type | Props likely visible | Score /10 | Decision |
|----|-------|-----|---------|---------:|--------------|-------------|--------------|----------------------|----------:|----------|
| yt_j5FzyxXezUM | RoboSub 2022 \| Finals with Underwater Footage | https://www.youtube.com/watch?v=j5FzyxXezUM | RoboNation | 3:23:33 | 2022-09-24 | Yes — official fixed underwater pool camera during finals runs | Fixed underwater, robot passes through frame | gate, buoy, bins, torpedo_board (finals course has all props) | 9 | **Download (sectioned)** — official finals footage, multiple teams/runs = high diversity, continuous uncut feed |
| yt_Wn_xIXYw9B0 | 🔴 RoboSub Underwater Livestream \| Day 3 | https://www.youtube.com/watch?v=Wn_xIXYw9B0 | RoboNation | 8:06:15 | 2026-07-15 | Yes — official underwater feed, live competition day | Fixed underwater | gate, buoy, bins, torpedo_board | 9 | **Download (sectioned)** — most recent (2026) competition, different pool/lighting/teams than existing dataset sources |
| yt_WVFAUVz8KUs | RoboSub 2026 \| Underwater Feed \| Day 2 | https://www.youtube.com/watch?v=WVFAUVz8KUs | RoboNation | 6:42:01 | 2026-07-14 | Yes — official underwater feed | Fixed underwater | gate, buoy, bins, torpedo_board | 9 | **Download (sectioned)** — same event as Day 3, different day/runs, adds diversity without being a duplicate source |
| yt_FbCxjh5YnfE | Palouse RoboSub Pool Test - Underwater Footage | https://www.youtube.com/watch?v=FbCxjh5YnfE | RoboSub Club of the Palouse | 1:38 | 2015-05-18 | Yes, explicitly "underwater footage" | Likely robot-mounted or poolside underwater | Uncertain — small club pool test, may be props or open pool | 6 | **Download (full)** — short, low cost, small-team pool footage adds environment diversity (different pool than TRANSDEC/RoboNation venues) |
| yt_V-gOZzkITTU | Cornell 2017 AUVSI RoboSub Competition Video | https://www.youtube.com/watch?v=V-gOZzkITTU | CornellAUV | 3:00 | 2017-06-28 | Partial — likely mix of surface/pool-deck and some underwater/onboard shots | Mixed | gate, buoy possibly | 5 | **Download (full)** — short; segment detector will keep only the underwater portion, rest discarded automatically |
| yt_mkRYTtIHUdo | The Underwater Robotics Team's RoboSub 2022 Vlog! | https://www.youtube.com/watch?v=mkRYTtIHUdo | Ohio State Underwater Robotics | 19:09 | 2022-08-15 | Partial — vlog format, mostly interviews/above-water with some pool test clips | Mixed | gate, buoy, torpedo_board possibly | 4 | **Download (full)** — vlog is mostly non-underwater; only downloaded because short enough to cheaply mine for any embedded pool-test clips, segment detector filters the rest |
| yt_3fzhNAoAjaE | Take a Deep Dive with this Autonomous Underwater Vehicle | https://www.youtube.com/watch?v=3fzhNAoAjaE | Carnegie Mellon University | 0:52 | 2026-02-25 | Yes — CMU water-tank AUV footage | Likely robot-mounted/tank-mounted underwater | No RoboSub-specific props (research AUV, not competition) | 6 | **Download (full)** — very short, different environment (CMU 75,000-gal tank, not a competition pool) = camera motion/turbidity/lighting diversity even without target props |
| yt_3okykEDN3YE | KSU AUV Robosub 2025 Submission Video | https://www.youtube.com/watch?v=3okykEDN3YE | KSU AUV Team | 2:49 | 2025-06-30 | Likely yes — team's official mission submission video, typically includes onboard/pool footage | Robot-mounted or pool-side | gate, buoy, bins, torpedo_board possibly | 6 | **Download (full)** — short, official submission videos tend to show real mission attempts rather than pure marketing |

### Researched but skipped

| ID | Title | URL | Reason skipped |
|----|-------|-----|-----------------|
| yt_kqbSC0Pxigs | RoboSub 2024 \| Bruin Underwater Robotics Team Intro Video | https://www.youtube.com/watch?v=kqbSC0Pxigs | Team "intro video" — brief explicitly flags heavily-edited highlight/marketing reels as low value; skipped in favor of the official RoboNation underwater feeds which are unedited |
| yt_2wBjSPF5nKY | Robosub 2026 \| Bruin Underwater Robotics Team Intro Video | https://www.youtube.com/watch?v=2wBjSPF5nKY | Same reason as above (2026 edition of the same intro-video format) |

## Selected for download (8 videos, within the 5-10 target)

yt_j5FzyxXezUM, yt_Wn_xIXYw9B0, yt_WVFAUVz8KUs, yt_FbCxjh5YnfE, yt_V-gOZzkITTU,
yt_mkRYTtIHUdo, yt_3fzhNAoAjaE, yt_3okykEDN3YE

The three long official RoboNation underwater-feed videos are downloaded as multiple
bounded sections (via `yt-dlp --download-sections`) rather than in full, given the 20GB
free-disk constraint on this machine — see `scripts/download_videos.py` and
`metadata/*.json` for exactly which sections were pulled from each.

## Post-download findings (what the footage actually turned out to be)

Downloading and visually inspecting the actual frames revealed the RoboNation official
streams are **broadcast productions, not raw single-camera underwater footage** — this
was not knowable from search results alone and materially changes each source's
immediate usefulness:

- **yt_j5FzyxXezUM (2022 Finals)**: every frame is a full broadcast composite — pool-deck
  wide shot as the base layer, with a smaller picture-in-picture underwater window
  (team name banner, e.g. "Carnegie Mellon University") plus text/logo overlays
  ("ROBOSUB 25TH", "COURSE ALPHA & BRAVO", robonation logo). The underwater content is
  real but occupies only the PiP sub-region (roughly the frame's right ~60%, upper
  ~65%) of a 1280x720 frame — not full-frame.
- **yt_Wn_xIXYw9B0 / yt_WVFAUVz8KUs (2026 Day 3 / Day 2 "Underwater Feed")**: these are a
  **6-camera grid mosaic**, each tile explicitly labeled by course/task
  (`A TORPEDOES`, `D TORPEDOES`, `A OCTAGON`, `D OCTAGON`, `A BINS`, `D BINS`,
  `B1/B2/C1/C2 GATE`, etc.) — a title card confirms "Underwater cameras provided in
  partnership with NIWC Pacific". ★ **One captured frame from `yt_Wn_xIXYw9B0_sec1`
  shows tiles explicitly labeled `A BINS` and `D BINS` with real bins props visible
  underwater** — direct visual confirmation that new, independent bins imagery exists
  in this source, beyond the single-source 22-instance baseline. Other captured frames
  (e.g. from `yt_WVFAUVz8KUs_sec1`) landed on an idle moment where all six tiles are
  blank placeholders — the section-timestamp-guessing approach (picking timestamps
  spread evenly across an 8-hour stream without watching it) inevitably lands on both
  active-run and idle moments; this is expected and honestly reflects the method's
  limits, not a pipeline bug.
- **yt_FbCxjh5YnfE (Palouse pool test)**: genuinely clean, full-frame, single-camera
  underwater footage of a real small AUV resting on a pool floor — no overlays, no PiP.
  The single highest immediate-use-value clip in this collection round precisely
  because it needs no further processing.
- **yt_mkRYTtIHUdo (Ohio State vlog)**: the one 34s segment the heuristic flagged as
  "underwater" is actually an **outdoor interview shot** (blue sky + a small underwater
  picture-in-picture inset elsewhere in frame) — the blue-channel-dominance heuristic
  was fooled by sky-blue, not water-blue. This is a documented limitation of the
  heuristic (see `scripts/detect_segments.py` docstring) and this source's one clip
  should be treated as noise, not real underwater content, in review.
- **yt_V-gOZzkITTU (Cornell 2017)** and **yt_3okykEDN3YE (KSU 2025 submission)**:
  0 underwater segments detected — consistent with their lower speculative scores (5, 6)
  above; the heuristic correctly excluded them rather than forcing inclusion.
- **yt_3fzhNAoAjaE (CMU tank)**: 1 segment detected (27s) but it falls below the 30s
  minimum clip floor, so no clip was extracted — video is real tank footage but too
  short after underwater-only filtering to yield a usable clip under this collection's
  policy.

**Implication for follow-up work**: the RoboNation grid/PiP frames are not directly
usable as-is for detector training (a naive crop would include broadcast graphics and,
in the grid case, five irrelevant tiles) — they require a follow-up cropping pass to the
specific labeled tile/inset region before annotation. This is flagged as human-review
follow-up work, not attempted automatically in this collection pass (out of scope for a
data-collection-only task, and doing it hastily risks introducing incorrect crops).
