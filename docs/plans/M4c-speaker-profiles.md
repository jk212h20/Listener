# M4c — Speaker profiles (cross-session voice identity)

**Goal**: enroll real people's voices once, then automatically label them
with their real names across all future sessions instead of anonymous
`Speaker 1`, `Speaker 2`.

**Effort**: ~3-4 hours.
**Adds**: profiles directory, embedding storage, enrollment UI.
**Doesn't fix**: turn boundary precision (that's M4a + M4b). This is
purely a labeling improvement.

Read `docs/plans/M4-diarization-quality.md` first for context.

## What it does

Currently every session ends with `Speaker 1` and `Speaker 2`. With
profiles enrolled:

1. User records 30 seconds of themselves saying anything → "Nick" profile
2. User records 30 seconds of Alice → "Alice" profile  
3. Future sessions: when finalize runs pyannote and gets clusters
   `SPEAKER_00`, `SPEAKER_01`, we compute each cluster's centroid
   embedding and compare against enrolled profiles. If cosine similarity
   to "Nick" is high enough, label that cluster "Nick".

Result: the saved transcript has `Nick:` and `Alice:` instead of
`Speaker 1:` and `Speaker 2:`. Unknown voices stay as `Speaker N`.

## Architecture

### Storage

Add `models/profiles/profiles.json` (or `~/.listener/profiles.json` —
prefer the project dir for now to keep everything in one tree):

```json
{
  "profiles": [
    {
      "id": "nick",
      "name": "Nick",
      "embedding": [0.012, -0.043, ...],   // 256-d float vector
      "enrolled_at": "2026-04-19T17:00:00",
      "enrollment_seconds": 32.4,
      "sample_clip": "models/profiles/clips/nick.wav"
    },
    ...
  ]
}
```

Use the **same wespeaker model pyannote already loads**
(`models/wespeaker-voxceleb-resnet34-LM/`) to extract embeddings. No new
model to download.

### Code layout

```
src/listener/diarize/
  profiles.py    # NEW — load/save profiles, extract embeddings, match
```

Public surface:

```python
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass
class Profile:
    id: str
    name: str
    embedding: np.ndarray   # shape [D]
    enrolled_at: str
    enrollment_seconds: float
    sample_clip: str | None = None


class ProfileStore:
    def __init__(self, path: Path):
        self.path = path
        self._profiles: list[Profile] = []
        self._load()

    def _load(self) -> None: ...
    def save(self) -> None: ...

    def list(self) -> list[Profile]: ...
    def add(self, profile: Profile) -> None: ...
    def delete(self, profile_id: str) -> None: ...
    def update_name(self, profile_id: str, name: str) -> None: ...


class ProfileMatcher:
    """Wraps wespeaker for embedding extraction + matching against profiles."""

    def __init__(self, embedding_model: Path, store: ProfileStore,
                 match_threshold: float = 0.40):
        ...

    def load(self) -> None: ...

    def embed_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Return mean L2-normalized embedding of `audio`."""

    def match_clusters(
        self,
        audio: np.ndarray,
        sr: int,
        turns: list[tuple[float, float, str]],
    ) -> dict[str, str]:
        """Given diarization turns, compute one embedding per raw cluster
        label and match each against the profile store. Returns a mapping
        {raw_cluster_label: display_name}, where display_name is the
        matched profile name or the original raw label if no match
        exceeds match_threshold.
        """
```

### Match algorithm (in `ProfileMatcher.match_clusters`)

1. Group turns by raw label: `{"SPEAKER_00": [(t0,t1), (t4,t5), ...], ...}`
2. For each cluster, concatenate the turn audio (skip turns shorter than
   0.5s — too noisy to embed reliably).
3. Compute embedding via wespeaker; L2-normalize.
4. For each profile, compute cosine similarity to the cluster embedding.
5. If best similarity ≥ `match_threshold` AND best - second_best ≥ 0.05
   (avoid ambiguous matches), label cluster with that profile's name.
   Else leave as the raw label (which `normalize_speaker_labels` will
   turn into `Speaker N`).
6. **Bipartite resolution**: if two clusters both want the same profile,
   give it to the one with higher similarity; the other reverts to
   `Speaker N`.

### Threshold tuning

Cosine threshold of 0.40 is a reasonable starting point for wespeaker
voxceleb-resnet34-LM. After enrolling a few profiles, log the
"matched: X (sim=0.XX)" decision for every cluster on every finalize so
you can see what's happening and adjust.

## Where it plugs in

In `pipeline/batch.py:run_batch()` and `pipeline/live.py:_post_diarize()`:

```python
# After raw_turns from pyannote, before normalize_speaker_labels:
matcher = ProfileMatcher(
    embedding_model=settings.pyannote_embedding,
    store=ProfileStore(settings.profiles_path),
)
matcher.load()
mapping = matcher.match_clusters(audio, sample_rate, raw_turns)
# Apply mapping: rewrite raw cluster labels to profile names where matched.
named_turns = [(s, e, mapping.get(spk, spk)) for s, e, spk in raw_turns]

# Then run normalize_speaker_labels — but it should now PRESERVE the
# named ones and only renumber the still-anonymous SPEAKER_NN labels.
turns = normalize_speaker_labels_preserving_names(named_turns)
```

Need a tweak to `normalize_speaker_labels` (in `pipeline/align.py`) so it
doesn't renumber labels that look like real names — only labels matching
`SPEAKER_\d+` get the `Speaker N` treatment.

## Enrollment UX

### REST endpoints (in `web/app.py`)

```
GET    /api/profiles                       → list
POST   /api/profiles                       → create from raw audio + name
DELETE /api/profiles/{id}                  → delete
PATCH  /api/profiles/{id}     body={name}  → rename
POST   /api/profiles/from-session          → enroll from a past session's clip
       body = {session_id, speaker_label, name}
```

The "from-session" endpoint is the killer feature: after a session is
saved, the user clicks "this is Nick" next to a `Speaker 1` segment, types
"Nick", and we extract that cluster's audio (concat all `Speaker 1` turn
ranges from `audio.wav`), embed it, and store as the Nick profile. No
separate enrollment recording needed.

### UI (in `static/app.js` + `templates/index.html`)

Two additions:

1. **Profiles panel** — accessible via a button in the sidebar header
   ("People" or a small avatar icon next to "+ New Session"). Shows the
   list of enrolled profiles with name + delete button + (optionally) a
   small play button to hear the enrollment clip.

2. **In-session inline rename** — in the review pane, next to each
   speaker name in segment cards, a small pencil icon. Click it →
   inline input; submit → POST to `/api/profiles/from-session` with
   `{session_id: current, speaker_label: "Speaker 1", name: "Nick"}`.
   Toast: "Profile saved — future sessions will recognize Nick".
   Note: the *current* session's labels don't change (they were already
   computed without profiles); only future sessions benefit. Optionally
   re-run match on the current session and update the displayed labels.

## Tests

Add `tests/test_profiles.py`:

1. `test_profile_store_roundtrip` — add profiles, save, load, verify
   embeddings preserved exactly (numpy → list → numpy).
2. `test_profile_store_delete` — add 3, delete middle, verify others
   intact.
3. `test_matcher_unknown_below_threshold` — match against random
   embedding, similarity should be low, returns raw label unchanged.
4. `test_matcher_known_above_threshold` — embed the same audio twice,
   similarity should be ~1.0, returns matched name.
5. `test_matcher_bipartite_resolution` — two clusters both close to
   same profile; the closer one wins, the other reverts.
6. (slow) `test_matcher_two_speakers_fixture` — use
   `tests/fixtures/two_speakers.wav`, enroll Samantha from the first
   half, verify the second-half Samantha cluster matches; verify Daniel
   does NOT match Samantha.

## Storage / privacy

These profiles are voice biometrics. Treat with care:
- Store in project `models/profiles/` by default; document this in the
  README so users know.
- Add `models/profiles/` to `.gitignore` so embeddings never end up
  committed.
- `models/profiles/clips/` is optional — only stored if user opts in
  during enrollment ("save sample for verification"). Default off.
- Add an "export" button in the profiles panel that downloads
  `profiles.json` for backup, and an "import" that restores from a
  backup. Lets users move profiles between machines.

## Risks & gotchas

- **Cluster contamination**: if pyannote merges two real people into one
  cluster, the cluster centroid will be a midpoint embedding that matches
  neither profile well. The bipartite + threshold + margin checks help,
  but the user will see an unmatched `Speaker N` and need to relabel
  manually. That's fine; just don't promise perfect.
- **Embedding drift**: wespeaker embeddings change a bit if you re-enroll
  the same person from different audio (different room, mic, mood).
  Consider letting users enroll multiple clips per profile and storing
  the average — but v1 single-clip is fine.
- **Speaker count constraints**: when known, passing `min_speakers`/
  `max_speakers` to pyannote helps clustering; profiles can suggest a
  reasonable lower bound (e.g. if Nick is enrolled and his voice is in
  the audio, `min_speakers >= 1`). Don't over-engineer this for v1.

## Order of operations

This plan assumes M3 is done (it is). It does NOT depend on M4a or M4b.
You can implement M4c independently. But:

- If M4b is done first, the per-cluster embeddings will use slightly more
  precise cluster boundaries, which is mildly better.
- If M4a is done first, smoothed turns mean fewer fragmented clusters
  → cleaner profile matching.

Both interactions are positive but small. Do M4c whenever you want it.

## Out of scope

- Continuous learning ("update Nick's profile every time we see him").
  Maybe later, but careful about drift / confused-state contamination.
- Active speaker change detection during a session ("oh, that's Alice
  joining now") — would need live diarization, which we deliberately
  removed in M3.

## Definition of done

- [ ] `src/listener/diarize/profiles.py` implemented; tests pass.
- [ ] REST endpoints in `web/app.py`.
- [ ] Profiles panel in sidebar; per-segment rename in review pane.
- [ ] Wired into `pipeline/batch.py` and `pipeline/live.py:_post_diarize()`.
- [ ] After enrolling 2 profiles, a fresh session correctly labels both
      speakers by name.
