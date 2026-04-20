"""Cross-session speaker profiles.

A `Profile` is a named voice fingerprint persisted to disk. After each
session we take the per-cluster embeddings produced by `SpeakerEmbedder`
and ask `ProfileMatcher` to map raw cluster labels (`SPEAKER_00`) to
profile names (`Nick`). Unmatched clusters fall back to the regular
`Speaker N` numbering.

Storage: `models/profiles/profiles.json`. Voice biometrics — keep it out
of version control. The path is configurable via Settings so users on
shared machines can keep profiles in their home directory.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .embeddings import SpeakerEmbedder, cosine_similarity

logger = logging.getLogger(__name__)


# Default cosine-similarity thresholds. wespeaker-voxceleb-resnet34-LM
# typically lands self-matches above 0.6 and cross-speaker matches below
# 0.3 with clean ≥10s of audio. 0.40 is a conservative match threshold;
# margin protects against tied clusters.
DEFAULT_MATCH_THRESHOLD = 0.40
DEFAULT_MARGIN = 0.05

# A "raw" pyannote label looks like SPEAKER_00. We deliberately leave
# those alone in normalize_speaker_labels (when the matcher renames them
# to a profile name, we want the rename to win).
RAW_LABEL_RE = re.compile(r"^SPEAKER_\d+$")


@dataclass(slots=True)
class Profile:
    id: str
    name: str
    embedding: np.ndarray            # shape [D], L2-normalized
    enrolled_at: str = ""
    enrollment_seconds: float = 0.0
    notes: str = ""
    # Stats updated whenever this profile matches a new session cluster.
    last_matched_at: str = ""
    match_count: int = 0
    # Soft-history of recent embeddings (kept for future drift handling).
    history: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["embedding"] = [float(x) for x in self.embedding.tolist()]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        emb = np.asarray(d["embedding"], dtype=np.float32)
        return cls(
            id=d["id"],
            name=d["name"],
            embedding=emb,
            enrolled_at=d.get("enrolled_at", ""),
            enrollment_seconds=float(d.get("enrollment_seconds", 0.0)),
            notes=d.get("notes", ""),
            last_matched_at=d.get("last_matched_at", ""),
            match_count=int(d.get("match_count", 0)),
            history=list(d.get("history", [])),
        )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

class ProfileStore:
    """JSON-backed CRUD store for profiles. Thread-safe."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._profiles: dict[str, Profile] = {}
        self._lock = threading.RLock()
        self._load()

    # ------ persistence ------
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except Exception:
            logger.exception("could not parse profiles file %s", self.path)
            return
        for entry in data.get("profiles", []):
            try:
                p = Profile.from_dict(entry)
                self._profiles[p.id] = p
            except Exception:
                logger.exception("skipping malformed profile entry")

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "profiles": [p.to_dict() for p in self._profiles.values()],
            }
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(self.path)

    # ------ CRUD ------
    def list(self) -> list[Profile]:
        with self._lock:
            return list(self._profiles.values())

    def get(self, profile_id: str) -> Profile | None:
        with self._lock:
            return self._profiles.get(profile_id)

    def add(self, name: str, embedding: np.ndarray,
            *, enrollment_seconds: float = 0.0,
            notes: str = "") -> Profile:
        pid = uuid.uuid4().hex[:12]
        prof = Profile(
            id=pid, name=(name or "").strip() or "Unknown",
            embedding=_l2(embedding),
            enrolled_at=datetime.now().isoformat(timespec="seconds"),
            enrollment_seconds=float(enrollment_seconds),
            notes=notes,
        )
        with self._lock:
            self._profiles[pid] = prof
            self.save()
        logger.info("enrolled profile %s (%s)", pid, prof.name)
        return prof

    def delete(self, profile_id: str) -> bool:
        with self._lock:
            if profile_id not in self._profiles:
                return False
            del self._profiles[profile_id]
            self.save()
        logger.info("deleted profile %s", profile_id)
        return True

    def rename(self, profile_id: str, name: str) -> bool:
        clean = (name or "").strip()
        if not clean:
            return False
        with self._lock:
            p = self._profiles.get(profile_id)
            if p is None:
                return False
            p.name = clean
            self.save()
        return True

    def update_match_stats(self, profile_id: str) -> None:
        """Bump `last_matched_at` + `match_count` for a profile after a
        successful match. Persists immediately so stats survive crashes."""
        with self._lock:
            p = self._profiles.get(profile_id)
            if p is None:
                return
            p.match_count += 1
            p.last_matched_at = datetime.now().isoformat(timespec="seconds")
            self.save()


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass(slots=True, frozen=True)
class MatchDecision:
    raw_label: str
    profile_id: str | None
    profile_name: str | None
    similarity: float
    runner_up_similarity: float
    accepted: bool

    @property
    def display_label(self) -> str:
        """The label to apply downstream — profile name if accepted, else
        the original raw label (which `normalize_speaker_labels` then
        turns into 'Speaker N')."""
        if self.accepted and self.profile_name:
            return self.profile_name
        return self.raw_label


class ProfileMatcher:
    """Match diarization clusters to enrolled profiles."""

    def __init__(self, store: ProfileStore,
                 embedder: SpeakerEmbedder | None = None,
                 *, embedding_model: Path | None = None,
                 match_threshold: float = DEFAULT_MATCH_THRESHOLD,
                 margin: float = DEFAULT_MARGIN):
        if embedder is None and embedding_model is None:
            raise ValueError("need either embedder or embedding_model")
        self.store = store
        self.embedder = embedder or SpeakerEmbedder(embedding_model)
        self.match_threshold = float(match_threshold)
        self.margin = float(margin)

    def load(self) -> None:
        self.embedder.load()

    # --- main entry point ----------------------------------------------

    def match_clusters(
        self,
        cluster_embeddings: dict[str, np.ndarray],
    ) -> dict[str, MatchDecision]:
        """Decide a (profile_name | raw_label) for each cluster.

        Two-step bipartite-greedy assignment:
          1. For every (cluster, profile) pair compute cosine similarity.
          2. Repeatedly pick the highest similarity that's above the
             threshold and the per-cluster runner-up margin, lock it in,
             and remove that cluster + profile from further matching.

        Returns one MatchDecision per cluster. Profiles not picked are
        ignored; clusters not matched are returned with accepted=False.
        """
        decisions: dict[str, MatchDecision] = {}
        profiles = self.store.list()
        if not cluster_embeddings:
            return decisions
        if not profiles:
            for raw, _ in cluster_embeddings.items():
                decisions[raw] = MatchDecision(
                    raw_label=raw, profile_id=None, profile_name=None,
                    similarity=0.0, runner_up_similarity=0.0, accepted=False,
                )
            return decisions

        # Build the similarity matrix S[cluster][profile] = cosine.
        sims: dict[str, list[tuple[Profile, float]]] = {}
        for raw, emb in cluster_embeddings.items():
            row = [(p, cosine_similarity(emb, p.embedding)) for p in profiles]
            row.sort(key=lambda x: x[1], reverse=True)
            sims[raw] = row

        used_profiles: set[str] = set()
        # Greedy by best-available similarity.
        # (For 2-3 speakers this is identical to the optimal Hungarian
        # solution and is much simpler.)
        clusters_left = set(cluster_embeddings.keys())
        while clusters_left:
            best_raw, best_pair = None, None  # (profile, sim)
            best_runner_up = 0.0
            for raw in clusters_left:
                row = [(p, s) for p, s in sims[raw] if p.id not in used_profiles]
                if not row:
                    continue
                top_p, top_s = row[0]
                runner_up = row[1][1] if len(row) > 1 else 0.0
                if best_pair is None or top_s > best_pair[1]:
                    best_raw = raw
                    best_pair = (top_p, top_s)
                    best_runner_up = runner_up
            if best_raw is None or best_pair is None:
                break
            top_p, top_s = best_pair
            accepted = (
                top_s >= self.match_threshold
                and (top_s - best_runner_up) >= self.margin
            )
            decisions[best_raw] = MatchDecision(
                raw_label=best_raw,
                profile_id=top_p.id if accepted else None,
                profile_name=top_p.name if accepted else None,
                similarity=top_s,
                runner_up_similarity=best_runner_up,
                accepted=accepted,
            )
            clusters_left.discard(best_raw)
            if accepted:
                used_profiles.add(top_p.id)
                self.store.update_match_stats(top_p.id)

        # Anything still unmatched (no profiles left) gets a non-accepted
        # decision so the caller can leave the raw label alone.
        for raw in clusters_left:
            row = sims.get(raw, [])
            top_s = row[0][1] if row else 0.0
            decisions[raw] = MatchDecision(
                raw_label=raw, profile_id=None, profile_name=None,
                similarity=top_s, runner_up_similarity=0.0, accepted=False,
            )
        return decisions


def apply_matches(
    raw_turns: list[tuple[float, float, str]],
    decisions: dict[str, MatchDecision],
) -> list[tuple[float, float, str]]:
    """Rewrite raw cluster labels to display labels using `decisions`.

    Clusters with `accepted=True` get the profile name; everything else
    keeps its raw `SPEAKER_NN` label so downstream
    `normalize_speaker_labels` can turn it into `Speaker N`.
    """
    out = []
    for s, e, raw in raw_turns:
        d = decisions.get(raw)
        if d is not None and d.accepted and d.profile_name:
            out.append((s, e, d.profile_name))
        else:
            out.append((s, e, raw))
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return v.astype(np.float32, copy=False)
    return (v / n).astype(np.float32, copy=False)


def normalize_preserving_names(
    turns: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """Like `pipeline.align.normalize_speaker_labels`, but if a label is
    already a real name (anything that doesn't match `SPEAKER_\\d+`) we
    leave it alone. Only raw pyannote cluster labels get renumbered to
    'Speaker N'.

    This is what the pipelines should call after profile matching.
    """
    raw_mapping: dict[str, str] = {}
    used_indices: set[int] = set()
    out = []
    # First pass: figure out which indices are already taken by named
    # profiles that happen to look like 'Speaker N' (defensive — almost
    # never the case in practice but protects against weird names).
    for _ts, _te, lab in turns:
        if not RAW_LABEL_RE.match(lab):
            m = re.match(r"Speaker (\d+)", lab)
            if m:
                used_indices.add(int(m.group(1)))

    next_idx = 1
    def _alloc() -> int:
        nonlocal next_idx
        while next_idx in used_indices:
            next_idx += 1
        chosen = next_idx
        used_indices.add(chosen)
        next_idx += 1
        return chosen

    for ts, te, lab in turns:
        if RAW_LABEL_RE.match(lab):
            if lab not in raw_mapping:
                raw_mapping[lab] = f"Speaker {_alloc()}"
            out.append((ts, te, raw_mapping[lab]))
        else:
            out.append((ts, te, lab))
    return out
