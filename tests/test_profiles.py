"""Tests for cross-session profile storage + matching.

Pure / fast — no pyannote model loads. Embeddings are synthesized.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from listener.diarize.profiles import (
    DEFAULT_MATCH_THRESHOLD,
    Profile,
    ProfileMatcher,
    ProfileStore,
    apply_matches,
    normalize_preserving_names,
)


# ---------- Synthesized embeddings ----------------------------------------

def _emb(seed: int, dim: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    v = rng.standard_normal(dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return (v / n) if n else v


# ---------- ProfileStore --------------------------------------------------

def test_store_add_list_get(tmp_path: Path):
    s = ProfileStore(tmp_path / "p.json")
    p = s.add("Nick", _emb(1), enrollment_seconds=30.0)
    assert p.id and p.name == "Nick"
    assert s.get(p.id) is p
    assert [pp.name for pp in s.list()] == ["Nick"]


def test_store_persists_to_disk(tmp_path: Path):
    f = tmp_path / "p.json"
    s = ProfileStore(f)
    p = s.add("Alice", _emb(2))
    # Reload in a fresh store; should round-trip.
    s2 = ProfileStore(f)
    loaded = s2.get(p.id)
    assert loaded is not None and loaded.name == "Alice"
    assert np.allclose(loaded.embedding, p.embedding)


def test_store_delete(tmp_path: Path):
    s = ProfileStore(tmp_path / "p.json")
    p1 = s.add("A", _emb(1))
    p2 = s.add("B", _emb(2))
    p3 = s.add("C", _emb(3))
    assert s.delete(p2.id) is True
    assert {x.name for x in s.list()} == {"A", "C"}
    # Delete non-existent → False, no crash.
    assert s.delete("nope") is False
    # Survives reload.
    s2 = ProfileStore(s.path)
    assert {x.name for x in s2.list()} == {"A", "C"}
    assert s2.get(p1.id) is not None
    assert s2.get(p3.id) is not None


def test_store_rename(tmp_path: Path):
    s = ProfileStore(tmp_path / "p.json")
    p = s.add("Old", _emb(1))
    assert s.rename(p.id, "New") is True
    assert s.get(p.id).name == "New"
    # Empty rename rejected.
    assert s.rename(p.id, "   ") is False
    assert s.get(p.id).name == "New"


def test_store_update_match_stats(tmp_path: Path):
    s = ProfileStore(tmp_path / "p.json")
    p = s.add("Nick", _emb(1))
    assert p.match_count == 0
    s.update_match_stats(p.id)
    s.update_match_stats(p.id)
    assert s.get(p.id).match_count == 2
    assert s.get(p.id).last_matched_at != ""


def test_corrupt_file_loads_empty(tmp_path: Path):
    f = tmp_path / "p.json"
    f.write_text("{ this is not json")
    s = ProfileStore(f)
    assert s.list() == []


# ---------- ProfileMatcher ------------------------------------------------

def _matcher_with_profiles(tmp_path: Path,
                            profiles: list[tuple[str, np.ndarray]]):
    store = ProfileStore(tmp_path / "p.json")
    for name, emb in profiles:
        store.add(name, emb)
    # Provide a stub embedder so we don't need the wespeaker model.
    class _StubEmbedder:
        def load(self): pass
    m = ProfileMatcher(store, embedder=_StubEmbedder())
    return store, m


def test_matcher_no_profiles_returns_unaccepted(tmp_path: Path):
    store, m = _matcher_with_profiles(tmp_path, [])
    decisions = m.match_clusters({"SPEAKER_00": _emb(1)})
    assert "SPEAKER_00" in decisions
    assert decisions["SPEAKER_00"].accepted is False


def test_matcher_known_above_threshold(tmp_path: Path):
    nick = _emb(42)
    store, m = _matcher_with_profiles(tmp_path, [("Nick", nick)])
    # Same exact vector → similarity 1.0 → matched.
    decisions = m.match_clusters({"SPEAKER_00": nick})
    d = decisions["SPEAKER_00"]
    assert d.accepted is True
    assert d.profile_name == "Nick"
    assert d.similarity > 0.99
    # Stats bumped.
    assert store.list()[0].match_count == 1


def test_matcher_unknown_below_threshold(tmp_path: Path):
    store, m = _matcher_with_profiles(tmp_path, [("Nick", _emb(1))])
    # Use an orthogonal-ish embedding from a different RNG seed.
    decisions = m.match_clusters({"SPEAKER_00": _emb(99999)})
    d = decisions["SPEAKER_00"]
    assert d.accepted is False
    # No profile name attached.
    assert d.profile_name is None


def test_matcher_bipartite_resolution(tmp_path: Path):
    """Two clusters both close to the same profile: only the closer one
    wins; the other reverts (no double-naming)."""
    nick = _emb(7)
    # Two clusters: identical to nick, and a slightly perturbed nick.
    perturbed = nick + 0.10 * _emb(8)
    perturbed = perturbed / np.linalg.norm(perturbed)
    store, m = _matcher_with_profiles(tmp_path, [("Nick", nick)])
    decisions = m.match_clusters({
        "SPEAKER_00": perturbed.astype(np.float32),
        "SPEAKER_01": nick,
    })
    accepted = [d for d in decisions.values() if d.accepted]
    assert len(accepted) == 1
    # The exact match must be the winner.
    assert decisions["SPEAKER_01"].accepted is True
    assert decisions["SPEAKER_00"].accepted is False


def test_matcher_margin_rejects_ambiguous(tmp_path: Path):
    """If two profiles are nearly tied, neither should win."""
    nick = _emb(11)
    alice = _emb(12)
    # Mid-vector: nearly equidistant from both nick and alice.
    avg = (nick + alice)
    avg = (avg / np.linalg.norm(avg)).astype(np.float32)
    store, m = _matcher_with_profiles(tmp_path, [("Nick", nick), ("Alice", alice)])
    decisions = m.match_clusters({"SPEAKER_00": avg})
    d = decisions["SPEAKER_00"]
    # Either similarity is below threshold OR margin too small → no match.
    if d.similarity >= DEFAULT_MATCH_THRESHOLD:
        assert (d.similarity - d.runner_up_similarity) < 0.05 or not d.accepted


# ---------- apply_matches + normalize_preserving_names --------------------

def test_apply_matches_rewrites_accepted_only():
    from listener.diarize.profiles import MatchDecision

    decisions = {
        "SPEAKER_00": MatchDecision("SPEAKER_00", "p1", "Nick", 0.7, 0.2, True),
        "SPEAKER_01": MatchDecision("SPEAKER_01", None, None, 0.3, 0.2, False),
    }
    turns = [(0.0, 1.0, "SPEAKER_00"), (1.0, 2.0, "SPEAKER_01"),
             (2.0, 3.0, "SPEAKER_00")]
    out = apply_matches(turns, decisions)
    assert [t[2] for t in out] == ["Nick", "SPEAKER_01", "Nick"]


def test_normalize_preserving_names_renumbers_only_raw():
    turns = [(0.0, 1.0, "Nick"), (1.0, 2.0, "SPEAKER_03"),
             (2.0, 3.0, "Nick"), (3.0, 4.0, "SPEAKER_07")]
    out = normalize_preserving_names(turns)
    labels = [t[2] for t in out]
    assert labels[0] == "Nick"
    assert labels[2] == "Nick"
    # Raw labels become Speaker N (avoiding collision with any existing
    # `Speaker N` names — none here, so it starts at 1).
    assert labels[1].startswith("Speaker ")
    assert labels[3].startswith("Speaker ")
    assert labels[1] != labels[3]


def test_normalize_avoids_collision_with_named_speaker_n():
    """Edge case: someone literally named their profile 'Speaker 1'.
    The auto-numbering must skip that index."""
    turns = [(0.0, 1.0, "Speaker 1"), (1.0, 2.0, "SPEAKER_00")]
    out = normalize_preserving_names(turns)
    assert out[0][2] == "Speaker 1"
    assert out[1][2] != "Speaker 1"
    assert out[1][2].startswith("Speaker ")


def test_profile_to_dict_roundtrip():
    e = _emb(5)
    p = Profile(id="x", name="Y", embedding=e,
                enrolled_at="2026-01-01T00:00:00", enrollment_seconds=12.5,
                match_count=3, last_matched_at="2026-02-01T00:00:00")
    d = p.to_dict()
    p2 = Profile.from_dict(d)
    assert p2.id == p.id and p2.name == p.name
    assert np.allclose(p2.embedding, p.embedding)
    assert p2.match_count == 3
