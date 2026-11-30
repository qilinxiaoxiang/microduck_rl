"""Who called (R19 b): the faces of the people who call Mochi, kept on disk across calls, brain restarts and reboots,
and the answer at each look whether the face is a remembered caller or someone new.

There is no enrolment step. Every name-call look that embeds the caller's face (namecall_look.py, facefind
want_embedding(1)) hands that one 512-d ArcFace embedding to CallerFaces.observe(), which

1. scores it (cosine) against the face centroid of every person in the store;
2. best score >= MATCH_COS: "same", the sample joins that person and the centroid is recomputed;
   otherwise "new": a new person is created from this one sample;
3. returns person id, "same"/"new", the best score (and the runner-up) and whether the person is the owner candidate.

The owner candidate is the first person this store ever created (the duck's first caller), or the enrolled owner
(pet/identity enrol_face, kind 'owner') when there is one. No name is invented: persons are p<id>.

Store: pet/identity/memory.py FamiliarityMemory (SQLite, numpy only at import; sklearn is imported only inside
consolidate(), so the online path here is cheap on the A7Z: a few hundred dot products and one small INSERT per look).
The samples are written assigned to their person, so pet/identity's nightly consolidate() (clustering, fragment merge,
per-person cap of 200 vectors) can run on a copy on the Mac and the online match follows its merges through resolve().

Threshold MATCH_COS 0.40 is pet/identity's face value: whois.CUES["face"].match_cos 0.40 (cosine at which same and
different are equally likely) and memory.MemoryConfig.single_cos["face"] 0.40, from the buffalo_sc bench
(pet/identity/README.md, 2026-10-26: own augmented copies >= 0.92, different people <= 0.22). It is not tuned on
faces seen from the robot's low camera.

Rounds (R21): pick_round_caller() tells which face in a frame is this round's caller (or 'unsure' when two fit),
for R20's return-time look.

Path: DEFAULT_PATH (~/duck-state/caller_faces.sqlite, the duck user's home, so it survives a reboot unlike /tmp),
overridden by $NAMECALL_FACES_DB or the path argument.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

MATCH_COS = 0.40
DEFAULT_PATH = os.path.expanduser("~/duck-state/caller_faces.sqlite")
TAG = "namecall"

META = """CREATE TABLE IF NOT EXISTS namecall_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"""


def store_path(path=None):
    return path or os.environ.get("NAMECALL_FACES_DB") or DEFAULT_PATH


class CallerFaces:
    def __init__(self, path=None, match_cos=MATCH_COS):
        from pet.identity.memory import FamiliarityMemory
        self.path = store_path(path)
        self.mem = FamiliarityMemory(self.path)
        self.mem.db.executescript(META)
        self.match_cos = float(match_cos)

    def close(self):
        self.mem.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _meta(self, key):
        row = self.mem.db.execute("SELECT value FROM namecall_meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def owner_candidate(self):
        """The enrolled owner if any, else the first person this store created (followed through merges), else None."""
        oid = self.mem.owner_id()
        if oid is not None:
            return oid
        v = self._meta("owner_candidate")
        return None if v is None else self.mem.resolve(int(v))

    def people(self):
        return [p["id"] for p in self.mem.persons()]

    def scores(self, vector):
        v = np.asarray(vector, np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        return v, {pid: float(c @ v) for pid, c in self.mem.centroids("face").items()}

    def observe(self, t, vector, quality=1.0, store=True):
        """One look's face embedding -> dict(person, match 'same'|'new', score, second, owner_candidate, people).
        score is the best cosine to a stored person (None for the first face ever). store=False (a look whose caller
        is unsure, R21) only matches: nothing is added, and an unmatched face gives person None, match 'new'."""
        v, sc = self.scores(vector)
        ranked = sorted(sc.items(), key=lambda kv: -kv[1])
        best = ranked[0] if ranked else (None, None)
        second = ranked[1][1] if len(ranked) > 1 else None
        db = self.mem.db
        if not store:
            same = best[0] is not None and best[1] >= self.match_cos
            pid = self.mem.resolve(best[0]) if same else None
            return dict(person=pid, name=None if pid is None else f"p{pid}", match="same" if same else "new",
                        score=None if best[1] is None else round(best[1], 4),
                        second=None if second is None else round(second, 4), match_cos=self.match_cos,
                        owner_candidate=pid is not None and pid == self.owner_candidate(),
                        people=len(self.people()), store=self.path, stored=False)
        if best[0] is not None and best[1] >= self.match_cos:
            pid, match = self.mem.resolve(best[0]), "same"
        else:
            pid, match = self.mem._new_person(float(t)), "new"
            if self._meta("owner_candidate") is None:
                db.execute("INSERT INTO namecall_meta(key, value) VALUES ('owner_candidate', ?)", (str(pid),))
        sid = db.execute("INSERT INTO samples(t, modality, vector, quality, provisional_id, track) "
                         "VALUES (?, 'face', ?, ?, ?, ?)",
                         (float(t), v.astype(np.float32).tobytes(), float(quality), f"{TAG}:{match}",
                          f"{TAG}:{float(t):.3f}")).lastrowid
        self.mem._assign([sid], pid)
        self.mem._update_centroid(pid, "face")
        db.commit()
        owner = self.owner_candidate()
        return dict(person=pid, name=f"p{pid}", match=match,
                    score=None if best[1] is None else round(best[1], 4),
                    second=None if second is None else round(second, 4),
                    match_cos=self.match_cos, owner_candidate=(pid == owner), people=len(self.people()),
                    store=self.path, stored=True)


def observe_once(vector, t=None, path=None, match_cos=MATCH_COS, quality=1.0, store=True):
    """Open the store, observe one face, close (one look = one process on the A7Z)."""
    with CallerFaces(path, match_cos) as cf:
        return cf.observe(time.time() if t is None else t, vector, quality, store=store)


def _unit(v):
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def pick_round_caller(faces, caller_embedding, match_cos=MATCH_COS):
    """R21, for R20's return-time look: which of the faces in one frame is this round's caller.

    faces: a list of face dicts (facefind's result["faces"]; each needs "embedding", faces without one are skipped);
    caller_embedding: the round's caller embedding (/tmp/duck_caller.json "embedding" of the same round).
    Returns dict(status, index, face, score, scores):
      'caller' - exactly one face scores >= match_cos: index/face is the caller;
      'unsure' - two or more faces score >= match_cos (index/face None: do not guess);
      'none'   - no face fits (the caller is not in view, or no face was embedded, or no caller embedding).
    scores lists the cosine of every face (None where it had no embedding), in the order given."""
    out = dict(status="none", index=None, face=None, score=None, scores=[], match_cos=match_cos)
    if caller_embedding is None or not faces:
        out["scores"] = [None] * len(faces or [])
        return out
    c = _unit(caller_embedding)
    scores = [None if f.get("embedding") is None else round(float(_unit(f["embedding"]) @ c), 4) for f in faces]
    out["scores"] = scores
    fit = [i for i, s in enumerate(scores) if s is not None and s >= match_cos]
    if len(fit) == 1:
        i = fit[0]
        out.update(status="caller", index=i, face=faces[i], score=scores[i])
    elif len(fit) > 1:
        out.update(status="unsure", score=max(scores[i] for i in fit))
    return out
