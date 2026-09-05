"""Phrase-plus-stem matching machinery — cells 9 and 11 of the notebook."""

from __future__ import annotations

import re

from .text import _rx
from .vocab import (ANAT, COMPARTMENT, DIRECT, PAIRED, SIDE_ANTERIOR, SIDE_LATERAL,
                    SIDE_MEDIAL, SIDE_POSTERIOR, STEM_COLLATERAL, STEM_CRUCIATE,
                    STEM_FRACTURE, STEM_MENISCUS, STEM_OA_COMPARTMENT)

def _distance(clause: str, stem_rx: re.Pattern, qual_rx: re.Pattern, window: int = 55):
    """Characters from the nearest stem to the nearest qualifier, or None if none is near.

    Character windows rather than token windows, because word order differs: English
    puts the side before the noun, Greek and Bulgarian often after, and Turkish
    attaches it as a separate preceding adjective.

    A distance rather than a yes. Presence is enough to decide that a qualifier applies
    to a structure, but not enough to decide which of two qualifiers applies: a knee
    report says "anterior horn" and "posterior horn" constantly, so any window wide
    enough to catch a real side word also catches an unrelated one, and two rules that
    both answer "yes" cannot be told apart. Comparing how far away they are can.
    """
    best = None
    for m in stem_rx.finditer(clause):
        lo = max(0, m.start() - window)
        hi = min(len(clause), m.end() + window)
        for q in qual_rx.finditer(clause[lo:hi]):
            qs, qe = lo + q.start(), lo + q.end()
            d = 0 if qs < m.end() and qe > m.start() else \
                min(abs(m.start() - qe), abs(qs - m.end()))
            best = d if best is None else min(best, d)
    return best


def _near(clause: str, stem_rx: re.Pattern, qual_rx: re.Pattern, window: int = 55):
    """True if a stem match has a qualifier within `window` characters either side."""
    return _distance(clause, stem_rx, qual_rx, window) is not None
    return False

# concept -> (stem, side) pairs used in addition to the phrase lexicons above
STEM_RULES = {
    "ACL": (STEM_CRUCIATE, SIDE_ANTERIOR),
    "MCL": (STEM_COLLATERAL, SIDE_MEDIAL),
    "Medial Meniscus": (STEM_MENISCUS, SIDE_MEDIAL),
    "Lateral Meniscus": (STEM_MENISCUS, SIDE_LATERAL),
    "Medial OA": (STEM_OA_COMPARTMENT, SIDE_MEDIAL),
    "Lateral OA": (STEM_OA_COMPARTMENT, SIDE_LATERAL),
}

class _Matcher:
    """Phrase lexicon first, stem+side proximity as the fallback.

    Exposes `.search` so it drops into the same slot as a compiled pattern.
    """

    def __init__(self, phrase_rx, stem=None, side=None, window=55, contrary=None):
        self.phrase_rx = phrase_rx
        self.stem = stem
        self.side = side
        self.window = window
        self.contrary = contrary

    def search(self, clause):
        m = self.phrase_rx.search(clause)
        if m is not None and not self._wrong_side(clause):
            return m
        if self.stem is not None and _near(clause, self.stem, self.side, self.window):
            return self.stem.search(clause)
        return None

    def _wrong_side(self, clause):
        """True when the clause names the other member of this structure's pair.

        Some cues in the lexicon are side-blind by design: Greek separates the adjective
        from its noun ("cruciate and collateral ligaments"), so the bare adjective stem
        has to stand alone or the clause is lost. That stem then also matches the
        posterior cruciate and the lateral collateral, neither of which is a target here,
        and a positive outranks every negative in the scorer - so one PCL clause was
        enough to override an explicit "the ACL is normal".

        The test is proximity to the structure's own stem, not presence in the clause.
        "Posterior horn of the medial meniscus" appears in a large share of knee reports
        and says nothing about a cruciate; only a qualifier sitting beside the ligament
        word is one. A clause naming both sides keeps the match, because it does mention
        this target.
        """
        if self.contrary is None or self.stem is None:
            return False
        other = _distance(clause, self.stem, self.contrary, self.window)
        if other is None:
            return False
        own = _distance(clause, self.stem, self.side, self.window)
        # Not "is the other side mentioned" but "is it the nearer of the two". A clause
        # reading "tear of the posterior horn of the medial meniscus; the cruciate
        # ligaments are intact" mentions posterior, and under a presence test that was
        # enough to suppress the cruciate cue - which is the opposite of the intent,
        # since the clause does describe the ligaments. Ties go to keeping the match:
        # a clause naming both sides does mention this one.
        return own is None or other < own

# Which cue, if it sits beside the structure's stem, means the clause is about the other
# member of the pair. Only the two structures with a side-blind cue need one.
CONTRARY = {"ACL": SIDE_POSTERIOR, "MCL": SIDE_LATERAL}

ANAT_MATCH = {
    tgt: _Matcher(ANAT[tgt], *STEM_RULES[tgt], contrary=CONTRARY.get(tgt))
    for tgt in PAIRED
}
COMPARTMENT_MATCH = {
    "Medial OA": _Matcher(COMPARTMENT["Medial OA"], *STEM_RULES["Medial OA"]),
    "Lateral OA": _Matcher(COMPARTMENT["Lateral OA"], *STEM_RULES["Lateral OA"]),
    "PF OA": _Matcher(COMPARTMENT["PF OA"]),
}
DIRECT_MATCH = {
    tgt: _Matcher(_rx(rx.pattern, STEM_FRACTURE.pattern) if tgt == "Fracture" else rx)
    for tgt, rx in DIRECT.items()
}

