"""
The only SuggestionEvidenceSink for now: counts how many suggestions were grounded and why the others were not.
It keeps no source, draft or doc text, so nothing it holds can leak.
"""

from app.schemas.grounding import EvidenceCounts, GroundingResult


class CountingEvidenceSink:
    def __init__(self) -> None:
        self.counts = EvidenceCounts()

    def record(self, result: GroundingResult) -> None:
        if result.grounded:
            self.counts.grounded += 1
        else:
            self.counts.ungrounded += 1
        for reason in result.reasons:
            self.counts.reasons[reason] = self.counts.reasons.get(reason, 0) + 1
