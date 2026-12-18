"""A tiny offline two-signal retriever for the synthetic help center."""

from collections import Counter
from math import log
import re


def tokens(text):
    for group in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text.lower()):
        yield from group
        yield from (group[i:i + 2] for i in range(len(group) - 1))


class HelpCenter:
    def __init__(self, rows):
        self.rows = {row["id"]: row for row in rows}
        self.counts = {}
        self.df = Counter()
        for doc, row in self.rows.items():
            terms = Counter(tokens(" ".join([row["title"], row["text"], *row["keywords"]])))
            self.counts[doc] = terms
            self.df.update(terms.keys())
        self.average = sum(c.total() for c in self.counts.values()) / len(rows)

    def bm25(self, terms, doc):
        counts = self.counts[doc]
        norm = 1.5 * (0.25 + 0.75 * counts.total() / self.average)
        return sum(
            log(1 + (len(self.rows) - self.df[t] + 0.5) / (self.df[t] + 0.5))
            * counts[t] * 2.5 / (counts[t] + norm)
            for t in terms if t in counts
        )

    def search(self, query, previous=""):
        """Only admit explicit domain matches or an identified follow-up."""
        terms = set(tokens(query))
        matches = {
            key: max((len(k) for k in doc["keywords"] if k in query), default=0)
            for key, doc in self.rows.items()
        }
        if not any(matches.values()) and previous in self.rows:
            return self.rows[previous]
        candidates = [key for key in matches if matches[key]]
        if not candidates:
            return None
        bigrams = {t for t in terms if len(t) == 2}
        lexical = sorted(candidates, key=lambda key: -self.bm25(terms, key))
        overlap = sorted(candidates, key=lambda key: -len(bigrams.intersection(self.counts[key])))
        # RRF avoids mixing raw scores with different scales. Long aliases break ambiguity.
        def score(key):
            return (matches[key], 1 / (61 + lexical.index(key)) + 1 / (61 + overlap.index(key)))

        return self.rows[max(candidates, key=score)]
