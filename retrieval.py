"""Offline BM25 and reciprocal rank fusion. No model, network or API key."""
from collections import Counter
from math import log
import re

STOP = set("what when which how why does do did about or for a an the of in is are it i my to can and with you your on some common".split())


def terms(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def title(doc):
    return doc.splitlines()[0].removeprefix("Title: ")


class Search:
    def __init__(self, documents):
        self.documents = documents
        self.rows = []
        self.frequency = Counter()
        for doc in documents:
            tokens = terms((title(doc) + " ") * 3 + doc.split("\nSource:")[0])
            counts = Counter(tokens)
            self.rows.append((counts, len(tokens)))
            self.frequency.update(counts.keys())
        self.mean = sum(n for _, n in self.rows) / max(1, len(documents)) or 1

    def find(self, question, k=3):
        words = set(terms(question))
        weights = {w: log((len(self.rows) + 1) / (self.frequency[w] + .5))
                   for w in sorted(words) if self.frequency[w]}
        if not weights or k <= 0:
            return []
        scored = []
        for idx, (counts, n) in enumerate(self.rows):
            norm = 1.2 * (.25 + .75 * n / self.mean)
            score = sum(idf * counts[w] * 2.2 / (counts[w] + norm)
                        for w, idf in weights.items())
            if score:
                scored.append((-score, idx))
        return [self.documents[i] for _, i in sorted(scored)[:k]]


def fuse(vector, lexical, k):
    scores = Counter()
    for ranking in (vector, lexical):
        for rank, doc in enumerate(dict.fromkeys(ranking), 1):
            scores[doc] += 1 / (60 + rank)
    return [doc for doc, _ in scores.most_common(k)]


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    from corpus import DOCUMENTS

    index = Search(DOCUMENTS)
    if len(sys.argv) > 1:
        for doc in index.find(" ".join(sys.argv[1:])):
            print(title(doc), doc.splitlines()[-1])
    else:
        items = json.loads(Path(__file__).with_name("eval_questions.json").read_text())
        labeled = [q for q in items if q.get("source_title")]
        ranks = []
        for q in labeled:
            hits = [title(d) for d in index.find(q["question"])]
            ranks.append(hits.index(q["source_title"]) + 1 if q["source_title"] in hits else 0)
            print(q["id"], q["source_title"], ranks[-1] or "miss")
        print(f"Expected title in top 3: {sum(bool(r) for r in ranks)}/{len(labeled)}")
