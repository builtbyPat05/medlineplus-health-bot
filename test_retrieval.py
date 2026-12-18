import unittest
from retrieval import Search, fuse
from corpus import DOCUMENTS


class RetrievalTests(unittest.TestCase):
    def test_corpus(self):
        self.assertEqual(len(DOCUMENTS), 1013)
        self.assertTrue(Search(DOCUMENTS).find("A1C")[0].startswith("Title: A1C\n"))

    def test_no_evidence(self):
        idx = Search(DOCUMENTS[:3])
        for text in ("", "what is the", "xyzzy123"):
            self.assertEqual(idx.find(text), [])

    def test_rank_consensus(self):
        self.assertEqual(fuse(["a", "b"], ["c", "b"], 2), ["b", "a"])

    def test_duplicates_and_empty_lists(self):
        self.assertEqual(fuse([], ["a", "a", "b"], 5), ["a", "b"])
        self.assertEqual(fuse([], [], 3), [])

    def test_title_weight(self):
        items = ["Title: One\nSummary: target", "Title: Target\nSummary: One"]
        self.assertEqual(Search(items).find("TARGET!", 1), [items[1]])
