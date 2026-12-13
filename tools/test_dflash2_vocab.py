"""Checks for the English and code DFlash2 proposal vocabulary."""
import struct
import unittest

from dflash2_vocab import ROOT, relevant


class Dflash2Vocabulary(unittest.TestCase):
    def test_filter(self):
        for token in ("\n    ", "\t", "}", "42", "printf()", " **", "someVar",
                      "get_item", "HTTP", " SQL", " →", "──", " π"):
            with self.subTest(token=token):
                self.assertTrue(relevant(token.encode(), False, set()))
        self.assertTrue(relevant(b" example", False, {"example"}))
        self.assertTrue(relevant(b" tokenizer", True, set()))
        for token in ("数据", "日本", "テスト", "Привет", "مرحبا", "🎯"):
            self.assertFalse(relevant(token.encode(), True, set()))
        for raw in (b"", b"\xc3", b"\x00", b"\xf0\x9f"):
            self.assertFalse(relevant(raw, True, set()))

    def test_shipped_ids(self):
        data = (ROOT / "data/dflash2_vocab_en_code.bin").read_bytes()
        ids = [v for v, in struct.iter_unpack("<i", data)]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertGreaterEqual(ids[0], 0)
        self.assertLess(ids[-1], 248320)
        self.assertTrue({248044, 248045, 248046, *range(248058, 248070)} <= set(ids))
        self.assertFalse(set(range(248047, 248058)) & set(ids))


if __name__ == "__main__":
    unittest.main()
