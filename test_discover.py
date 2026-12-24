# Run with any service's venv, e.g.: venvs/visual/bin/python -m unittest test_discover
import gzip
import subprocess
import sys
import unittest
from io import BytesIO
from pathlib import Path

import brotli
from PIL import Image

from batches import run_batch
from media import MAX_DECOMPRESSED, decompress, open_image
from modalities import MODALITIES, Text
from services import CORE_SHARE, SERVICES


class DecompressTest(unittest.TestCase):
    text = b"function setup() { createCanvas(400, 400); }"

    def test_plain_content_is_unchanged(self):
        self.assertEqual(decompress(self.text, None), self.text)

    def test_brotli_and_gzip(self):
        self.assertEqual(decompress(brotli.compress(self.text), "br"), self.text)
        self.assertEqual(decompress(gzip.compress(self.text), "gzip"), self.text)

    def test_zip_bombs_are_rejected(self):
        bomb = b"\0" * (MAX_DECOMPRESSED * 2)
        for compressed, encoding in [(brotli.compress(bomb), "br"), (gzip.compress(bomb), "gzip")]:
            self.assertLess(len(compressed), 1 << 20)
            with self.assertRaises(ValueError, msg=encoding):
                decompress(compressed, encoding)


class OpenImageTest(unittest.TestCase):
    def test_pixel_bombs_are_rejected(self):
        # Tiny on disk, 64M pixels when decoded
        buffer = BytesIO()
        Image.new("L", (8000, 8000)).save(buffer, "PNG")
        self.assertLess(len(buffer.getvalue()), 1 << 20)
        with self.assertRaises(Image.DecompressionBombError):
            open_image(buffer.getvalue())


class FakeModel:
    """Records what it's asked to encode, and fails on text containing "poison"."""
    def __init__(self):
        self.seen = []

    def encode(self, inputs, **_):
        self.seen.extend(inputs)
        if any("poison" in i["text"] for i in inputs):
            raise ImportError("poison")
        return [[1.0]] * len(inputs)

    encode_query = encode


def with_fake_model(modality):
    m = modality.__new__(modality)  # skips __init__, which loads the real model
    m.model = FakeModel()
    return m


class TextInputTest(unittest.TestCase):
    # A bare string that looks like a media link is downloaded by sentence-transformers
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_queries_are_never_bare_strings(self):
        for modality in MODALITIES:
            m = with_fake_model(modality)
            m.embed_query(self.url)
            self.assertEqual(m.model.seen, [{"text": self.url}], modality.name)

    def test_files_are_never_bare_strings_and_a_bad_one_is_skipped(self):
        m = with_fake_model(Text)
        rows = [{"content": c, "content_encoding": None} for c in (self.url.encode(), b"poison", b"gm")]
        embedded, failed = m.embed_rows(rows)
        self.assertEqual([row["content"] for row, _ in embedded], [self.url.encode(), b"gm"])
        self.assertEqual([row["content"] for row, _ in failed], [b"poison"])
        self.assertTrue(all(isinstance(i, dict) for i in m.model.seen))


class RunBatchTest(unittest.TestCase):
    @staticmethod
    def invert(items):
        return [1 / i for i in items]

    def test_only_bad_items_fail(self):
        done, failed = run_batch(self.invert, ["a", "b", "c"], [1, 0, 2])
        self.assertEqual(done, [("a", 1), ("c", 0.5)])
        self.assertEqual([row for row, _ in failed], ["b"])

    def test_raises_when_every_item_fails(self):
        with self.assertRaises(ZeroDivisionError):
            run_batch(self.invert, ["a", "b"], [0, 0])

    def test_one_bad_item_alone_is_skipped(self):
        done, failed = run_batch(self.invert, ["a"], [0])
        self.assertEqual((done, len(failed)), ([], 1))
        self.assertEqual(run_batch(self.invert, [], []), ([], []))


class RunPassTest(unittest.TestCase):
    def test_a_dead_pass_ends_the_process(self):
        code = """
import threading, time
from discover import run_pass
async def broken(): raise ValueError("pass died")
threading.Thread(target=run_pass, args=(broken(),)).start()
time.sleep(60)
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=50)
        self.assertEqual(result.returncode, 1)
        self.assertIn("ValueError: pass died", result.stderr)


class ServicesTest(unittest.TestCase):
    def test_every_service_has_requirements_and_every_modality_a_service(self):
        # The deploy workflow builds one venv per service from requirements/<service>.txt
        requirements = Path(__file__).parent / "requirements"
        self.assertEqual({p.stem for p in requirements.glob("*.txt")} - {"base"}, set(SERVICES))
        self.assertEqual({m.name for m in MODALITIES} | {"moderation"}, set(SERVICES))
        self.assertEqual(len(set(SERVICES.values())), len(SERVICES))
        self.assertEqual(set(CORE_SHARE), set(SERVICES))


if __name__ == "__main__":
    unittest.main()
