# Run with any service's venv, e.g.: venvs/visual/bin/python -m unittest test_discover
import gzip
import unittest
from io import BytesIO
from pathlib import Path

import brotli
from PIL import Image

from media import MAX_DECOMPRESSED, decompress, open_image
from modalities import MODALITIES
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
