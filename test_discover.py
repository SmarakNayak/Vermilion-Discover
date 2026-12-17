# Run with: venv/bin/python -m unittest test_discover
import gzip
import unittest
from io import BytesIO

import brotli
from PIL import Image

from discover import MAX_DECOMPRESSED, decompress, open_image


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


if __name__ == "__main__":
    unittest.main()
