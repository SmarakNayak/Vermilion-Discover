# Reading inscription content: decompression, images, SVGs, videos and audio.
import tempfile
import zlib
from io import BytesIO

import brotli
import numpy as np
import resvg_py
import soundfile
from PIL import Image
from torchcodec.decoders import AudioDecoder

# Largest decompressed content read. The largest inscription is about 4 MB and code compresses
# around 4-6x, so this covers real content, while a zip bomb stops here.
MAX_DECOMPRESSED = 32 * 1024 * 1024
# The image equivalent: a small file can declare an enormous pixel count. Pillow raises past twice
# this, about 7,000 x 7,000; inscriptions are far smaller.
Image.MAX_IMAGE_PIXELS = 25_000_000
# Clipstral works at native resolution, so cost grows with pixels: cap the long side
IMAGE_MAX_SIDE = 448
# Long side plain SVGs are rasterised to
SVG_SIDE = 512
# Audio is decoded to what WeMM embeds: mono at 16 kHz, up to its own 360-second limit, which
# also bounds the decoded size
AUDIO_RATE = 16000
AUDIO_MAX_SECONDS = 360


def decompress(content, content_encoding):
    """Decompresses brotli or gzip content, reading at most MAX_DECOMPRESSED bytes: a few
    compressed kilobytes can expand to gigabytes (a zip bomb). Raises past the limit."""
    if content_encoding == "br":
        out = brotli.Decompressor().process(content, output_buffer_limit=MAX_DECOMPRESSED + 1)
    elif content_encoding == "gzip":
        out = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(content, MAX_DECOMPRESSED + 1)
    else:
        return content
    if len(out) > MAX_DECOMPRESSED:
        raise ValueError(f"decompresses past {MAX_DECOMPRESSED} bytes")
    return out


def cap(image):
    if max(image.size) > IMAGE_MAX_SIDE:
        image = image.copy()
        image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE), Image.LANCZOS)
    return image


def open_image(binary):
    image = Image.open(BytesIO(binary))
    image.load()
    return cap(image.convert("RGB"))


def rasterise_svg(binary):
    """A plain SVG as an image. resvg never fetches external resources. A tiny first render
    gives the aspect ratio, so the long side comes out at SVG_SIDE whatever the declared size."""
    svg = binary.decode("utf-8")
    probe = Image.open(BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=svg, width=16))))
    width, height = probe.size
    size = {"width": SVG_SIDE} if width >= height else {"height": SVG_SIDE}
    image = Image.open(BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=svg, background="#ffffff", **size))))
    return cap(image.convert("RGB"))


def to_image(kind, content):
    """An image or plain SVG as an image. Raises if it can't be decoded."""
    if kind == "image":
        return open_image(content)
    image = rasterise_svg(content)
    # A uniform render means resvg drew nothing (unsupported features or an empty canvas)
    if np.asarray(image).std() < 1:
        raise ValueError("SVG rendered blank")
    return image


def video_file(content_type, content):
    """A temporary file holding a video: video decoders read files, and the suffix names the
    container format. Use it as a context manager."""
    suffix = "." + content_type.split("/")[1].split(";")[0]
    f = tempfile.NamedTemporaryFile(suffix=suffix)
    f.write(content)
    f.flush()
    return f


def audio_file(content):
    """A temporary 16 kHz mono WAV file holding audio content, up to AUDIO_MAX_SECONDS. Raises if
    the audio can't be decoded or is empty. Use it as a context manager."""
    decoder = AudioDecoder(content, sample_rate=AUDIO_RATE, num_channels=1)
    wave = decoder.get_samples_played_in_range(0, AUDIO_MAX_SECONDS).data[0].numpy()
    if not wave.size:
        raise ValueError("audio decoded empty")
    f = tempfile.NamedTemporaryFile(suffix=".wav")
    soundfile.write(f, wave, AUDIO_RATE, format="WAV")
    f.flush()
    return f
