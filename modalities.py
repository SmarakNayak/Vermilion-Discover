# Search modalities: each has its own model, its own embeddings table, and says which content it
# embeds and how. The passes in discover.py are written once and run every modality the same way.
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from batches import run_batch
from media import audio_file, decompress, open_image, to_image, video_file


def as_text(text):
    """Marks a string as text for encode(). Given a bare string, sentence-transformers downloads it if
    it looks like a link to an image, audio or video, and opens it if it's the path of one. Text from
    inscriptions and search queries must always go through here."""
    return {"text": text}


class Visual:
    """What inscriptions look like: images, plain SVGs and videos, and bun's screenshots of HTML
    and recursive SVGs. Clipstral embeds them and text queries into one 1024-dimension space."""
    name = "visual"
    dim = 1024
    # The repo ships its own model code, so it runs with trust_remote_code: pinned to a reviewed
    # commit so that code can't change under us
    model_id = "mistralai/Mistral-Multimodal-Embed-1B"
    model_revision = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
    # Content embedded from its own bytes, as SQL over content c and its first inscription o.
    # Recursive SVGs load other inscriptions, so only bun's screenshot shows them.
    content_filter = """(c.content_type like 'video/%'
        or (c.content_type like 'image/%' and (c.content_type not like 'image/svg%' or o.is_recursive is not true)))"""
    # Content it couldn't embed falls back to the screenshot of its first inscription
    screenshots = True
    # Searched through an HNSW index
    hnsw = True
    # Its searches blend in BM25 keyword matches (discover.py)
    keywords = False
    batch = 8

    def __init__(self):
        self.model = SentenceTransformer(self.model_id, revision=self.model_revision, trust_remote_code=True)

    def embed_rows(self, rows):
        """(embedded, failed) for content rows: embedded is [(row, vector)], failed is [(row, error)]."""
        embedded, failed, images, image_rows = [], [], [], []
        for row in rows:
            try:
                content = decompress(row["content"], row["content_encoding"])
                if row["content_type"].startswith("video/"):
                    with video_file(row["content_type"], content) as f:
                        embedded.append((row, self.model.encode(f.name)))
                else:
                    kind = "svg" if row["content_type"].startswith("image/svg") else "image"
                    images.append(to_image(kind, content))
                    image_rows.append(row)
            except Exception as e:
                failed.append((row, e))
        done, bad = run_batch(self.embed_images, image_rows, images)
        return embedded + done, failed + bad

    def embed_images(self, images):
        out = [self.model.encode(images[i:i + self.batch]) for i in range(0, len(images), self.batch)]
        return np.concatenate(out) if out else np.empty((0, self.dim), dtype=np.float32)

    def embed_query(self, text):
        return self.model.encode([as_text(text)])[0]

    def embed_uploaded_image(self, binary):
        return self.embed_images([open_image(binary)])[0]


class Audio:
    """What inscriptions sound like: recorded audio files. WeMM-Omni-9B embeds them and text queries
    into one 4,096-dimension space; it understands speech as well as music and sound."""
    name = "audio"
    dim = 4096
    # The repo ships its own model code, so it runs with trust_remote_code: pinned to a reviewed
    # commit so that code can't change under us
    model_id = "tencent/WeMM-Embedding-Omni-9B"
    model_revision = "933e6effc473c65757727bc549102b4d4a275a27"
    # Formats that hold recorded sound; MIDI and tracker formats describe notes instead
    content_filter = """split_part(c.content_type, ';', 1) in
        ('audio/mpeg', 'audio/ogg', 'audio/opus', 'audio/wav', 'audio/x-wav', 'audio/flac',
         'audio/x-m4a', 'audio/mp4', 'audio/aac', 'audio/webm')"""
    screenshots = False
    # pgvector indexes at most 4,000 dimensions. There are only about 1,500 audio files, so an
    # exact scan is fast anyway.
    hnsw = False
    keywords = False

    def __init__(self):
        # bf16 halves its memory, to about 18 GB
        self.model = SentenceTransformer(self.model_id, revision=self.model_revision, trust_remote_code=True,
                                         model_kwargs={"dtype": torch.bfloat16})

    def embed_rows(self, rows):
        """(embedded, failed) for content rows: embedded is [(row, vector)], failed is [(row, error)]."""
        embedded, failed = [], []
        for row in rows:
            try:
                with audio_file(decompress(row["content"], row["content_encoding"])) as f:
                    embedded.append((row, self.model.encode_document([{"audio": f.name}])[0]))
            except Exception as e:
                failed.append((row, e))
        return embedded, failed

    def embed_query(self, text):
        return self.model.encode_query([as_text(text)])[0]


class Text:
    """What inscriptions say: text, HTML, code and JSON files. EmbeddingGemma 2 embeds them and text
    queries into one 768-dimension space; it won the text bake-off on both code and prose queries."""
    name = "text"
    dim = 768
    model_id = "google/embeddinggemma-2"
    model_revision = "f9972ac22e696a105c482202646979e33e4b5a1e"
    # Text and code formats, judged by their first inscription's decoded text (ordpg's o.text).
    # Skipped: SVGs (visual), names such as bitmap and .sats (content_category 'namespace'), and
    # protocol operations such as BRC-20 transfers, which are JSON with "p" and "op" keys and make up
    # nearly all JSON inscriptions. Its searches blend in BM25, which covers names, collections
    # and protocol fields exactly.
    content_filter = r"""o.text is not null and o.content_category <> 'namespace'
        and (c.content_type like 'text/%' or split_part(c.content_type, ';', 1) in
             ('application/json', 'application/javascript', 'application/x-javascript',
              'application/xml', 'application/ld+json'))
        and not (o.text ~ '"p"\s*:' and o.text ~ '"op"\s*:')"""
    screenshots = False
    hnsw = True
    keywords = True
    batch = 8
    # Long files are cut before tokenising, then at the token limit the bake-off measured
    max_chars = 8000
    max_tokens = 1024

    def __init__(self):
        self.model = SentenceTransformer(self.model_id, revision=self.model_revision)
        self.model.max_seq_length = self.max_tokens

    def embed_rows(self, rows):
        """(embedded, failed) for content rows: embedded is [(row, vector)], failed is [(row, error)]."""
        failed, texts, text_rows = [], [], []
        for row in rows:
            try:
                text = decompress(row["content"], row["content_encoding"]).decode("utf-8")[:self.max_chars]
                if not text.strip():
                    raise ValueError("no text")
                texts.append(as_text(text))
                text_rows.append(row)
            except Exception as e:
                failed.append((row, e))
        done, bad = run_batch(lambda batch: self.model.encode(batch, prompt_name="Document", batch_size=self.batch), text_rows, texts)
        return done, failed + bad

    def embed_query(self, text):
        return self.model.encode([as_text(text)], prompt_name="SearchQuery")[0]


MODALITIES = [Visual, Audio, Text]
