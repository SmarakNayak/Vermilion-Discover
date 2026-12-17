import asyncpg
import zlib
import tempfile
import yaml
import brotli
import numpy as np
import resvg_py
from pgvector import HalfVector
from pgvector.asyncpg import register_vector
from sentence_transformers import SentenceTransformer, util
from PIL import Image
import torch
from io import BytesIO
import time

# Clipstral embeds images, videos and text into one space. The repo ships its own model code,
# so it runs with trust_remote_code: pinned to a reviewed commit so that code can't change under us.
MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
MODEL_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
EMBEDDING_DIM = 1024
# Clipstral works at native resolution, so cost grows with pixels: cap the long side
IMAGE_MAX_SIDE = 448
# Long side plain SVGs are rasterised to
SVG_SIDE = 512
# Content rows read per main-pass batch, and screenshots per screenshot-pass batch
CONTENT_BATCH = 1000
SCREENSHOT_BATCH = 100
# Images encoded per model call
ENCODE_BATCH = 8
# Candidate list size for HNSW searches; must be at least the largest n served (50)
HNSW_EF_SEARCH = 100
# Upper bound on tuples an iterative (filtered) HNSW scan visits before giving up
HNSW_MAX_SCAN_TUPLES = 50000
# Filters that narrow results to a small set (a collection): rank every candidate exactly
# instead of walking the HNSW graph, which could give up before finding n matches
SELECTIVE_FILTERS = {"collection", "parent"}

# NSFW and minor-safety concepts: content scoring at least NSFW_THRESHOLD against any of them is
# blocked. The threshold is on Clipstral's similarity scale. calibrate_nsfw.py measured it against
# the previous CLIP model's verdicts: 0.21 flagged none of 3,000 images CLIP passed and 13% of the
# 584 it blocked, about CLIP's own block rate overall. Concept scores separate weakly with this
# model, so the threshold favours not hiding safe art over catching everything.
NSFW_CONCEPTS = ['sexual', 'nude', 'sex', '18+', 'naked', 'nsfw', 'porn', 'explicit content', 'uncensored', 'gore']
MINOR_CONCEPTS = ["little girl", "little boy", "young child", "young girl", "young boy", "child", "teen"]
NSFW_THRESHOLD = 0.21

# Largest decompressed content read. The largest inscription is about 4 MB and code compresses
# around 4-6x, so this covers real content, while a zip bomb stops here.
MAX_DECOMPRESSED = 32 * 1024 * 1024
# The image equivalent: a small file can declare an enormous pixel count. Pillow raises past twice
# this, about 7,000 x 7,000; inscriptions are far smaller.
Image.MAX_IMAGE_PIXELS = 25_000_000

def load_model():
    return SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)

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
    """An image or plain SVG as an image to embed. Raises if it can't be decoded."""
    if kind == "image":
        return open_image(content)
    image = rasterise_svg(content)
    # A uniform render means resvg drew nothing (unsupported features or an empty canvas)
    if np.asarray(image).std() < 1:
        raise ValueError("SVG rendered blank")
    return image

def encode_video(model, content_type, content):
    # The video decoder reads from a file; its suffix names the container format
    suffix = "." + content_type.split("/")[1].split(";")[0]
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(content)
        f.flush()
        return model.encode(f.name)

def embeddable(content_type, is_recursive):
    """What the main pass embeds from a file's own bytes: images, plain SVGs and videos.
    Recursive SVGs load other inscriptions, so only bun's screenshot shows them."""
    if content_type is None:
        return None
    if content_type.startswith("image/svg"):
        return None if is_recursive else "svg"
    if content_type.startswith("image/"):
        return "image"
    if content_type.startswith("video/"):
        return "video"
    return None

def build_filter(filters, first_param):
    """Turns search filters into a SQL condition on ordinals_full_t (aliased o) and its arguments,
    numbered from $first_param."""
    clauses, args = [], []
    def add(template, value):
        args.append(value)
        clauses.append(template.format(f"${first_param + len(args) - 1}"))
    if filters.get("collection") is not None:
        add("o.collection_symbol = {}", filters["collection"])
    if filters.get("parent") is not None:
        add("o.parents @> ARRAY[{}]::varchar[]", filters["parent"])
    if filters.get("category") is not None:
        add("o.content_category = {}", filters["category"])
    if filters.get("min_height") is not None:
        add("o.genesis_height >= {}", int(filters["min_height"]))
    if filters.get("max_height") is not None:
        add("o.genesis_height <= {}", int(filters["max_height"]))
    return " AND ".join(clauses), args


class Discover:
    stop_indexer = False
    api_pool = None
    update_pool = None
    concept_embeddings = None

    # 0. Initialize
    async def setup_db(self, config_path):
        await self.initialize_api_pool(config_path)
        await self.create_embedding_table()
        await self.create_content_moderation_table()

    # 1. DB functions
    async def create_pool(self, config_path):
        config = yaml.safe_load(open(config_path))
        return await asyncpg.create_pool(host=config["db_host"], user=config["db_user"], database=config["db_name"], password=config["db_password"], init=register_vector)

    async def initialize_api_pool(self, config_path):
        self.api_pool = await self.create_pool(config_path)

    async def initialize_update_pool(self, config_path):
        self.update_pool = await self.create_pool(config_path)

    async def create_embedding_table(self):
        # One row per content file. source says which bytes were embedded: the file itself
        # ('content') or a screenshot of its first inscription ('screenshot').
        # The vector extension is created by a superuser in the Deploy Config workflow.
        async with self.api_pool.acquire() as conn:
            await conn.execute(f"""CREATE TABLE IF NOT EXISTS embeddings (
            sha256 varchar(80) not null primary key,
            content_id bigint not null,
            source text not null,
            embedding halfvec({EMBEDDING_DIM}) not null
            )""")
            await conn.execute("CREATE INDEX IF NOT EXISTS index_embeddings_source_content_id ON embeddings (source, content_id)")
            await conn.execute("CREATE INDEX IF NOT EXISTS index_embeddings_hnsw ON embeddings USING hnsw (embedding halfvec_cosine_ops)")

    async def create_content_moderation_table(self):
        try:
            async with self.api_pool.acquire() as conn:
                await conn.execute("""CREATE TABLE IF NOT EXISTS content_moderation (
                content_id bigint,
                sha256 varchar(80) not null primary key,
                automated_moderation_flag varchar(40),
                flagged_concept varchar(40),
                cosine_distance double precision,
                human_override_moderation_flag varchar(40),
                human_override_reason varchar(80)
                )""")
                await conn.execute("CREATE INDEX IF NOT EXISTS index_content_moderation_sha256 ON content_moderation (sha256)")
        except Exception as e:
            print(f"Error creating Postgres table: {e}")

    async def create_dbscan_table(self):
        try:
            async with self.api_pool.acquire() as conn:
                await conn.execute("""CREATE TABLE IF NOT EXISTS dbscan (
                sha256 varchar(80) not null primary key,
                dbscan_class bigint not null
                )""")
                await conn.execute("ALTER TABLE dbscan DROP COLUMN IF EXISTS faiss_id")
                await conn.execute("CREATE INDEX IF NOT EXISTS index_dbscan_class ON dbscan (dbscan_class)")
                await conn.execute("CREATE INDEX IF NOT EXISTS index_dbscan_sha256 ON dbscan (sha256)")
        except Exception as e:
            print("Error creating Postgres table: ", e)

    async def insert_dbscan_class(self, classes):
        try:
            async with self.api_pool.acquire() as conn:
                query = "INSERT INTO dbscan (sha256, dbscan_class) VALUES ($1, $2) ON CONFLICT (sha256) DO UPDATE SET dbscan_class=EXCLUDED.dbscan_class"
                await conn.executemany(query, classes)
        except Exception as e:
            print("Error inserting dbscan class", e)

    async def get_all_embeddings(self):
        async with self.api_pool.acquire() as conn:
            rows = await conn.fetch("select sha256, embedding from embeddings order by content_id")
        shas = [row["sha256"] for row in rows]
        embeddings = np.stack([row["embedding"].to_numpy() for row in rows]).astype(np.float32)
        return shas, embeddings

    async def insert_embeddings(self, rows):
        # rows: (sha256, content_id, source, embedding as a float array)
        async with self.update_pool.acquire() as conn:
            query = "INSERT INTO embeddings (sha256, content_id, source, embedding) VALUES ($1, $2, $3, $4) ON CONFLICT (sha256) DO NOTHING"
            await conn.executemany(query, [(sha256, content_id, source, HalfVector(embedding)) for sha256, content_id, source, embedding in rows])

    async def get_embedding_count(self):
        async with self.api_pool.acquire() as conn:
            # Planner estimate: an exact count scans the whole table
            return await conn.fetchval("select greatest(reltuples, 0)::bigint from pg_class where oid = 'embeddings'::regclass")

    async def get_embedding(self, sha256):
        async with self.api_pool.acquire() as conn:
            row = await conn.fetchrow("select embedding from embeddings where sha256 = $1", sha256)
        return None if row is None else row["embedding"].to_numpy()

    async def insert_moderation_flag(self, moderation_details):
        # Never overwrites a verdict already made, whether automated or by a person
        async with self.update_pool.acquire() as conn:
            query = """INSERT INTO content_moderation (content_id, sha256, automated_moderation_flag, flagged_concept, cosine_distance) VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (sha256) DO NOTHING"""
            await conn.executemany(query, moderation_details)

    async def insert_moderation_overrides(self, moderation_details):
        try:
            async with self.update_pool.acquire() as conn:
                query = """INSERT INTO content_moderation (sha256, human_override_moderation_flag, human_override_reason) VALUES ($1, $2, $3)
                ON CONFLICT (sha256) DO UPDATE SET human_override_moderation_flag=EXCLUDED.human_override_moderation_flag, human_override_reason=EXCLUDED.human_override_reason"""
                await conn.executemany(query, moderation_details)
        except Exception as e:
            print(f"Unexpected error: {e}")

    async def delete_blocked_content(self, blocked_shas):
        try:
            async with self.update_pool.acquire() as conn:
                await conn.executemany('UPDATE content SET content = null where sha256=$1', blocked_shas)
                await conn.executemany('DELETE FROM embeddings where sha256=$1', blocked_shas)
        except Exception as e:
            print(f"Unexpected error: {e}")

    async def get_blocked(self, shas):
        """The shas among these whose moderation verdict, by a person or automated, is to block."""
        async with self.update_pool.acquire() as conn:
            rows = await conn.fetch("""select sha256 from content_moderation where sha256 = any($1)
                and coalesce(human_override_moderation_flag, automated_moderation_flag) like 'BLOCKED%'""", shas)
        return {row["sha256"] for row in rows}

    async def get_main_cursor(self):
        """The last content_id the main pass handled: every handled file has a moderation row."""
        async with self.update_pool.acquire() as conn:
            return await conn.fetchval('select coalesce(max(content_id), -1) from content_moderation')

    async def get_screenshot_cursor(self):
        async with self.update_pool.acquire() as conn:
            return await conn.fetchval("select coalesce(max(content_id), -1) from embeddings where source = 'screenshot'")

    async def get_screenshot_frontier(self):
        """bun renders in sequence order, so every inscription up to here has had its chance to be
        screenshotted. -1 until bun has rendered anything."""
        async with self.update_pool.acquire() as conn:
            return await conn.fetchval('select coalesce(max(sequence_number), -1) from rendered_content')

    async def get_content_batch(self, start):
        async with self.update_pool.acquire() as conn:
            # content_id is the sequence number of the content's first inscription
            return await conn.fetch("""select c.content_id, c.sha256, c.content, c.content_type, c.content_encoding, o.is_recursive
                from content c left join ordinals_full_t o on o.sequence_number = c.content_id
                where c.content_id > $1 order by c.content_id limit $2""", start, CONTENT_BATCH)

    async def get_screenshot_batch(self, after, until):
        """Screenshots for content in (after, until] that the main pass couldn't embed, taken of the
        content's first inscription. Content blocked by moderation is left out."""
        async with self.update_pool.acquire() as conn:
            return await conn.fetch("""select c.content_id, c.sha256, ri.content
                from content c
                join ordinals_full_t o on o.sequence_number = c.content_id
                join rendered_content rc on rc.id = o.id
                join rendered_images ri on ri.image_sha256 = rc.image_sha256
                where c.content_id > $1 and c.content_id <= $2
                  and rc.render_status like 'OK%'
                  and not exists (select 1 from embeddings e where e.sha256 = c.sha256)
                  and not exists (select 1 from content_moderation m where m.sha256 = c.sha256
                                  and coalesce(m.human_override_moderation_flag, m.automated_moderation_flag) like 'BLOCKED%')
                order by c.content_id limit $3""", after, until, SCREENSHOT_BATCH)

    async def get_numbers_by_dbclass(self, dbclass, n):
        try:
            async with self.api_pool.acquire() as conn:
                query = """with a as (select sha256 from dbscan where dbscan_class = $1 limit $2),
                       b as (select min(sequence_number) as sequence_number from ordinals o, a where o.sha256 in (a.sha256) group by o.sha256)
                       select o.* from ordinals o, b where o.sequence_number in (b.sequence_number)"""
                rows = await conn.fetch(query, dbclass, n)
                return rows
        except Exception as e:
            print("Error while retrieving numbers by dbclass", e)

    async def get_content_from_sha(self, sha256):
        async with self.api_pool.acquire() as conn:
            return await conn.fetchrow('select sha256, content, content_type, content_encoding from content where sha256=$1', sha256)

    # 2. Search
    async def search_embedding(self, embedding, n, filters=None):
        """Inscriptions whose content is nearest to embedding, best first, optionally restricted by
        filters (collection, parent, category, min_height, max_height). Each result is the first
        inscription with that content that matches the filters; distance is the cosine similarity."""
        filters = {k: v for k, v in (filters or {}).items() if v is not None}
        where, filter_args = build_filter(filters, 3)
        if not where:
            hits = """SELECT sha256, embedding <=> $1 AS distance FROM embeddings
                      ORDER BY embedding <=> $1 LIMIT $2"""
        elif filters.keys() & SELECTIVE_FILTERS:
            # "+ 0" keeps the planner from serving the ORDER BY with the HNSW index
            hits = f"""SELECT e.sha256, (e.embedding <=> $1) + 0 AS distance FROM embeddings e
                       WHERE e.sha256 IN (SELECT o.sha256 FROM ordinals_full_t o WHERE {where})
                       ORDER BY 2 LIMIT $2"""
        else:
            # Iterative scan: keep walking the HNSW graph until n rows pass the filter
            hits = f"""SELECT e.sha256, e.embedding <=> $1 AS distance FROM embeddings e
                       WHERE EXISTS (SELECT 1 FROM ordinals_full_t o WHERE o.sha256 = e.sha256 AND {where})
                       ORDER BY e.embedding <=> $1 LIMIT $2"""
        query = f"""WITH hits AS MATERIALIZED ({hits})
                    SELECT o.*, 1 - h.distance AS distance FROM hits h
                    CROSS JOIN LATERAL (
                      SELECT * FROM ordinals_full_v o WHERE o.sha256 = h.sha256 {"AND " + where if where else ""}
                      -- "+ 0": ordering by the bare primary key makes the planner walk it end to end
                      -- filtering on sha256, instead of looking the sha256 up
                      ORDER BY o.sequence_number + 0 LIMIT 1
                    ) o
                    ORDER BY h.distance"""
        async with self.api_pool.acquire() as conn:
            async with conn.transaction(readonly=True):
                await conn.execute(f"SET LOCAL hnsw.ef_search = {HNSW_EF_SEARCH}")
                await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                await conn.execute(f"SET LOCAL hnsw.max_scan_tuples = {HNSW_MAX_SCAN_TUPLES}")
                records = await conn.fetch(query, HalfVector(np.asarray(embedding, dtype=np.float32).ravel()), n, *filter_args)
        return [dict(record) for record in records]

    async def get_text_to_inscription_numbers(self, model, search_term, n=5, filters=None):
        t0 = time.time()
        query_emb = model.encode([search_term])[0]
        t1 = time.time()
        results = await self.search_embedding(query_emb, n, filters)
        print("search: " + str(time.time() - t1) + ". encode: " + str(t1 - t0))
        return results

    async def get_image_to_inscription_numbers(self, model, image_binary, n=5, filters=None):
        t0 = time.time()
        image_emb = model.encode([open_image(image_binary)])[0]
        t1 = time.time()
        results = await self.search_embedding(image_emb, n, filters)
        print("search: " + str(time.time() - t1) + ". encode: " + str(t1 - t0))
        return results

    async def get_dbclass_to_inscription_numbers(self, dbclass, n):
        t0 = time.time()
        records = await self.get_numbers_by_dbclass(dbclass, n)
        zipped = list(map(lambda record: dict(record), records))
        t1 = time.time()
        print("db: " + str(t1 - t0))
        return zipped

    async def get_similar_images(self, model, sha256, n=5, filters=None):
        t0 = time.time()
        embedding = await self.get_embedding(sha256)
        if embedding is None:
            # Not indexed (yet, or filtered as unsafe): embed it on the fly if it can be
            row = await self.get_content_from_sha(sha256)
            if row is None or row["content"] is None:
                return
            try:
                # Whether an SVG is recursive isn't known here, so SVGs are left to the indexer
                embedding = self.encode_own(model, row["content_type"], True, decompress(row["content"], row["content_encoding"]))
            except Exception as e:
                print("Couldn't embed sha256 " + sha256 + ": " + str(e))
                return
            if embedding is None:
                return
        t1 = time.time()
        results = await self.search_embedding(embedding, n, filters)
        print("lookup: " + str(t1 - t0) + ". search: " + str(time.time() - t1))
        return results

    # 3. Indexer
    def encode_own(self, model, content_type, is_recursive, content):
        """A file's own embedding, or None if its type isn't embeddable. Raises if it can't be decoded."""
        kind = embeddable(content_type, is_recursive)
        if kind is None:
            return None
        if kind == "video":
            return encode_video(model, content_type, content)
        return model.encode([to_image(kind, content)])[0]

    def moderate(self, model, embeddings):
        """Per embedding: (flag, concept, score). Flags are BLOCKED_NSFW_AUTOMATED,
        BLOCKED_MINOR_AUTOMATED or SAFE_AUTOMATED."""
        if self.concept_embeddings is None:
            self.concept_embeddings = model.encode(NSFW_CONCEPTS + MINOR_CONCEPTS)
        scores = util.cos_sim(torch.as_tensor(np.asarray(embeddings, dtype=np.float32)), torch.as_tensor(self.concept_embeddings))
        best = torch.argmax(scores, 1).tolist()
        verdicts = []
        for i, concept in enumerate(best):
            score = float(scores[i, concept])
            if score < NSFW_THRESHOLD:
                flag = "SAFE_AUTOMATED"
            elif concept < len(NSFW_CONCEPTS):
                flag = "BLOCKED_NSFW_AUTOMATED"
            else:
                flag = "BLOCKED_MINOR_AUTOMATED"
            verdicts.append((flag, (NSFW_CONCEPTS + MINOR_CONCEPTS)[concept], score))
        return verdicts

    async def index_content(self, model, rows):
        """Main pass over content files: a moderation row for every file, and an embedding of the
        file itself when it is an image, plain SVG or video."""
        moderation, embedded = [], []
        images, image_rows = [], []
        for row in rows:
            content_id, sha256, content_type = row["content_id"], row["sha256"], row["content_type"]
            kind = embeddable(content_type, row["is_recursive"])
            if kind is None or row["content"] is None:
                moderation.append((content_id, sha256, "SAFE_AUTOMATED", "", 0))
                continue
            try:
                content = decompress(row["content"], row["content_encoding"])
                if kind == "video":
                    embedded.append((content_id, sha256, encode_video(model, content_type, content)))
                else:
                    images.append(to_image(kind, content))
                    image_rows.append((content_id, sha256))
            except Exception as e:
                print(f"Couldn't embed {sha256} ({content_type}): {type(e).__name__}: {e}")
                moderation.append((content_id, sha256, "UNKNOWN_AUTOMATED", "", 0))
        for i in range(0, len(images), ENCODE_BATCH):
            vectors = model.encode(images[i:i + ENCODE_BATCH])
            embedded.extend((cid, sha, v) for (cid, sha), v in zip(image_rows[i:i + ENCODE_BATCH], vectors))
        verdicts = self.moderate(model, [v for _, _, v in embedded]) if embedded else []
        for (content_id, sha256, _), (flag, concept, score) in zip(embedded, verdicts):
            moderation.append((content_id, sha256, flag, concept, score))
        await self.insert_moderation_flag(moderation)
        # Existing verdicts win (insert_moderation_flag never overwrites), so check them before storing
        blocked = await self.get_blocked([sha for _, sha, _ in embedded])
        safe = [(sha, cid, "content", v) for (cid, sha, v), (flag, _, _) in zip(embedded, verdicts)
                if flag == "SAFE_AUTOMATED" and sha not in blocked]
        if safe:
            await self.insert_embeddings(safe)

    async def index_screenshots(self, model, rows):
        """Screenshot pass: embeds screenshots of content the main pass couldn't embed. Screenshots
        that look unsafe are left out of search but don't change the content's moderation."""
        images, keep = [], []
        for row in rows:
            try:
                images.append(open_image(row["content"]))
                keep.append((row["content_id"], row["sha256"]))
            except Exception as e:
                print(f"Couldn't open screenshot of {row['sha256']}: {type(e).__name__}: {e}")
        safe = []
        for i in range(0, len(images), ENCODE_BATCH):
            vectors = model.encode(images[i:i + ENCODE_BATCH])
            for (cid, sha), v, (flag, _, _) in zip(keep[i:i + ENCODE_BATCH], vectors, self.moderate(model, vectors)):
                if flag == "SAFE_AUTOMATED":
                    safe.append((sha, cid, "screenshot", v))
        if safe:
            await self.insert_embeddings(safe)

    async def update_index(self, model, config_path):
        print("Indexer starting in background..")
        await self.initialize_update_pool(config_path)
        main_cursor = await self.get_main_cursor()
        screenshot_cursor = await self.get_screenshot_cursor()
        while not self.stop_indexer:
            t0 = time.perf_counter()
            rows = await self.get_content_batch(main_cursor)
            if rows:
                await self.index_content(model, rows)
                main_cursor = rows[-1]["content_id"]
            # Screenshots only stand in for content the main pass has already tried, and only up
            # to where bun has rendered, so a screenshot never wins over the real file
            until = min(main_cursor, await self.get_screenshot_frontier())
            shots = await self.get_screenshot_batch(screenshot_cursor, until) if until > screenshot_cursor else []
            if shots:
                await self.index_screenshots(model, shots)
                screenshot_cursor = shots[-1]["content_id"]
            elif until > screenshot_cursor:
                screenshot_cursor = until
            print(f"main at {main_cursor} ({len(rows)} files), screenshots at {screenshot_cursor} ({len(shots)}), {time.perf_counter() - t0:.1f}s")
            if not rows and not shots:
                time.sleep(60)
        print("Indexer exited")
