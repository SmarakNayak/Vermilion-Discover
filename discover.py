import asyncpg
import sys
import yaml
import numpy as np
from pgvector import HalfVector
from pgvector.asyncpg import register_vector
from sentence_transformers import util
from PIL import Image, UnidentifiedImageError
import torch
from io import BytesIO
import time

# CLIP's preprocessor infers the channel axis from the array shape, so images
# 1px or 3px tall get read as channels-first: 1px tall raises ValueError and
# 3px tall is silently embedded wrong. Upscale tiny images (nearest keeps pixel
# art crisp) so the shortest side is never ambiguous.
MIN_IMAGE_SIDE = 8

EMBEDDING_DIM = 768
# Candidate list size for HNSW searches; must be at least the largest n served (50)
HNSW_EF_SEARCH = 100
# Upper bound on tuples an iterative (filtered) HNSW scan visits before giving up
HNSW_MAX_SCAN_TUPLES = 50000
# Filters that narrow results to a small set (a collection): rank every candidate exactly
# instead of walking the HNSW graph, which could give up before finding n matches
SELECTIVE_FILTERS = {"collection", "parent"}

def open_image(binary):
    image = Image.open(BytesIO(binary))
    width, height = image.size
    shortest = min(width, height)
    if shortest < MIN_IMAGE_SIDE:
        scale = -(-MIN_IMAGE_SIDE // shortest)
        image = image.resize((width * scale, height * scale), Image.NEAREST)
    return image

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

class ImageEmbeddingContainer:
    image_embeddings = None
    content_id_sha_list = None

    def __init__(self, image_embeddings, content_id_sha_list):
        self.image_embeddings = image_embeddings
        self.content_id_sha_list = content_id_sha_list


class Discover:
    stop_indexer = False
    api_pool = None
    update_pool = None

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

    async def create_embedding_table(self, with_hnsw=True):
        # The vector extension is created by a superuser in the Deploy Config workflow
        async with self.api_pool.acquire() as conn:
            await conn.execute(f"""CREATE TABLE IF NOT EXISTS image_embeddings (
            sha256 varchar(80) not null primary key,
            content_id bigint not null,
            embedding halfvec({EMBEDDING_DIM}) not null
            )""")
            await conn.execute("CREATE INDEX IF NOT EXISTS index_image_embeddings_content_id ON image_embeddings (content_id)")
            if with_hnsw:
                await conn.execute("CREATE INDEX IF NOT EXISTS index_image_embeddings_hnsw ON image_embeddings USING hnsw (embedding halfvec_cosine_ops)")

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
            rows = await conn.fetch("select sha256, embedding from image_embeddings order by content_id")
        shas = [row["sha256"] for row in rows]
        embeddings = np.stack([row["embedding"].to_numpy() for row in rows]).astype(np.float32)
        return shas, embeddings

    async def insert_embeddings(self, rows):
        # rows: (sha256, content_id, embedding as a float array)
        async with self.update_pool.acquire() as conn:
            query = "INSERT INTO image_embeddings (sha256, content_id, embedding) VALUES ($1, $2, $3) ON CONFLICT (sha256) DO NOTHING"
            await conn.executemany(query, [(sha256, content_id, HalfVector(embedding)) for sha256, content_id, embedding in rows])

    async def get_embedding_count(self):
        async with self.api_pool.acquire() as conn:
            # Planner estimate: an exact count scans the whole table
            return await conn.fetchval("select greatest(reltuples, 0)::bigint from pg_class where oid = 'image_embeddings'::regclass")

    async def get_embedding(self, sha256):
        async with self.api_pool.acquire() as conn:
            row = await conn.fetchrow("select embedding from image_embeddings where sha256 = $1", sha256)
        return None if row is None else row["embedding"].to_numpy()

    async def insert_moderation_flag(self, moderation_details):
        try:
            async with self.update_pool.acquire() as conn:
                query = """INSERT INTO content_moderation (content_id, sha256, automated_moderation_flag, flagged_concept, cosine_distance) VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (sha256) DO UPDATE SET content_id=EXCLUDED.content_id, automated_moderation_flag=EXCLUDED.automated_moderation_flag, flagged_concept=EXCLUDED.flagged_concept, cosine_distance=EXCLUDED.cosine_distance"""
                await conn.executemany(query, moderation_details)
        except Exception as e:
            print(f"Unexpected error: {e}")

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
                await conn.executemany('DELETE FROM image_embeddings where sha256=$1', blocked_shas)
        except Exception as e:
            print(f"Unexpected error: {e}")

    async def get_last_insert_content_id(self):
        async with self.update_pool.acquire() as conn:
            row = await conn.fetchrow('select max(content_id) from image_embeddings')
        if row is None or row[0] is None:
            return -1
        return row[0]

    async def get_image_list(self, start_number):
        try:
            async with self.update_pool.acquire() as conn:
                rows = await conn.fetch('select content_id, sha256, content, content_type from content where content_id >= $1 order by content_id limit 1000', start_number)
                return rows
        except Exception as e:
            print("Error while retrieving image list", e)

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
            return await conn.fetchrow('select sha256, content, content_type from content where sha256=$1', sha256)

    # 2. Search
    async def search_embedding(self, embedding, n, filters=None):
        """Inscriptions whose image is nearest to embedding, best first, optionally restricted by
        filters (collection, parent, category, min_height, max_height). Each result is the first
        inscription with that image that matches the filters; distance is the cosine similarity."""
        filters = {k: v for k, v in (filters or {}).items() if v is not None}
        where, filter_args = build_filter(filters, 3)
        if not where:
            hits = """SELECT sha256, embedding <=> $1 AS distance FROM image_embeddings
                      ORDER BY embedding <=> $1 LIMIT $2"""
        elif filters.keys() & SELECTIVE_FILTERS:
            # "+ 0" keeps the planner from serving the ORDER BY with the HNSW index
            hits = f"""SELECT e.sha256, (e.embedding <=> $1) + 0 AS distance FROM image_embeddings e
                       WHERE e.sha256 IN (SELECT o.sha256 FROM ordinals_full_t o WHERE {where})
                       ORDER BY 2 LIMIT $2"""
        else:
            # Iterative scan: keep walking the HNSW graph until n rows pass the filter
            hits = f"""SELECT e.sha256, e.embedding <=> $1 AS distance FROM image_embeddings e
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
            # Not indexed (yet, or filtered as unsafe): embed it on the fly
            row = await self.get_content_from_sha(sha256)
            if row is None or row["content"] is None or "image/" not in row["content_type"] or "svg" in row["content_type"]:
                return
            try:
                embedding = model.encode([open_image(row["content"])])[0]
            except UnidentifiedImageError:
                print("Couldn't open sha256: " + sha256 + ". Not a valid image")
                return
            except Exception as e:
                print(e)
                return
        t1 = time.time()
        results = await self.search_embedding(embedding, n, filters)
        print("lookup: " + str(t1 - t0) + ". search: " + str(time.time() - t1))
        return results

    # 3. Indexer
    async def nsfw_filter(self, model, embedding_container):
        # List of standard NSFW concepts to filter out
        concepts = ['sexual', 'nude', 'sex', '18+', 'naked', 'nsfw', 'porn', 'explicit content', 'uncensored', 'gore']
        # List of special concepts, focusing on protecting images of minors
        special_concepts = ["little girl", "little boy", "young child", "young girl", "young boy", "child", "teen"]
        combined_concepts = concepts + special_concepts
        concept_embeddings = model.encode(combined_concepts)
        cos_scores = util.cos_sim(embedding_container.image_embeddings, concept_embeddings)

        THRESHOLD = 0.24
        # check if any concepts are above threshold
        max_score = torch.amax(cos_scores, 1)
        clean_index = (max_score < THRESHOLD).tolist()
        max_score_index = torch.argmax(cos_scores, 1)
        max_concepts = [combined_concepts[i] for i in max_score_index]

        # update content moderation db
        moderation_list = []
        for i in range(len(embedding_container.content_id_sha_list)):
            content_id, sha256 = embedding_container.content_id_sha_list[i]
            if max_score[i] >= THRESHOLD:
                flag = "BLOCKED_NSFW_AUTOMATED" if max_score_index[i] <= 9 else "BLOCKED_MINOR_AUTOMATED"
            else:
                flag = "SAFE_AUTOMATED"
            moderation_list.append((content_id, sha256, flag, max_concepts[i], float(max_score[i])))

        await self.insert_moderation_flag(moderation_list)

        # only pass clean images
        filtered_embeddings = embedding_container.image_embeddings[clean_index]
        filtered_content_id_sha_list = [i for (i,v) in zip(embedding_container.content_id_sha_list, clean_index) if v]
        return ImageEmbeddingContainer(filtered_embeddings, filtered_content_id_sha_list)

    async def embed_and_store(self, model, images, content_id_sha_list):
        img_emb = model.encode(images)
        filtered = await self.nsfw_filter(model, ImageEmbeddingContainer(img_emb, content_id_sha_list))
        rows = [(sha256, content_id, embedding) for (content_id, sha256), embedding in zip(filtered.content_id_sha_list, filtered.image_embeddings)]
        if rows:
            await self.insert_embeddings(rows)

    async def add_embeddings(self, model, rows):
        image_list = []
        content_id_list = []
        unscanned_moderation_details = []
        for content_id, sha256, binary_content, content_type in rows:
            if "image/" in content_type and "svg" not in content_type:
                try:
                    image_list.append(open_image(binary_content))
                    content_id_list.append((content_id, sha256))
                except UnidentifiedImageError:
                    print("Couldn't open sha256: " + sha256 + ". Not a valid image")
                    unscanned_moderation_details.append((content_id, sha256, "UNKNOWN_AUTOMATED", "", 0))
                except Exception as e:
                    print(e)
                    unscanned_moderation_details.append((content_id, sha256, "UNKNOWN_AUTOMATED", "", 0))
            else:
                unscanned_moderation_details.append((content_id, sha256, "SAFE_AUTOMATED", "", 0))

        if len(image_list) > 0:
            try:
                await self.embed_and_store(model, image_list, content_id_list)
            except (TypeError, ValueError, OSError, Image.DecompressionBombError, KeyError, SyntaxError) as e:
                print(str(e) + " - trying one at a time")
                await self.add_embeddings_single(model, rows)
            except Exception as e:
                print("Unknown Error: " + str(e) + " - trying one at a time")
                await self.add_embeddings_single(model, rows)
        await self.insert_moderation_flag(unscanned_moderation_details)

    async def add_embeddings_single(self, model, rows):
        for content_id, sha256, binary_content, content_type in rows:
            if "image/" in content_type and "svg" not in content_type:
                try:
                    await self.embed_and_store(model, [open_image(binary_content)], [(content_id, sha256)])
                except UnidentifiedImageError:
                    print("Couldn't open sha256: " + sha256 + ". Not a valid image")
                    await self.insert_moderation_flag([(content_id, sha256, "UNKNOWN_AUTOMATED", "", 0)])
                except (TypeError, ValueError, OSError, Image.DecompressionBombError, KeyError, SyntaxError) as e:
                    print(type(e).__name__ + ": " + str(e) + " for sha256: " + sha256 + ". Skipping")
                    await self.insert_moderation_flag([(content_id, sha256, "UNKNOWN_AUTOMATED", "", 0)])
                except Exception as e:
                    print("Unknown Error: " + str(e) + " for sha256: " + sha256 + ". Skipping")
                    await self.insert_moderation_flag([(content_id, sha256, "UNKNOWN_AUTOMATED", "", 0)])
                    raise
            else:
                await self.insert_moderation_flag([(content_id, sha256, "SAFE_AUTOMATED", "", 0)])

    async def update_index(self, model, config_path):
        print("Indexer starting in background..")
        await self.initialize_update_pool(config_path)
        last_content_id = await self.get_last_insert_content_id()
        while True:
            time.sleep(1) #Helps with debugging for some reason
            t0 = time.perf_counter()
            if self.stop_indexer:
                break
            start_content_id = last_content_id + 1
            print(start_content_id)
            rows = await self.get_image_list(start_content_id)
            t1 = time.perf_counter()
            if rows is None:
                print("Trying again in 60s")
                time.sleep(60)
                continue
            if len(rows) == 0:
                print("index up to date, sleeping for 60s")
                time.sleep(60)
                continue
            await self.add_embeddings(model, rows)
            t2 = time.perf_counter()
            print("add: " + str(t2 - t1) + ". get images: " + str(t1 - t0))
            last_content_id = rows[-1][0]
        print("Indexer exited")
