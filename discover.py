# Discover: moderation and search over inscription content.
#
# Passes, each with its own cursor in discover_progress, run in their own threads:
# - moderation: a verdict for every content file, which the API needs before it serves a file.
#   It uses a small classifier so it keeps up with new inscriptions.
# - one embedding pass per modality (modalities.py), never ahead of moderation, so blocked
#   content is never embedded. For the visual modality, a screenshot pass stands in for content
#   it couldn't embed.
import asyncio
import os
import threading
import time
import traceback

import asyncpg
import numpy as np
import yaml
from pgvector import HalfVector
from pgvector.asyncpg import register_vector

from batches import run_batch
from media import decompress, open_image
from moderation import Moderator

# Content rows read per pass batch, and screenshots per screenshot batch
CONTENT_BATCH = 1000
SCREENSHOT_BATCH = 100
# Seconds a pass waits when it has caught up
IDLE_SECONDS = 60
# Candidate list size for HNSW searches; must be at least the largest n served (50)
HNSW_EF_SEARCH = 100
# Upper bound on tuples an iterative (filtered) HNSW scan visits before giving up
HNSW_MAX_SCAN_TUPLES = 50000
# Filters that narrow results to a small set (a collection): rank every candidate exactly
# instead of walking the HNSW graph, which could give up before finding n matches
SELECTIVE_FILTERS = {"collection", "parent"}
# Blended searches (modalities with keywords) rank each half's top results, then combine them by
# reciprocal rank fusion: a result scores 1 / (RRF_K + rank) in each list it's in, summed, so one
# both halves found comes first. Ranks, not scores, so BM25 and cosine never need a common scale.
BLEND_CANDIDATES = 100
RRF_K = 60
# BM25 over ordpg's ordinals_full_search_idx: a match in any field counts; collection names and
# symbols weigh most, then protocol and sat fields, then text and metadata. The NOT
# is_brc20_operation(text) matches the index's partial predicate, which Postgres needs before it
# will use the index. {q} is the query's parameter.
BM25_MATCH = """NOT is_brc20_operation(o.text) AND (
    o.text ||| {q}::text
    OR o.collection_name ||| {q}::text::pdb.boost(3)
    OR o.collection_symbol ||| {q}::text::pdb.boost(3)
    OR o.metaprotocol ||| {q}::text::pdb.boost(2)
    OR o.spaced_rune ||| {q}::text::pdb.boost(2)
    OR o.satributes ||| {q}::text::pdb.boost(2)
    OR o.charms ||| {q}::text::pdb.boost(2)
    OR o.on_chain_metadata ||| {q}::text
    OR o.off_chain_metadata ||| {q}::text
    OR o.raw_properties ||| {q}::text
    OR o.content_type ||| {q}::text)"""
# Passes backfill for weeks, so they run at lower CPU priority than the API's query embedding and
# than ord and Postgres. Linux applies nice per thread, and threads inherit it from the thread that
# starts them, so this covers the torch worker threads a pass starts too.
PASS_NICE = 10
BLOCKED = "coalesce(m.human_override_moderation_flag, m.automated_moderation_flag) like 'BLOCKED%'"


def run_pass(coroutine):
    """Runs a pass in its thread. A pass that dies takes the process with it: otherwise the API keeps
    serving, systemd sees a healthy service, and nothing embeds or moderates new content."""
    try:
        asyncio.run(coroutine)
    except BaseException:
        traceback.print_exc()
        os._exit(1)  # sys.exit would only end this thread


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


def lower_priority():
    """Lowers the calling pass thread, and the threads it goes on to start, to PASS_NICE."""
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), PASS_NICE)


def table(modality):
    return f"embeddings_{modality.name}"


class Discover:
    stop = False

    def __init__(self, config_path, modalities):
        self.config_path = config_path
        self.modalities = modalities
        self.api_pool = None

    # 0. Setup
    async def create_pool(self):
        config = yaml.safe_load(open(self.config_path))
        return await asyncpg.create_pool(host=config["db_host"], user=config["db_user"], database=config["db_name"],
                                         password=config["db_password"], init=register_vector)

    async def setup_db(self):
        # The vector extension is created by a superuser in the Deploy Config workflow
        self.api_pool = await self.create_pool()
        async with self.api_pool.acquire() as conn, conn.transaction():
            # Each service sets up at start; concurrent CREATE ... IF NOT EXISTS on the same table
            # can still collide, so services take turns
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('discover_setup_db'))")
            await conn.execute("""CREATE TABLE IF NOT EXISTS content_moderation (
                content_id bigint,
                sha256 varchar(80) not null primary key,
                automated_moderation_flag varchar(40),
                flagged_concept varchar(40),
                cosine_distance double precision,
                human_override_moderation_flag varchar(40),
                human_override_reason varchar(80))""")
            await conn.execute("CREATE TABLE IF NOT EXISTS discover_progress (pass text primary key, cursor bigint not null)")
            for modality in self.modalities:
                # One row per content file. source says which bytes were embedded: the file
                # itself ('content') or a screenshot of its first inscription ('screenshot').
                await conn.execute(f"""CREATE TABLE IF NOT EXISTS {table(modality)} (
                    sha256 varchar(80) not null primary key,
                    content_id bigint not null,
                    source text not null,
                    embedding halfvec({modality.dim}) not null)""")
                if modality.hnsw:
                    await conn.execute(f"CREATE INDEX IF NOT EXISTS index_{table(modality)}_hnsw ON {table(modality)} USING hnsw (embedding halfvec_cosine_ops)")

    async def create_dbscan_table(self):
        async with self.api_pool.acquire() as conn:
            await conn.execute("""CREATE TABLE IF NOT EXISTS dbscan (
                sha256 varchar(80) not null primary key,
                dbscan_class bigint not null)""")
            await conn.execute("ALTER TABLE dbscan DROP COLUMN IF EXISTS faiss_id")
            await conn.execute("CREATE INDEX IF NOT EXISTS index_dbscan_class ON dbscan (dbscan_class)")

    # 1. Progress and moderation
    @staticmethod
    async def get_cursor(conn, name):
        return await conn.fetchval("select coalesce((select cursor from discover_progress where pass = $1), -1)", name)

    @staticmethod
    async def set_cursor(conn, name, value):
        await conn.execute("""insert into discover_progress (pass, cursor) values ($1, $2)
            on conflict (pass) do update set cursor = excluded.cursor""", name, value)

    @staticmethod
    async def insert_moderation_flags(conn, flags):
        # Never overwrites a verdict already made, whether automated or by a person
        await conn.executemany("""INSERT INTO content_moderation (content_id, sha256, automated_moderation_flag, flagged_concept, cosine_distance)
            VALUES ($1, $2, $3, $4, $5) ON CONFLICT (sha256) DO NOTHING""", flags)

    async def insert_moderation_overrides(self, overrides):
        async with self.api_pool.acquire() as conn:
            await conn.executemany("""INSERT INTO content_moderation (sha256, human_override_moderation_flag, human_override_reason) VALUES ($1, $2, $3)
                ON CONFLICT (sha256) DO UPDATE SET human_override_moderation_flag=EXCLUDED.human_override_moderation_flag, human_override_reason=EXCLUDED.human_override_reason""", overrides)

    async def delete_blocked_content(self, blocked_shas):
        async with self.api_pool.acquire() as conn:
            await conn.executemany("UPDATE content SET content = null where sha256=$1", blocked_shas)
            for modality in self.modalities:
                await conn.executemany(f"DELETE FROM {table(modality)} where sha256=$1", blocked_shas)

    # 2. Passes
    async def run_moderation(self):
        """A verdict for every content file: raster images through the classifier, which may
        block them; everything else safe. Files that can't be read are UNKNOWN."""
        lower_priority()
        moderator = Moderator()
        pool = await self.create_pool()
        while not self.stop:
            async with pool.acquire() as conn:
                cursor = await self.get_cursor(conn, "moderation")
                rows = await conn.fetch("""select content_id, sha256, content, content_type, content_encoding from content
                    where content_id > $1 order by content_id limit $2""", cursor, CONTENT_BATCH)
            if not rows:
                await asyncio.sleep(IDLE_SECONDS)
                continue
            flags, images, image_rows = [], [], []
            for row in rows:
                content_type = row["content_type"] or ""
                if not content_type.startswith("image/") or content_type.startswith("image/svg") or row["content"] is None:
                    flags.append((row["content_id"], row["sha256"], "SAFE_AUTOMATED", "", 0))
                    continue
                try:
                    images.append(open_image(decompress(row["content"], row["content_encoding"])))
                    image_rows.append(row)
                except Exception:
                    flags.append((row["content_id"], row["sha256"], "UNKNOWN_AUTOMATED", "", 0))
            verdicts, failed = run_batch(moderator.verdicts, image_rows, images)
            for row, (flag, score) in verdicts:
                flags.append((row["content_id"], row["sha256"], flag, "nsfw", score))
            for row, error in failed:
                print(f"moderation: couldn't classify {row['sha256']} ({row['content_type']}): {type(error).__name__}: {error}", flush=True)
                flags.append((row["content_id"], row["sha256"], "UNKNOWN_AUTOMATED", "", 0))
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await self.insert_moderation_flags(conn, flags)
                    await self.set_cursor(conn, "moderation", rows[-1]["content_id"])
            print(f"moderation at {rows[-1]['content_id']} ({len(rows)} files, {len(images)} images)", flush=True)

    async def run_embedding(self, modality):
        """Embeds the content a modality accepts into its table, never past the moderation
        cursor, skipping blocked content. The visual modality then falls back to screenshots."""
        lower_priority()
        pool = await self.create_pool()
        moderator = Moderator() if modality.screenshots else None
        while not self.stop:
            t0 = time.perf_counter()
            async with pool.acquire() as conn:
                cursor = await self.get_cursor(conn, f"embed:{modality.name}")
                until = await self.get_cursor(conn, "moderation")
                rows = await conn.fetch(f"""select c.content_id, c.sha256, c.content, c.content_type, c.content_encoding
                    from content c left join ordinals_full_t o on o.sequence_number = c.content_id
                    left join content_moderation m on m.sha256 = c.sha256
                    where c.content_id > $1 and c.content_id <= $2 and c.content is not null
                      and {modality.content_filter} and not coalesce({BLOCKED}, false)
                    order by c.content_id limit $3""", cursor, until, CONTENT_BATCH)
            if rows:
                embedded, failed = modality.embed_rows(rows)
                for row, error in failed:
                    print(f"{modality.name}: couldn't embed {row['sha256']} ({row['content_type']}): {type(error).__name__}: {error}", flush=True)
                async with pool.acquire() as conn:
                    async with conn.transaction():
                        await self.insert_embeddings(conn, modality, [(row["sha256"], row["content_id"], "content", v) for row, v in embedded])
                        await self.set_cursor(conn, f"embed:{modality.name}", rows[-1]["content_id"])
            shots = await self.embed_screenshots(pool, modality, moderator) if modality.screenshots else 0
            print(f"{modality.name}: {len(rows)} files, {shots} screenshots, {time.perf_counter() - t0:.1f}s", flush=True)
            if not rows and not shots:
                await asyncio.sleep(IDLE_SECONDS)

    async def embed_screenshots(self, pool, modality, moderator):
        """Embeds the screenshot of a content file's first inscription when the modality couldn't
        embed the file itself. It stays behind both the modality's own cursor and bun's render
        frontier, so a real file always wins over a screenshot. Screenshots that look unsafe are
        left out of search without changing the content's moderation."""
        name = f"screenshots:{modality.name}"
        async with pool.acquire() as conn:
            cursor = await self.get_cursor(conn, name)
            # bun renders in sequence order: every inscription up to its frontier has been tried
            frontier = await conn.fetchval("select coalesce(max(sequence_number), -1) from rendered_content")
            until = min(await self.get_cursor(conn, f"embed:{modality.name}"), frontier)
            if until <= cursor:
                return 0
            rows = await conn.fetch(f"""select c.content_id, c.sha256, ri.content
                from content c
                join ordinals_full_t o on o.sequence_number = c.content_id
                join rendered_content rc on rc.id = o.id
                join rendered_images ri on ri.image_sha256 = rc.image_sha256
                left join content_moderation m on m.sha256 = c.sha256
                where c.content_id > $1 and c.content_id <= $2 and rc.render_status like 'OK%'
                  and not exists (select 1 from {table(modality)} e where e.sha256 = c.sha256)
                  and not coalesce({BLOCKED}, false)
                order by c.content_id limit $3""", cursor, until, SCREENSHOT_BATCH)
        images, keep = [], []
        for row in rows:
            try:
                images.append(open_image(row["content"]))
                keep.append(row)
            except Exception as e:
                print(f"{modality.name}: couldn't open screenshot of {row['sha256']}: {type(e).__name__}: {e}", flush=True)
        verdicts, unclassified = run_batch(moderator.verdicts, list(zip(keep, images)), images)
        safe = [shot for shot, (flag, _) in verdicts if flag == "SAFE_AUTOMATED"]
        embedded, unembedded = run_batch(modality.embed_images, safe, [image for _, image in safe])
        for (row, _), error in unclassified + unembedded:
            print(f"{modality.name}: couldn't embed screenshot of {row['sha256']}: {type(error).__name__}: {error}", flush=True)
        async with pool.acquire() as conn:
            async with conn.transaction():
                await self.insert_embeddings(conn, modality, [(row["sha256"], row["content_id"], "screenshot", v) for (row, _), v in embedded])
                await self.set_cursor(conn, name, rows[-1]["content_id"] if len(rows) == SCREENSHOT_BATCH else until)
        return len(rows)

    @staticmethod
    async def insert_embeddings(conn, modality, rows):
        # rows: (sha256, content_id, source, vector)
        await conn.executemany(f"""INSERT INTO {table(modality)} (sha256, content_id, source, embedding) VALUES ($1, $2, $3, $4)
            ON CONFLICT (sha256) DO NOTHING""", [(sha, cid, source, HalfVector(v)) for sha, cid, source, v in rows])

    # 3. Search
    async def search(self, modality, embedding, n, filters=None, keywords=None):
        """Inscriptions whose content is nearest to embedding in a modality, best first,
        optionally restricted by filters (collection, parent, category, min_height, max_height).
        Each result is the first inscription with that content that matches the filters;
        distance is the cosine similarity. With keywords, BM25 matches for them are blended in
        and distance is the blended score instead: higher is still better."""
        filters = {k: v for k, v in (filters or {}).items() if v is not None}
        where, filter_args = build_filter(filters, 3)
        t = table(modality)
        if not where:
            hits = f"""SELECT sha256, embedding <=> $1 AS distance FROM {t}
                       ORDER BY embedding <=> $1 LIMIT $2"""
        elif filters.keys() & SELECTIVE_FILTERS:
            # "+ 0" keeps the planner from serving the ORDER BY with the HNSW index
            hits = f"""SELECT e.sha256, (e.embedding <=> $1) + 0 AS distance FROM {t} e
                       WHERE e.sha256 IN (SELECT o.sha256 FROM ordinals_full_t o WHERE {where})
                       ORDER BY 2 LIMIT $2"""
        else:
            # Iterative scan: keep walking the HNSW graph until n rows pass the filter
            hits = f"""SELECT e.sha256, e.embedding <=> $1 AS distance FROM {t} e
                       WHERE EXISTS (SELECT 1 FROM ordinals_full_t o WHERE o.sha256 = e.sha256 AND {where})
                       ORDER BY e.embedding <=> $1 LIMIT $2"""
        args = [HalfVector(np.asarray(embedding, dtype=np.float32).ravel()), n, *filter_args]
        ctes = [f"hits AS MATERIALIZED ({hits})"]
        if keywords is None:
            ctes.append("ranked AS (SELECT sha256, 1 - distance AS score FROM hits)")
        else:
            args[1] = BLEND_CANDIDATES
            q, limit = f"${len(args) + 1}", f"${len(args) + 2}"
            args += [keywords, n]
            ctes += [
                f"""bm25 AS MATERIALIZED (
                      SELECT o.sha256, pdb.score(o.sequence_number) AS score FROM ordinals_full_t o
                      WHERE {BM25_MATCH.format(q=q)} {"AND " + where if where else ""}
                      ORDER BY pdb.score(o.sequence_number) DESC LIMIT $2)""",
                # BM25 ranks inscriptions: each content file takes its best one's rank. Only content
                # with a verdict that isn't blocked, as in the embedding tables.
                f"""keyword AS (
                      SELECT b.sha256, row_number() OVER (ORDER BY max(b.score) DESC) AS rank FROM bm25 b
                      JOIN content_moderation m ON m.sha256 = b.sha256
                      WHERE NOT coalesce({BLOCKED}, false) GROUP BY b.sha256)""",
                "dense AS (SELECT sha256, row_number() OVER (ORDER BY distance) AS rank FROM hits)",
                f"""ranked AS MATERIALIZED (
                      SELECT sha256, (coalesce(1.0 / ({RRF_K} + d.rank), 0) + coalesce(1.0 / ({RRF_K} + k.rank), 0))::float8 AS score
                      FROM dense d FULL JOIN keyword k USING (sha256)
                      ORDER BY score DESC LIMIT {limit})"""]
        query = f"""WITH {", ".join(ctes)}
                    SELECT o.*, r.score AS distance FROM ranked r
                    CROSS JOIN LATERAL (
                      SELECT * FROM ordinals_full_v o WHERE o.sha256 = r.sha256 {"AND " + where if where else ""}
                      -- "+ 0": ordering by the bare primary key makes the planner walk it end to end
                      -- filtering on sha256, instead of looking the sha256 up
                      ORDER BY o.sequence_number + 0 LIMIT 1
                    ) o
                    ORDER BY r.score DESC"""
        async with self.api_pool.acquire() as conn:
            async with conn.transaction(readonly=True):
                await conn.execute(f"SET LOCAL hnsw.ef_search = {HNSW_EF_SEARCH}")
                await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                await conn.execute(f"SET LOCAL hnsw.max_scan_tuples = {HNSW_MAX_SCAN_TUPLES}")
                records = await conn.fetch(query, *args)
        return [dict(record) for record in records]

    async def similar(self, modality, sha256, n, filters=None):
        """Inscriptions whose content is like a content file's. A file not embedded yet is embedded
        on the fly when the modality accepts it and it isn't blocked."""
        async with self.api_pool.acquire() as conn:
            row = await conn.fetchrow(f"select embedding from {table(modality)} where sha256 = $1", sha256)
            if row is not None:
                return await self.search(modality, row["embedding"].to_numpy(), n, filters)
            content = await conn.fetchrow(f"""select c.content_id, c.sha256, c.content, c.content_type, c.content_encoding
                from content c left join ordinals_full_t o on o.sequence_number = c.content_id
                left join content_moderation m on m.sha256 = c.sha256
                where c.sha256 = $1 and c.content is not null
                  and {modality.content_filter} and not coalesce({BLOCKED}, false)""", sha256)
        if content is None:
            return []
        embedded, _ = modality.embed_rows([content])
        return await self.search(modality, embedded[0][1], n, filters) if embedded else []

    async def get_embedding_count(self, modality):
        async with self.api_pool.acquire() as conn:
            # Planner estimate: an exact count scans the whole table
            return await conn.fetchval(f"select greatest(reltuples, 0)::bigint from pg_class where oid = '{table(modality)}'::regclass")

    async def get_all_embeddings(self, modality):
        async with self.api_pool.acquire() as conn:
            rows = await conn.fetch(f"select sha256, embedding from {table(modality)} order by content_id")
        shas = [row["sha256"] for row in rows]
        embeddings = np.stack([row["embedding"].to_numpy() for row in rows]).astype(np.float32)
        return shas, embeddings

    async def insert_dbscan_class(self, classes):
        async with self.api_pool.acquire() as conn:
            await conn.executemany("INSERT INTO dbscan (sha256, dbscan_class) VALUES ($1, $2) ON CONFLICT (sha256) DO UPDATE SET dbscan_class=EXCLUDED.dbscan_class", classes)

    async def get_dbclass(self, dbclass, n):
        async with self.api_pool.acquire() as conn:
            rows = await conn.fetch("""with a as (select sha256 from dbscan where dbscan_class = $1 limit $2),
                b as (select min(sequence_number) as sequence_number from ordinals o, a where o.sha256 in (a.sha256) group by o.sha256)
                select o.* from ordinals o, b where o.sequence_number in (b.sequence_number)""", dbclass, n)
        return [dict(row) for row in rows]
