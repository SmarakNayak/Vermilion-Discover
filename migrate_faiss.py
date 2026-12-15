# One-off: copy the vectors in the faiss index (ivf_index.bin) into the image_embeddings table, then
# build its HNSW index. Run once, with the discover service stopped, before starting the pgvector
# version of the service; it refuses to run if image_embeddings already has rows.
#
# Usage: DISCOVER_CONFIG_PATH=/home/ubuntu/ord.yaml venv/bin/python migrate_faiss.py [ivf_index.bin]
import asyncio
import os
import sys
import time

import faiss
import numpy as np
from pgvector import HalfVector

from discover import Discover

BATCH = 50000

def log(message):
    print(time.strftime("%H:%M:%S") + " " + message, flush=True)

async def migrate(index_path, config_path):
    discover = Discover()
    await discover.initialize_api_pool(config_path)
    await discover.create_embedding_table(with_hnsw=False)
    async with discover.api_pool.acquire() as conn:
        if await conn.fetchval("select exists (select 1 from image_embeddings)"):
            log("image_embeddings already has rows, nothing to do")
            return
        # Bulk loading into an HNSW index is far slower than building it once at the end
        await conn.execute("DROP INDEX IF EXISTS index_image_embeddings_hnsw")

    index = faiss.read_index(index_path)
    if isinstance(index, faiss.IndexIVF):
        index.make_direct_map()
    log(f"{index.ntotal} vectors in {index_path}")

    async with discover.api_pool.acquire() as conn:
        mapping = await conn.fetch("""select distinct on (f.faiss_id) f.faiss_id, f.sha256, c.content_id
                                      from faiss f join content c on c.sha256 = f.sha256
                                      where f.faiss_id < $1 order by f.faiss_id, c.content_id""", index.ntotal)
    log(f"{len(mapping)} vectors have a sha256 and content_id")

    copied = 0
    async with discover.api_pool.acquire() as conn:
        for start in range(0, len(mapping), BATCH):
            batch = mapping[start:start + BATCH]
            ids = np.array([row["faiss_id"] for row in batch], dtype=np.int64)
            vectors = np.stack([index.reconstruct(int(i)) for i in ids])
            records = [(row["sha256"], row["content_id"], HalfVector(vector)) for row, vector in zip(batch, vectors)]
            await conn.copy_records_to_table("image_embeddings", records=records, columns=["sha256", "content_id", "embedding"])
            copied += len(records)
            log(f"copied {copied}/{len(mapping)}")

        log("building HNSW index")
        await conn.execute("SET maintenance_work_mem = '8GB'")
        await conn.execute("SET max_parallel_maintenance_workers = 7")
        await conn.execute("CREATE INDEX index_image_embeddings_hnsw ON image_embeddings USING hnsw (embedding halfvec_cosine_ops)")
        await conn.execute("ANALYZE image_embeddings")
    log("done")

if __name__ == "__main__":
    config_path = os.getenv("DISCOVER_CONFIG_PATH") or "ord.yaml"
    asyncio.run(migrate(sys.argv[1] if len(sys.argv) > 1 else "ivf_index.bin", config_path))
