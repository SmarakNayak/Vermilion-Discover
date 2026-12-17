import asyncio
import os
import threading
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request

from discover import Discover
from modalities import Visual

print("Creating app")
config_path = os.getenv("DISCOVER_CONFIG_PATH") or "ord.yaml"
# One instance per modality, shared by the API (to embed queries) and its indexing pass
visual = Visual()
discover = Discover(config_path, [visual])


@asynccontextmanager
async def lifespan(app: FastAPI):
    await discover.setup_db()
    # Each pass runs in its own thread, so slow embedding never holds up moderation
    passes = [discover.run_moderation()] + [discover.run_embedding(m) for m in discover.modalities]
    threads = [threading.Thread(target=asyncio.run, args=(p,)) for p in passes]
    for thread in threads:
        thread.start()
    yield  # the API serves now
    print("Stopping passes..")
    discover.stop = True
    for thread in threads:
        thread.join()


app = FastAPI(lifespan=lifespan)


def search_filters(collection, parent, category, min_height, max_height):
    return {"collection": collection, "parent": parent, "category": category, "min_height": min_height, "max_height": max_height}


@app.get("/")
async def hello_world():
    return "Hello, World!"


@app.get("/ntotal")
async def ntotal():
    return await discover.get_embedding_count(visual)


# Every search takes optional filters: collection (collection symbol), parent (parent inscription id),
# category (content category), min_height and max_height (genesis block height)
@app.get("/search/{search_term}")
async def search(search_term, n: int = 9, collection: Optional[str] = None, parent: Optional[str] = None,
                 category: Optional[str] = None, min_height: Optional[int] = None, max_height: Optional[int] = None):
    filters = search_filters(collection, parent, category, min_height, max_height)
    return await discover.search(visual, visual.embed_query(search_term), min(n, 50), filters)


@app.post("/search_by_image")
async def search_by_image(request: Request, n: int = 9, collection: Optional[str] = None, parent: Optional[str] = None,
                          category: Optional[str] = None, min_height: Optional[int] = None, max_height: Optional[int] = None):
    filters = search_filters(collection, parent, category, min_height, max_height)
    return await discover.search(visual, visual.embed_uploaded_image(await request.body()), min(n, 50), filters)


@app.get("/similar/{sha256}")
async def similar(sha256, n: int = 9, collection: Optional[str] = None, parent: Optional[str] = None,
                  category: Optional[str] = None, min_height: Optional[int] = None, max_height: Optional[int] = None):
    filters = search_filters(collection, parent, category, min_height, max_height)
    return await discover.similar(visual, sha256, min(n, 50), filters)


@app.get("/get_class/{dbclass}")
async def get_class(dbclass: int, n: int = 9):
    return await discover.get_dbclass(dbclass, n)


if __name__ == "__main__":
    uvicorn.run("main:app", port=4080, log_level="info")
