import os
import asyncio
from typing import Optional
from sentence_transformers import SentenceTransformer
import threading
from discover import Discover
from fastapi import FastAPI, Request
import uvicorn
from contextlib import asynccontextmanager

print("Creating app")
config_path = os.getenv("DISCOVER_CONFIG_PATH")
if config_path is None:
    config_path = "ord.yaml"
discover = Discover()
model = SentenceTransformer('clip-ViT-L-14')

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Setup database & api pool
    await discover.setup_db(config_path)
    # Start update thread
    index_thread = threading.Thread(target=asyncio.run, args=(discover.update_index(model, config_path),))
    index_thread.start()
    yield ## api server can run now
    # Stop index thread
    print("cleaning up")
    discover.stop_indexer = True
    print("FastAPI exited, waiting on index thread to finish..")
    index_thread.join()

app = FastAPI(lifespan=lifespan)

def search_filters(collection, parent, category, min_height, max_height):
    return {"collection": collection, "parent": parent, "category": category, "min_height": min_height, "max_height": max_height}

@app.get("/")
async def hello_world():
    return "Hello, World!"

@app.get("/ntotal")
async def ntotal():
    return await discover.get_embedding_count()

# Every search takes optional filters: collection (collection symbol), parent (parent inscription id),
# category (content category), min_height and max_height (genesis block height)
@app.get("/search/{search_term}")
async def search(search_term, n: int = 9, collection: Optional[str] = None, parent: Optional[str] = None,
                 category: Optional[str] = None, min_height: Optional[int] = None, max_height: Optional[int] = None):
    filters = search_filters(collection, parent, category, min_height, max_height)
    return await discover.get_text_to_inscription_numbers(model, search_term, min(n, 50), filters)

@app.post("/search_by_image")
async def search_by_image(request: Request, n: int = 9, collection: Optional[str] = None, parent: Optional[str] = None,
                          category: Optional[str] = None, min_height: Optional[int] = None, max_height: Optional[int] = None):
    image_binary = await request.body()
    filters = search_filters(collection, parent, category, min_height, max_height)
    return await discover.get_image_to_inscription_numbers(model, image_binary, min(n, 50), filters)

@app.get("/similar/{sha256}")
async def similar(sha256, n: int = 9, collection: Optional[str] = None, parent: Optional[str] = None,
                  category: Optional[str] = None, min_height: Optional[int] = None, max_height: Optional[int] = None):
    filters = search_filters(collection, parent, category, min_height, max_height)
    return await discover.get_similar_images(model, sha256, min(n, 50), filters)

@app.get("/get_class/{dbclass}")
async def get_class(dbclass: int, n: int = 9):
    return await discover.get_dbclass_to_inscription_numbers(dbclass, n)

if __name__ == "__main__":
    print("main hit")
    uvicorn.run("main:app", port=4080, log_level="info")
