from sklearn.cluster import DBSCAN
import os
import datetime
from discover import Discover
import asyncio

def log(message):
    print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " + message, flush=True)

async def run_cluster():
    config_path = os.getenv("DISCOVER_CONFIG_PATH")
    if config_path is None:
        config_path = "ord.yaml"
    cluster = Discover()
    await cluster.initialize_api_pool(config_path)
    await cluster.create_dbscan_table()
    log("db initialized")
    shas, embeddings = await cluster.get_all_embeddings()
    log(f"{len(shas)} embeddings loaded")

    ordb = DBSCAN(eps=0.1, min_samples=10, metric="cosine")
    ordb.fit(embeddings)
    labels = ordb.labels_.tolist()
    log("dbscan complete")

    await cluster.insert_dbscan_class(list(zip(shas, labels)))
    log("classes inserted")

asyncio.run(run_cluster())
