import os
import csv
from discover import Discover
from modalities import MODALITIES
import asyncio

async def run_override():
    config_path = os.getenv("DISCOVER_CONFIG_PATH")
    if config_path is None:
        config_path = "ord.yaml"
    # Modality classes, not instances: overrides need the embeddings tables but no models
    overrider = Discover(config_path, MODALITIES)
    await overrider.setup_db()

    with open('override.csv') as f:
        next(f)
        data = [tuple(line) for line in csv.reader(f)]
    await overrider.insert_moderation_overrides(data)

    with open('override.csv') as f:
        next(f)
        blocked_shas = []
        for line in csv.reader(f):
            sha = line[0]
            flag = line[1]
            if "BLOCKED" in flag:
                blocked_shas.append((sha,))
        await overrider.delete_blocked_content(blocked_shas)

asyncio.run(run_override())