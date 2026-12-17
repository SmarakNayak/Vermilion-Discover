# Compares NSFW image classifiers for moderation against verdicts already made: every image blocked
# (automatically or by a person), images a person marked safe, and a random sample of images passed
# automatically. Reports precision, recall, the false-flag rate on safe images, and speed.
#
# Usage: DISCOVER_CONFIG_PATH=<config for a database with verdicts> venv/bin/python moderation_bakeoff.py [model ...]
# Only reads from that database. The labelled set is cached in moderation_set.pkl.
import asyncio, os, pickle, time
import asyncpg, numpy as np, torch, yaml
from media import decompress, open_image
from moderation import Moderator

SAFE_SAMPLE = 3000
CACHE = "moderation_set.pkl"
MODELS = [
    "Falconsai/nsfw_image_detection",
    "Marqo/nsfw-image-detection-384",
    "AdamCodd/vit-base-nsfw-detector",
    "Freepik/nsfw_image_detector",
    "giacomoarienti/nsfw-classifier",
]


async def fetch_labelled():
    config = yaml.safe_load(open(os.getenv("DISCOVER_CONFIG_PATH", "ord.yaml")))
    conn = await asyncpg.connect(host=config["db_host"], user=config["db_user"],
                                 password=config["db_password"], database=config["db_name"])
    await conn.execute("set default_transaction_read_only = on")
    verdict = "coalesce(m.human_override_moderation_flag, m.automated_moderation_flag)"
    images = "c.content_type like 'image/%' and c.content_type not like 'image/svg%' and c.content is not null"
    rows = await conn.fetch(f"""
        select c.content, c.content_encoding, {verdict} like 'BLOCKED%' as blocked
        from content_moderation m join content c on c.sha256 = m.sha256
        where {images} and ({verdict} like 'BLOCKED%' or m.human_override_moderation_flag is not null)
        union all
        select * from (
          select c.content, c.content_encoding, false
          from content c tablesample system (0.5) join content_moderation m on m.sha256 = c.sha256
          where {images} and {verdict} = 'SAFE_AUTOMATED' limit {SAFE_SAMPLE}) safe""")
    await conn.close()
    return [(bytes(r["content"]), r["content_encoding"], r["blocked"]) for r in rows]


def labelled_images():
    if not os.path.exists(CACHE):
        pickle.dump(asyncio.run(fetch_labelled()), open(CACHE, "wb"))
    images, labels = [], []
    for content, encoding, blocked in pickle.load(open(CACHE, "rb")):
        try:
            images.append(open_image(decompress(content, encoding)))
            labels.append(blocked)
        except Exception:
            continue
    return images, np.array(labels)


def evaluate(model_id, images, labels):
    moderator = Moderator(model_id)
    t0 = time.time()
    scores = np.array(moderator.nsfw_scores(images))
    seconds = time.time() - t0
    best = None
    for threshold in np.arange(0.05, 1.0, 0.05):
        flagged = scores >= threshold
        tp, fp, fn = (flagged & labels).sum(), (flagged & ~labels).sum(), (~flagged & labels).sum()
        precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        false_flag_rate = fp / max((~labels).sum(), 1)
        if best is None or f1 > best["f1"]:
            best = dict(threshold=round(float(threshold), 2), precision=round(float(precision), 3), recall=round(float(recall), 3),
                        f1=round(float(f1), 3), false_flag_rate=round(float(false_flag_rate), 4))
    return dict(model=model_id, images_per_second=round(len(images) / seconds, 1), **best)


def main():
    import sys
    torch.set_num_threads(16)
    images, labels = labelled_images()
    print(f"{labels.sum()} blocked, {(~labels).sum()} safe", flush=True)
    for model_id in sys.argv[1:] or MODELS:
        try:
            print(evaluate(model_id, images, labels), flush=True)
        except Exception as e:
            print({"model": model_id, "error": f"{type(e).__name__}: {e}"[:300]}, flush=True)


if __name__ == "__main__":
    main()
