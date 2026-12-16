# Picks NSFW_THRESHOLD for the current model from moderation verdicts already made: every image
# blocked (automatically or by a person), images a person marked safe, and a random sample of
# images passed automatically. Run it again whenever the model changes.
#
# Usage: DISCOVER_CONFIG_PATH=<config for a database with verdicts> venv/bin/python calibrate_nsfw.py
# Only reads from that database.
import asyncio, os
import asyncpg, numpy as np, torch, yaml
from sentence_transformers import util
from discover import (MINOR_CONCEPTS, NSFW_CONCEPTS, ENCODE_BATCH, decompress, embeddable,
                      load_model, to_image)

SAFE_SAMPLE = 3000

async def fetch_labelled():
    config = yaml.safe_load(open(os.getenv("DISCOVER_CONFIG_PATH", "ord.yaml")))
    conn = await asyncpg.connect(host=config["db_host"], user=config["db_user"],
                                 password=config["db_password"], database=config["db_name"])
    await conn.execute("set default_transaction_read_only = on")
    verdict = "coalesce(m.human_override_moderation_flag, m.automated_moderation_flag)"
    images = "c.content_type like 'image/%' and c.content_type not like 'image/svg%' and c.content is not null"
    rows = await conn.fetch(f"""
        select c.sha256, c.content, c.content_type, c.content_encoding, {verdict} like 'BLOCKED%' as blocked
        from content_moderation m join content c on c.sha256 = m.sha256
        where {images} and ({verdict} like 'BLOCKED%' or m.human_override_moderation_flag is not null)
        union all
        select * from (
          select c.sha256, c.content, c.content_type, c.content_encoding, false
          from content c tablesample system (0.5) join content_moderation m on m.sha256 = c.sha256
          where {images} and {verdict} = 'SAFE_AUTOMATED' limit {SAFE_SAMPLE}) safe""")
    await conn.close()
    return rows

def main():
    rows = asyncio.run(fetch_labelled())
    model = load_model()
    concepts = model.encode(NSFW_CONCEPTS + MINOR_CONCEPTS)
    scores, labels = [], []
    batch, batch_labels = [], []
    def flush():
        if batch:
            vectors = model.encode(batch)
            scores.extend(torch.amax(util.cos_sim(torch.as_tensor(vectors), torch.as_tensor(concepts)), 1).tolist())
            labels.extend(batch_labels)
            batch.clear(); batch_labels.clear()
    for row in rows:
        try:
            batch.append(to_image(embeddable(row["content_type"], False), decompress(row["content"], row["content_encoding"])))
            batch_labels.append(row["blocked"])
        except Exception:
            continue
        if len(batch) == ENCODE_BATCH:
            flush()
            if len(scores) % 200 == 0:
                print(f"{len(scores)}/{len(rows)} embedded", flush=True)
    flush()
    scores, labels = np.array(scores), np.array(labels)
    print(f"{labels.sum()} blocked, {(~labels).sum()} safe")
    best = None
    for threshold in np.arange(0.05, 0.40, 0.005):
        flagged = scores >= threshold
        tp, fp, fn = (flagged & labels).sum(), (flagged & ~labels).sum(), (~flagged & labels).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        print(f"threshold {threshold:.3f}: precision {precision:.3f} recall {recall:.3f} f1 {f1:.3f}")
        if best is None or f1 > best[1]:
            best = (threshold, f1)
    print(f"best threshold by F1: {best[0]:.3f} (f1 {best[1]:.3f})")

if __name__ == "__main__":
    main()
