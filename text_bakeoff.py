# Compares text embedding models for searching text and code inscriptions. There are no labelled
# queries, so both tests label themselves from a sample of real files:
# - fragment: embed the first half of each file and see how often its own second half ranks first
#   among all second halves (recall@1, MRR@10). Measures understanding of code and text, not wording.
# - topics: natural-language queries whose relevant files are marked by unambiguous patterns in the
#   files themselves (precision@10).
#
# Usage: DISCOVER_CONFIG_PATH=<config for a database with content> venv/bin/python text_bakeoff.py [model ...]
# Only reads from that database. The sample is cached in text_set.pkl.
import asyncio, os, pickle, re, sys, time
import asyncpg, numpy as np, torch, yaml
from sentence_transformers import SentenceTransformer
from media import decompress

CACHE = "text_set.pkl"
PER_TYPE = {"text/html": 1500, "text/plain": 1000, "application/json": 800, "text/javascript": 800,
            "application/javascript": 300, "text/markdown": 300, "text/css": 300}
# Types with millions of files, sampled rather than read in full: type -> percent of rows sampled.
# Few plain-text files are long enough, so it gets a bigger slice.
COMMON_TYPES = {"text/html": 1, "text/plain": 5, "application/json": 1}
MIN_CHARS = 400
MAX_CHARS = 8000  # longer files are cut, to bound encoding cost
MAX_TOKENS = 1024

# Query/document prompts as each model card specifies: prompt names (sentence-transformers prompts
# shipped with the model) or literal prefixes
MODELS = {
    "google/embeddinggemma-300m": dict(query_prompt="query", doc_prompt="document"),
    "google/embeddinggemma-2": dict(query_prompt="SearchQuery", doc_prompt="Document"),
    "Qwen/Qwen3-Embedding-0.6B": dict(query_prompt="query"),
    "Qwen/Qwen3-Embedding-4B": dict(query_prompt="query"),
    "Qwen/Qwen3-Embedding-8B": dict(query_prompt="query"),
    "BAAI/bge-m3": dict(),
    "jinaai/jina-code-embeddings-0.5b": dict(query_prompt="nl2code_query", doc_prompt="nl2code_document", trust_remote_code=True),
    "jinaai/jina-code-embeddings-1.5b": dict(query_prompt="nl2code_query", doc_prompt="nl2code_document", trust_remote_code=True),
    "nomic-ai/CodeRankEmbed": dict(query_prefix="Represent this query for searching relevant code: ", trust_remote_code=True),
    "nomic-ai/nomic-embed-code": dict(query_prefix="Represent this query for searching relevant code: ", trust_remote_code=True),
}

# (query, pattern marking relevant files)
TOPICS = [
    ("p5.js generative art sketch", r"createCanvas\s*\(|new p5\s*\(|p5\.min\.js"),
    ("three.js 3D scene", r"\bTHREE\.|WebGLRenderer|three\.module"),
    ("GLSL fragment shader", r"gl_FragColor|precision (lowp|mediump|highp) float"),
    ("SVG or CSS animation", r"<animate|@keyframes"),
    ("music synthesizer using the Web Audio API", r"new (window\.)?AudioContext|\bTone\."),
    ("the Bitcoin whitepaper", r"[Pp]eer-to-[Pp]eer [Ee]lectronic [Cc]ash"),
    ("JSON metadata with traits and attributes", r"\"(trait_type|attributes)\""),
    ("on-chain game with a player and a score", r"(?s)(player|Player).*(score|Score)"),
]


async def fetch_sample():
    config = yaml.safe_load(open(os.getenv("DISCOVER_CONFIG_PATH", "ord.yaml")))
    conn = await asyncpg.connect(host=config["db_host"], user=config["db_user"],
                                 password=config["db_password"], database=config["db_name"])
    await conn.execute("set default_transaction_read_only = on")
    out = []
    for content_type, n in PER_TYPE.items():
        # The content type index finds every file of the rare types; the common ones are sampled
        sample = f"tablesample system ({COMMON_TYPES[content_type]})" if content_type in COMMON_TYPES else ""
        rows = await conn.fetch(f"""select c.content, c.content_encoding from content c where c.sha256 in (
                select sha256 from ordinals_full_t {sample}
                where (content_type = $1 or content_type like $1 || ';%') and content_length >= {MIN_CHARS // 4}
                order by random() limit {n * 3})
              and c.content is not null""", content_type)
        out += [(content_type, bytes(r["content"]), r["content_encoding"]) for r in rows]
    await conn.close()
    return out


def sample():
    if not os.path.exists(CACHE):
        pickle.dump(asyncio.run(fetch_sample()), open(CACHE, "wb"))
    brc20 = re.compile(r'"p"\s*:\s*"brc-?20"')
    docs, counts = [], {}
    for content_type, content, encoding in pickle.load(open(CACHE, "rb")):
        try:
            text = decompress(content, encoding).decode("utf-8")
        except Exception:
            continue
        if len(text) < MIN_CHARS or brc20.search(text) or counts.get(content_type, 0) >= PER_TYPE[content_type]:
            continue
        counts[content_type] = counts.get(content_type, 0) + 1
        docs.append(text[:MAX_CHARS])
    return docs, counts


def encode(model, cfg, texts, query):
    prompt = cfg.get("query_prompt" if query else "doc_prompt")
    prefix = cfg.get("query_prefix", "") if query else ""
    kw = {"prompt_name": prompt} if prompt else {}
    return model.encode([prefix + t for t in texts], batch_size=8, normalize_embeddings=True, convert_to_numpy=True, **kw)


def evaluate(model_id, docs):
    cfg = MODELS[model_id]
    model = SentenceTransformer(model_id, device="cpu", trust_remote_code=cfg.get("trust_remote_code", False))
    model.max_seq_length = MAX_TOKENS
    # fragment test: split at a line break near the middle
    firsts, seconds = [], []
    for d in docs:
        cut = d.rfind("\n", 0, len(d) // 2)
        cut = cut if cut > len(d) // 4 else len(d) // 2
        firsts.append(d[:cut])
        seconds.append(d[cut:])
    t0 = time.time()
    a, b = encode(model, cfg, firsts, False), encode(model, cfg, seconds, False)
    seconds_taken = time.time() - t0
    ranks = (-(a @ b.T)).argsort(axis=1)
    position = np.array([np.where(ranks[i] == i)[0][0] for i in range(len(docs))])
    recall1 = float((position == 0).mean())
    mrr10 = float(np.where(position < 10, 1 / (position + 1), 0).mean())
    # topic test
    full = encode(model, cfg, docs, False)
    precisions = {}
    for query, pattern in TOPICS:
        relevant = np.array([bool(re.search(pattern, d)) for d in docs])
        if relevant.sum() < 5:
            continue
        top = np.argsort(-(full @ encode(model, cfg, [query], True)[0]))[:10]
        precisions[query] = float(relevant[top].mean())
    return dict(model=model_id, docs_per_second=round(2 * len(docs) / seconds_taken, 1), fragment_recall1=round(recall1, 3),
                fragment_mrr10=round(mrr10, 3), topic_precision10=round(float(np.mean(list(precisions.values()))), 3),
                topics={q: round(p, 2) for q, p in precisions.items()})


def main():
    torch.set_num_threads(16)
    docs, counts = sample()
    print(f"{len(docs)} documents: {counts}", flush=True)
    for model_id in sys.argv[1:] or MODELS:
        try:
            print(evaluate(model_id, docs), flush=True)
        except Exception as e:
            print({"model": model_id, "error": f"{type(e).__name__}: {e}"[:300]}, flush=True)


if __name__ == "__main__":
    main()
