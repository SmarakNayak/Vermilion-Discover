# Compares audio embedding models for searching audio inscriptions. Audio has almost no labels,
# so the tests label themselves:
# - fragment: embed the first half of each clip and see how often its own second half ranks first
#   (recall@1, MRR@10). Measures audio understanding, not text matching.
# - collections: each collection's name as a text query; its own clips are the relevant ones (p@10).
# It also saves each model's top clips for everyday queries, for a human sanity check.
#
# Usage: DISCOVER_CONFIG_PATH=<config for a database with content> python audio_bakeoff.py [model ...]
# Only reads from that database. Clips are decoded once (needs asyncpg and torchcodec) and cached
# in audio_clips.pkl; after that the script needs only numpy, scipy and torch, so it also runs in
# the separate environments some models need.
import asyncio, json, os, pickle, sys, tempfile, time
import numpy as np, torch
from scipy.io import wavfile
from scipy.signal import resample_poly

CACHE = "audio_clips.pkl"
OUT = "audio_results"
# Clips are cached at 48 kHz (what CLAP takes) and resampled down for models that want 16 kHz
RATE = 48000
MAX_SECONDS = 30
MIN_FRAGMENT_SECONDS = 4
MIN_COLLECTION = 8
# Recorded audio only (tracker and MIDI files describe notes, not sound), as the exact content_type
# values found on chain: equality is what the content type index serves
AUDIO_TYPES = ("audio/mpeg", "audio/ogg", "audio/ogg;codecs=opus", "audio/x-m4a", "audio/wav", "audio/opus", "audio/mp4", "audio/flac")
SANITY_QUERIES = ["drum loop", "piano melody", "spoken word", "chiptune video game music", "singing", "ambient noise"]


async def fetch_sample():
    import asyncpg, yaml
    config = yaml.safe_load(open(os.getenv("DISCOVER_CONFIG_PATH", "ord.yaml")))
    conn = await asyncpg.connect(host=config["db_host"], user=config["db_user"],
                                 password=config["db_password"], database=config["db_name"])
    await conn.execute("set default_transaction_read_only = on")
    rows = await conn.fetch("""select c.sha256, c.content, c.content_encoding, c.content_type,
            (select o.collection_name from ordinals_full_t o where o.sha256 = c.sha256 and o.collection_name is not null limit 1) collection_name,
            -- "+ 0": a bare min(number) makes the planner walk the number index looking for the sha256
            (select min(o.number + 0) from ordinals_full_t o where o.sha256 = c.sha256) number
        from content c where c.sha256 in (select sha256 from ordinals_full_t where content_type = any($1))
          and c.content is not null""", list(AUDIO_TYPES))
    await conn.close()
    return [dict(r) | {"content": bytes(r["content"])} for r in rows]


def decode_sample():
    from torchcodec.decoders import AudioDecoder
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from media import decompress
    out = []
    for r in asyncio.run(fetch_sample()):
        try:
            samples = AudioDecoder(decompress(r["content"], r["content_encoding"]), sample_rate=RATE, num_channels=1).get_all_samples()
            wave = samples.data[0].numpy()[: RATE * MAX_SECONDS]
            if len(wave) > RATE // 2:
                pcm = (np.clip(wave, -1, 1) * 32767).astype(np.int16)
                out.append((r["sha256"], r["number"], r["collection_name"], pcm))
        except Exception:
            continue
    return out


def clips():
    """Decoded clips: [(sha256, number, collection_name, mono 48 kHz float32 waveform)]."""
    if not os.path.exists(CACHE):
        pickle.dump(decode_sample(), open(CACHE, "wb"))
    return [(sha, number, name, pcm.astype(np.float32) / 32767) for sha, number, name, pcm in pickle.load(open(CACHE, "rb"))]


def at(wave, rate):
    return wave if rate == RATE else resample_poly(wave, rate, RATE).astype(np.float32)


class WavFiles:
    """Clips written as 16 kHz WAV files, for models that take file paths."""
    def __init__(self, waves):
        self.dir = tempfile.TemporaryDirectory()
        self.paths = []
        for i, wave in enumerate(waves):
            path = os.path.join(self.dir.name, f"{i}.wav")
            wavfile.write(path, 16000, at(wave, 16000))
            self.paths.append(path)


def clap(model_id):
    from transformers import ClapModel, ClapProcessor
    model, processor = ClapModel.from_pretrained(model_id).eval(), ClapProcessor.from_pretrained(model_id)
    def audio(waves):
        out = []
        for wave in waves:
            inputs = processor(audio=[wave], sampling_rate=RATE, return_tensors="pt")
            with torch.no_grad():
                # transformers 5 returns an output object; pooler_output is the projected embedding
                out.append(model.get_audio_features(**inputs).pooler_output[0].numpy())
        return np.stack(out)
    def text(queries):
        with torch.no_grad():
            return model.get_text_features(**processor(text=queries, padding=True, return_tensors="pt")).pooler_output.numpy()
    return audio, text


def sentence_transformers(model_id, asym=False, prompts=None, **kwargs):
    from sentence_transformers import SentenceTransformer
    if kwargs.pop("no_hub_kernels", False):
        # WeMM's code kernelizes a function it never registers as a hub kernel; skip on CPU
        import transformers.integrations as ti
        ti.use_kernelized_func = lambda *fns: (lambda cls: cls)
    model = SentenceTransformer(model_id, device="cpu", **kwargs)
    if asym:
        doc, query = model.encode_document, model.encode_query
    elif prompts:
        doc = lambda x, **k: model.encode(x, prompt_name=prompts[1], **k)
        query = lambda x, **k: model.encode(x, prompt_name=prompts[0], **k)
    else:
        doc = query = model.encode
    def audio(waves):
        files = WavFiles(waves)
        return np.concatenate([doc([{"audio": p}], convert_to_numpy=True) for p in files.paths])
    def text(queries):
        return query(queries, convert_to_numpy=True)
    return audio, text


def omni_embed_mini(repo):
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).eval()
    processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    def embed(messages, **kw):
        inputs = processor.apply_chat_template(messages, tokenize=True, return_tensors="pt", **kw)
        with torch.no_grad():
            return model(**inputs).pooler_output[0].float().numpy()
    def audio(waves):
        files = WavFiles(waves)
        return np.stack([embed([{"role": "user", "content": [{"type": "audio", "audio": p}]}], role="passage") for p in files.paths])
    def text(queries):
        return np.stack([embed([{"role": "user", "content": q}], role="query", text_recipe="chat") for q in queries])
    return audio, text


MODELS = {
    "laion/larger_clap_general": lambda: clap("laion/larger_clap_general"),
    "laion/larger_clap_music_and_speech": lambda: clap("laion/larger_clap_music_and_speech"),
    "laion/clap-htsat-unfused": lambda: clap("laion/clap-htsat-unfused"),
    "google/embeddinggemma-2": lambda: sentence_transformers("google/embeddinggemma-2", prompts=("SearchQuery", "Document"), model_kwargs={"dtype": torch.float32}),
    "tencent/WeMM-Embedding-Omni-0.9B": lambda: sentence_transformers("tencent/WeMM-Embedding-Omni-0.9B", asym=True, trust_remote_code=True, no_hub_kernels=True),
    "tencent/WeMM-Embedding-Omni-9B": lambda: sentence_transformers("tencent/WeMM-Embedding-Omni-9B", asym=True, trust_remote_code=True, no_hub_kernels=True),
    "MBZUAI/Omni-Embed-Mini-0.9B": lambda: omni_embed_mini("MBZUAI/Omni-Embed-Mini-0.9B"),
    "MBZUAI/Omni-Embed-Mini-2.3B": lambda: omni_embed_mini("MBZUAI/Omni-Embed-Mini-2.3B"),
}


def normalise(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def evaluate(model_id, data):
    embed_audio, embed_text = MODELS[model_id]()
    # fragment test on clips long enough to halve
    long = [w for _, _, _, w in data if len(w) >= RATE * MIN_FRAGMENT_SECONDS]
    t0 = time.time()
    a = normalise(embed_audio([w[: len(w) // 2] for w in long]))
    b = normalise(embed_audio([w[len(w) // 2:] for w in long]))
    seconds = time.time() - t0
    position = np.array([np.where((-(a @ b.T))[i].argsort() == i)[0][0] for i in range(len(long))])
    # collection queries and sanity queries over whole clips
    full = normalise(embed_audio([w for _, _, _, w in data]))
    names = np.array([c or "" for _, _, c, _ in data])
    collections = [c for c in set(names) if c and (names == c).sum() >= MIN_COLLECTION]
    queries = collections + SANITY_QUERIES
    q = normalise(embed_text(queries))
    precision = {c: float((names[np.argsort(-(full @ q[i]))[:10]] == c).mean()) for i, c in enumerate(collections)}
    sanity = {s: [int(data[j][1]) for j in np.argsort(-(full @ q[len(collections) + i]))[:5]] for i, s in enumerate(SANITY_QUERIES)}
    result = dict(model=model_id, clips=len(data), fragment_clips=len(long), clips_per_second=round(2 * len(long) / seconds, 2),
                  fragment_recall1=round(float((position == 0).mean()), 3),
                  fragment_mrr10=round(float(np.where(position < 10, 1 / (position + 1), 0).mean()), 3),
                  collection_precision10=round(float(np.mean(list(precision.values()))), 3),
                  collections={c: round(p, 2) for c, p in precision.items()}, sanity_top5_numbers=sanity)
    os.makedirs(OUT, exist_ok=True)
    json.dump(result, open(f"{OUT}/{model_id.replace('/', '_')}.json", "w"), indent=1)
    return {k: v for k, v in result.items() if k not in ("sanity_top5_numbers", "collections")}


def main():
    torch.set_num_threads(16)
    data = clips()
    print(f"{len(data)} clips", flush=True)
    for model_id in sys.argv[1:] or MODELS:
        try:
            print(evaluate(model_id, data), flush=True)
        except Exception as e:
            print({"model": model_id, "error": f"{type(e).__name__}: {e}"[:300]}, flush=True)


if __name__ == "__main__":
    main()
