# Automated moderation: an NSFW image classifier, separate from the search models so moderation
# keeps up with new inscriptions however slow embedding is. The manual override list
# (override.csv) is the main defence; this catches what nobody has flagged yet.
from transformers import pipeline

# Chosen by moderation_bakeoff.py (2026-12-17) against earlier verdicts: 584 blocked images
# (mostly CLIP's automated calls) and 3,000 it passed. Of five classifiers, Freepik's was the most
# precise. At 0.5 it flags 0.1% of the passed images (CLIP's own block rate is about 0.03%) and 97%
# of its flags agree; its 15% recall is against CLIP's calls, which were themselves unreliable.
NSFW_MODEL = "Freepik/nsfw_image_detector"
NSFW_THRESHOLD = 0.5
# Labels counted as NSFW, across the label sets classifiers use
NSFW_LABELS = {"nsfw", "porn", "hentai", "sexy", "explicit", "medium", "high"}
BATCH = 16


class Moderator:
    def __init__(self, model_id=NSFW_MODEL):
        self.classify = pipeline("image-classification", model=model_id, device="cpu", top_k=None)

    def nsfw_scores(self, images):
        scores = []
        for i in range(0, len(images), BATCH):
            for result in self.classify(images[i:i + BATCH]):
                scores.append(sum(r["score"] for r in result if r["label"].lower() in NSFW_LABELS))
        return scores

    def verdicts(self, images):
        """Per image: (flag, score), the flag being BLOCKED_NSFW_AUTOMATED or SAFE_AUTOMATED."""
        return [("BLOCKED_NSFW_AUTOMATED" if score >= NSFW_THRESHOLD else "SAFE_AUTOMATED", score)
                for score in self.nsfw_scores(images)]
