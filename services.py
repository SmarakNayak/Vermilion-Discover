# The Discover services and their ports. Each modality runs as its own service, in its own venv
# built from requirements/<service>.txt: models pin different library versions (WeMM needs exactly
# transformers 5.11, EmbeddingGemma 2 a newer one), and one model's crash or redeploy leaves the
# other searches up. Moderation is a service too; it gates the others through its cursor in the
# database. Vermilion's nginx routes /search_api/{modality}/ to these ports.
#
# No dependencies, so the deploy workflow runs it with the system python3 to list the services.
SERVICES = {"visual": 4080, "moderation": 4081, "audio": 4082, "text": 4083}
# Each service's share of the machine's cores, for its torch threads. Moderation gets half: it gates
# every embedding pass, and 16 threads instead of 8 classified 44% more images (on green's 32 cores,
# 2026-12-21; batching made no difference). The shares add up to more than one because audio and
# text sit mostly idle, waiting on moderation's cursor.
CORE_SHARE = {"visual": 1 / 4, "moderation": 1 / 2, "audio": 1 / 4, "text": 1 / 4}

if __name__ == "__main__":
    print("\n".join(SERVICES))
