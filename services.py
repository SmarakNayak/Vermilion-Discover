# The Discover services and their ports. Each modality runs as its own service, in its own venv
# built from requirements/<service>.txt: models pin different library versions (WeMM needs exactly
# transformers 5.11, EmbeddingGemma 2 a newer one), and one model's crash or redeploy leaves the
# other searches up. Moderation is a service too; it gates the others through its cursor in the
# database. Vermilion's nginx routes /search_api/{modality}/ to these ports.
#
# No dependencies, so the deploy workflow runs it with the system python3 to list the services.
SERVICES = {"visual": 4080, "moderation": 4081, "audio": 4082, "text": 4083}
# Each service's share of the machine's cores, for its torch threads. Visual gets half: it's
# by far the slowest pass. Moderation ran only about 12% faster with half, and slowed visual by 25%
# (green, 32 cores, December 2026). The shares add up to more than one because audio, and any pass
# that has caught up, sits idle.
CORE_SHARE = {"visual": 1 / 2, "moderation": 1 / 4, "audio": 1 / 4, "text": 1 / 4}

if __name__ == "__main__":
    print("\n".join(SERVICES))
