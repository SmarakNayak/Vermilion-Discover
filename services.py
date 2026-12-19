# The Discover services and their ports. Each modality runs as its own service, in its own venv
# built from requirements/<service>.txt: models pin different library versions (WeMM needs exactly
# transformers 5.11, EmbeddingGemma 2 a newer one), and one model's crash or redeploy leaves the
# other searches up. Moderation is a service too; it gates the others through its cursor in the
# database. Vermilion's nginx routes /search_api/{modality}/ to these ports.
#
# No dependencies, so the deploy workflow runs it with the system python3 to list the services.
SERVICES = {"visual": 4080, "moderation": 4081, "audio": 4082, "text": 4083}

if __name__ == "__main__":
    print("\n".join(SERVICES))
