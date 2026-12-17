"""Rebuild the single curriculum index using the validated ingestion service."""
import json
from bootstrap import validate_inputs, wait_for_qdrant, initialize_aliases
from api.ingestion_service import run_ingestion_service


def main():
    validate_inputs()
    client = wait_for_qdrant()
    initialize_aliases(client)
    report = run_ingestion_service()
    print(json.dumps(report, ensure_ascii=False, indent=4))


if __name__ == "__main__":
    main()
