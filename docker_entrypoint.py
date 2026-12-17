
import os
import sys
import subprocess


def main():

    print(
        "Starting Curriculum RAG bootstrap...",
        flush=True,
    )

    subprocess.run(
        [sys.executable, "bootstrap.py"],
        check=True,
    )

    print(
        "Bootstrap completed. Starting FastAPI...",
        flush=True,
    )

    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--workers",
            "1",
        ],
    )


if __name__ == "__main__":
    main()
