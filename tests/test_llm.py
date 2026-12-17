
import json
import sys

from generation.llm_client import (
    generate_completion,
    MODEL_NAME,
)


sys.stdout.reconfigure(
    encoding="utf-8"
)


def main():

    print("=" * 65)
    print("OPEN-WEIGHT LLM CONNECTION TEST")
    print("=" * 65)

    print("Model:", MODEL_NAME)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Class 10 educational assistant. "
                "Answer only using the supplied context. "
                "Explain in simple Tamil. "
                "Use LaTeX for mathematical expressions. "
                "Do not invent additional facts."
            ),
        },
        {
            "role": "user",
            "content": (
                "Synthetic test context:\n"
                "A = {1, 2}, B = {3, 4}. "
                "The Cartesian product contains all "
                "ordered pairs (a, b), where a belongs "
                "to A and b belongs to B.\n\n"
                "Question: A × B கணக்கிடுக. "
                "படிப்படியாக விளக்குக."
            ),
        },
    ]

    result = generate_completion(
        messages
    )

    print("\nLLM CONNECTION: SUCCESS")

    print("\nGENERATED ANSWER\n")

    print(result["answer"])

    print("\n" + "=" * 65)
    print("GENERATION METRICS")
    print("=" * 65)

    metrics = {
        "model": result["model"],
        "finish_reason": result["finish_reason"],
        "usage": result["usage"],
        "generation_seconds": (
            result["generation_seconds"]
        ),
    }

    print(
        json.dumps(
            metrics,
            ensure_ascii=False,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
