from time import perf_counter
from statistics import mean

from app.db.session import SessionLocal

from app.services.embedding_service import (
    EmbeddingService
)

from app.services.retrieval_service import (
    RetrievalService
)


QUESTIONS = [
    "How much paid vacation can I take?",
    "Can I work from home?",
    "How long should my password be?",
    "Can I claim business meal expenses?",
    "How often are performance reviews conducted?"
]

TOP_K = 5

retrieval_service = RetrievalService()
embedding_service = EmbeddingService()

recall_scores = []
exact_times = []
approximate_times = []

try:

    for question in QUESTIONS:

        # Generate one embedding and reuse it.

        query_embedding = (
            embedding_service.embed_query(
                question
            )
        )

        with SessionLocal() as db:

            started_at = perf_counter()

            exact_results = (
                retrieval_service.retrieve_chunks(
                    db=db,
                    query_embedding=query_embedding,
                    top_k=TOP_K,
                    min_similarity=-1.0,
                    exact_search=True
                )
            )

            exact_time = (
                perf_counter() - started_at
            ) * 1000

        # A separate session prevents the exact
        # search planner settings from carrying over.

        with SessionLocal() as db:

            started_at = perf_counter()

            approximate_results = (
                retrieval_service.retrieve_chunks(
                    db=db,
                    query_embedding=query_embedding,
                    top_k=TOP_K,
                    min_similarity=-1.0,
                    exact_search=False
                )
            )

            approximate_time = (
                perf_counter() - started_at
            ) * 1000

        exact_ids = {
            result.chunk_id
            for result in exact_results
        }

        approximate_ids = {
            result.chunk_id
            for result in approximate_results
        }

        recall = (
            len(exact_ids & approximate_ids)
            / len(exact_ids)
            if exact_ids
            else None
        )

        if recall is not None:
            recall_scores.append(recall)

        exact_times.append(exact_time)

        approximate_times.append(
            approximate_time
        )

        print("\n" + "=" * 60)

        print(f"Question: {question}")

        print(
            "Exact results:",
            [
                result.chunk_id
                for result in exact_results
            ]
        )

        print(
            "Approximate results:",
            [
                result.chunk_id
                for result in approximate_results
            ]
        )

        print(
            f"Exact search: {exact_time:.2f} ms"
        )

        print(
            f"Approximate search: "
            f"{approximate_time:.2f} ms"
        )

        if recall is not None:

            print(
                f"Recall@{TOP_K}: "
                f"{recall * 100:.2f}%"
            )

        else:

            print("Recall: N/A (no indexed results)")

    print("\n" + "=" * 60)

    print("BENCHMARK SUMMARY")

    if recall_scores:

        print(
            f"Average recall: "
            f"{mean(recall_scores) * 100:.2f}%"
        )

    print(
        f"Average exact search: "
        f"{mean(exact_times):.2f} ms"
    )

    print(
        f"Average approximate search: "
        f"{mean(approximate_times):.2f} ms"
    )

finally:

    embedding_service.close()
