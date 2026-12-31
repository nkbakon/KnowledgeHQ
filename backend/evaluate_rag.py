import re

from statistics import mean

from app.db.session import SessionLocal

from app.schemas.chat import ChatRequest

from app.services.rag_service import RAGService


TEST_CASES = [
    {
        "question": (
            "How much paid vacation can I take?"
        ),
        "expected_status": "answered",
        "expected_pattern": r"\b14\b"
    },
    {
        "question": (
            "Can I work from home?"
        ),
        "expected_status": "answered",
        "expected_pattern": r"\b(two|2)\b"
    },
    {
        "question": (
            "How long should my password be?"
        ),
        "expected_status": "answered",
        "expected_pattern": r"\b12\b"
    },
    {
        "question": (
            "How much can I claim for a business meal?"
        ),
        "expected_status": "answered",
        "expected_pattern": r"\b50\b"
    },
    {
        "question": (
            "What is the employee stock option policy?"
        ),
        "expected_status": "insufficient_information",
        "expected_pattern": None
    }
]


service = RAGService()

passed = 0

latencies = []

total_tokens = 0


for case in TEST_CASES:

    print("\n" + "=" * 60)

    print("QUESTION:", case["question"])

    try:

        with SessionLocal() as db:

            response = service.answer_question(
                db=db,
                request=ChatRequest(
                    question=case["question"]
                )
            )

    except Exception as exc:

        print(
            "ERROR:",
            type(exc).__name__
        )

        continue

    print("ANSWER:", response.answer)

    print("STATUS:", response.status)

    print(
        "CITATIONS:",
        len(response.citations)
    )

    status_matches = (
        response.status
        == case["expected_status"]
    )

    expected_pattern = (
        case["expected_pattern"]
    )

    content_matches = (
        expected_pattern is None
        or re.search(
            expected_pattern,
            response.answer,
            re.IGNORECASE
        ) is not None
    )

    citations_valid = (
        len(response.citations) > 0
        if response.status in (
            "answered",
            "partial"
        )
        else len(response.citations) == 0
    )

    test_passed = (
        status_matches
        and content_matches
        and citations_valid
    )

    if test_passed:

        passed += 1

    latencies.append(
        response.metrics.total_time_ms
    )

    total_tokens += (
        response.usage.total_tokens
    )

    print(
        "RESULT:",
        "PASS" if test_passed else "FAIL"
    )


print("\n" + "=" * 60)

print("RAG EVALUATION SUMMARY")

print(
    f"Passed: {passed}/{len(TEST_CASES)}"
)

print(
    f"Pass rate: "
    f"{passed / len(TEST_CASES) * 100:.2f}%"
)

if latencies:

    print(
        f"Average latency: "
        f"{mean(latencies):.2f} ms"
    )

print(
    f"Generation tokens: {total_tokens}"
)
