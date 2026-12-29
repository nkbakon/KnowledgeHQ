
import logging
import math

from google import genai
from google.genai import types, errors

from app.core.config import settings


logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    pass


class EmbeddingConfigurationError(
    EmbeddingServiceError
):
    pass


class EmbeddingRateLimitError(
    EmbeddingServiceError
):
    pass


class EmbeddingService:

    def __init__(self):

        api_key = (
            settings.gemini_api_key.get_secret_value()
        )

        if not api_key.strip():
            raise EmbeddingConfigurationError(
                "Gemini API key is not configured"
            )

        self.model = settings.gemini_embedding_model

        self.dimensions = (
            settings.gemini_embedding_dimensions
        )

        self.batch_size = (
            settings.gemini_embedding_batch_size
        )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=60000
            )
        )

    def close(self) -> None:
        self.client.close()

    def _normalize(
        self,
        vector: list[float]
    ) -> list[float]:

        if len(vector) != self.dimensions:
            raise EmbeddingServiceError(
                "Unexpected embedding dimensions"
            )

        if not all(
            math.isfinite(value)
            for value in vector
        ):
            raise EmbeddingServiceError(
                "Embedding contains invalid values"
            )

        magnitude = math.sqrt(
            sum(value ** 2 for value in vector)
        )

        if magnitude == 0:
            raise EmbeddingServiceError(
                "Embedding has zero magnitude"
            )

        return [
            value / magnitude
            for value in vector
        ]

    def _embed_batch(
        self,
        texts: list[str],
        task_type: str
    ) -> list[list[float]]:

        if not texts:
            return []

        try:

            response = self.client.models.embed_content(
                model=self.model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimensions
                )
            )

            if not response.embeddings:
                raise EmbeddingServiceError(
                    "Gemini returned no embeddings"
                )

            if len(response.embeddings) != len(texts):
                raise EmbeddingServiceError(
                    "Embedding count does not match input count"
                )

            vectors = []

            for embedding in response.embeddings:

                if not embedding.values:
                    raise EmbeddingServiceError(
                        "Gemini returned an empty embedding"
                    )

                vector = self._normalize(
                    list(embedding.values)
                )

                vectors.append(vector)

            return vectors

        except errors.APIError as exc:

            logger.warning(
                "Embedding API request failed: %s",
                exc.code
            )

            if exc.code == 429:
                raise EmbeddingRateLimitError(
                    "Embedding API rate limit exceeded"
                ) from exc

            if exc.code in (401, 403):
                raise EmbeddingConfigurationError(
                    "Embedding API access failed"
                ) from exc

            raise EmbeddingServiceError(
                "Embedding API request failed"
            ) from exc

        except EmbeddingServiceError:
            raise

        except Exception as exc:

            logger.error(
                "Embedding request failed: %s",
                type(exc).__name__
            )

            raise EmbeddingServiceError(
                "Unable to generate embeddings"
            ) from exc

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if any(not text.strip() for text in texts):
            raise EmbeddingServiceError(
                "Cannot embed empty document content"
            )

        all_embeddings = []

        for start in range(
            0,
            len(texts),
            self.batch_size
        ):

            batch = texts[
                start:start + self.batch_size
            ]

            embeddings = self._embed_batch(
                texts=batch,
                task_type="RETRIEVAL_DOCUMENT"
            )

            all_embeddings.extend(embeddings)

        return all_embeddings

    def embed_query(
        self,
        question: str
    ) -> list[float]:

        if not question.strip():
            raise EmbeddingServiceError(
                "Cannot embed an empty question"
            )

        embeddings = self._embed_batch(
            texts=[question],
            task_type="RETRIEVAL_QUERY"
        )

        return embeddings[0]
