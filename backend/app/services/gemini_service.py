import logging
from dataclasses import dataclass

from google import genai
from google.genai import types, errors
from pydantic import ValidationError

from app.core.config import settings
from app.schemas.ai import GroundedAnswer, TokenUsage


logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    pass


class GeminiConfigurationError(GeminiServiceError):
    pass


class GeminiRateLimitError(GeminiServiceError):
    pass


class GeminiInputLimitError(GeminiServiceError):
    pass


class GeminiResponseError(GeminiServiceError):
    pass


@dataclass
class GeminiResult:

    text: str
    model: str
    usage: TokenUsage


class GeminiService:

    def __init__(self):

        api_key = (
            settings.gemini_api_key.get_secret_value()
        )

        if not api_key.strip():
            raise GeminiConfigurationError(
                "Gemini API key is not configured"
            )

        self.model = settings.gemini_model

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=60000
            )
        )

    def close(self) -> None:
        self.client.close()

    def _get_token_usage(
        self,
        response: types.GenerateContentResponse
    ) -> TokenUsage:

        usage = response.usage_metadata

        if usage is None:
            return TokenUsage()

        return TokenUsage(
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=usage.candidates_token_count or 0,
            thinking_tokens=usage.thoughts_token_count or 0,
            total_tokens=usage.total_token_count or 0
        )

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        structured: bool = False
    ) -> GeminiResult:

        try:

            # Estimate input size using the model tokenizer.

            counting_text = (
                f"{system_instruction or ''}\n\n{prompt}"
            )

            token_count = self.client.models.count_tokens(
                model=self.model,
                contents=counting_text
            )

            if token_count.total_tokens is None:
                raise GeminiResponseError(
                    "Unable to determine input token count"
                )

            if (
                token_count.total_tokens
                > settings.gemini_max_input_tokens
            ):
                raise GeminiInputLimitError(
                    "Input exceeds the configured token limit"
                )

            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=settings.gemini_temperature,
                max_output_tokens=(
                    settings.gemini_max_output_tokens
                ),
                response_mime_type=(
                    "application/json"
                    if structured
                    else "text/plain"
                ),
                response_schema=(
                    GroundedAnswer
                    if structured
                    else None
                )
            )

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )

            if not response.candidates:
                raise GeminiResponseError(
                    "Gemini returned no response candidates"
                )

            candidate = response.candidates[0]

            if (
                candidate.finish_reason
                != types.FinishReason.STOP
            ):
                raise GeminiResponseError(
                    "Gemini did not complete the response"
                )

            if not response.text:
                raise GeminiResponseError(
                    "Gemini returned an empty response"
                )

            return GeminiResult(
                text=response.text,
                model=self.model,
                usage=self._get_token_usage(response)
            )

        except errors.APIError as exc:

            logger.warning(
                "Gemini API request failed with status %s",
                exc.code
            )

            if exc.code == 429:
                raise GeminiRateLimitError(
                    "Gemini API rate limit exceeded"
                ) from exc

            if exc.code in (401, 403):
                raise GeminiConfigurationError(
                    "Gemini API authentication or access failed"
                ) from exc

            raise GeminiServiceError(
                "Gemini API request failed"
            ) from exc

        except GeminiServiceError:
            raise

        except Exception as exc:

            logger.error(
                "Gemini request failed: %s",
                type(exc).__name__
            )

            raise GeminiServiceError(
                "Unable to communicate with Gemini"
            ) from exc

    def generate_grounded_answer(
        self,
        prompt: str,
        system_instruction: str
    ) -> tuple[GroundedAnswer, GeminiResult]:

        result = self.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            structured=True
        )

        try:
            answer = GroundedAnswer.model_validate_json(
                result.text
            )

        except ValidationError as exc:
            raise GeminiResponseError(
                "Gemini returned an invalid structured response"
            ) from exc

        return answer, result
