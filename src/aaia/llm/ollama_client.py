
"""
Automotive AI Intelligence Agent (AAIA)
Module: ollama_client

Description:
    Provides communication with the local Ollama inference
    server, including chat completion, tool calling,
    performance monitoring, and error handling.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from ollama import Client, ResponseError

from aaia.utils.config_loader import LLMConfig
from aaia.utils.logger import get_logger

# ==================================================
# Constants
# ==================================================

NANOSECONDS_PER_SECOND = 1_000_000_000

DEFAULT_SYSTEM_PROMPT = (
    "You are an automotive engineering assistant. "
    "Provide accurate, concise, and technically relevant "
    "information. Clearly state uncertainties. "
    "Do not invent vehicle specifications, diagnostic "
    "results, recalls, or technical references."
)

logger = get_logger(__name__)


# ==================================================
# Custom Exceptions
# ==================================================


class LLMError(Exception):
    """Base exception for language model operations."""


class LLMConnectionError(LLMError):
    """Raised when the inference server is unreachable."""


class LLMTimeoutError(LLMError):
    """Raised when an inference request times out."""


class LLMResponseError(LLMError):
    """Raised when the inference server returns an error."""


class LLMModelNotFoundError(LLMError):
    """Raised when the configured model is unavailable."""


# ==================================================
# Response Data Classes
# ==================================================


@dataclass(frozen=True, slots=True)
class InferenceMetrics:
    """Performance metrics for an inference request."""

    total_duration_seconds: float
    load_duration_seconds: float
    prompt_eval_duration_seconds: float
    eval_duration_seconds: float

    prompt_tokens: int
    generated_tokens: int

    @property
    def tokens_per_second(self) -> float:
        """Calculate the model's token generation rate."""

        if self.eval_duration_seconds <= 0:
            return 0.0

        return (
            self.generated_tokens
            / self.eval_duration_seconds
        )


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Represents a tool requested by the language model."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Structured response returned by the language model."""

    model: str
    content: str
    done: bool
    done_reason: str
    tool_calls: tuple[ToolCall, ...]
    metrics: InferenceMetrics
    assistant_message: dict[str, Any]

    @property
    def has_tool_calls(self) -> bool:
        """Return whether the model requested any tools."""

        return bool(self.tool_calls)


# ==================================================
# Ollama Client
# ==================================================


class OllamaClient:
    """Manages communication with the Ollama server."""

    def __init__(self, config: LLMConfig) -> None:
        """Initialize the client using application configuration."""

        self._config = config

        self._client = Client(
            host=config.base_url,
            timeout=config.timeout,
        )

        logger.info(
            "Ollama client initialized. Model: %s",
            config.model,
        )

    @property
    def model(self) -> str:
        """Return the currently configured model name."""

        return self._config.model

    # --------------------------------------------------
    # Server and Model Verification
    # --------------------------------------------------

    def list_models(self) -> list[str]:
        """Return the models available on the Ollama server."""

        try:
            response = self._client.list()

            models = [
                model.model
                for model in response.models
                if model.model is not None
            ]

        except httpx.TimeoutException as error:
            logger.error("Model listing request timed out.")

            raise LLMTimeoutError(
                "Timed out while retrieving available models."
            ) from error

        except (ConnectionError, httpx.RequestError) as error:
            logger.error("Unable to connect to Ollama.")

            raise LLMConnectionError(
                "Unable to connect to the Ollama server."
            ) from error

        except ResponseError as error:
            logger.error(
                "Model listing failed. HTTP status: %s",
                error.status_code,
            )

            raise LLMResponseError(
                "Unable to retrieve available models."
            ) from error

        logger.debug(
            "Available model count: %d",
            len(models),
        )

        return models

    def verify_model(self) -> None:
        """Verify that the configured model is installed."""

        available_models = self.list_models()

        if self._config.model not in available_models:
            logger.error(
                "Configured model is unavailable: %s",
                self._config.model,
            )

            raise LLMModelNotFoundError(
                f"Model '{self._config.model}' is not installed."
            )

        logger.info(
            "Model verified successfully: %s",
            self._config.model,
        )

    # --------------------------------------------------
    # Inference Interface
    # --------------------------------------------------

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools: Sequence[dict[str, Any]] | None = None,
        keep_alive: int | None = None,
    ) -> LLMResponse:
        """Generate a response for a single user prompt."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "User prompt must be a non-empty string."
            )

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        return self.chat(
            messages=messages,
            tools=tools,
            keep_alive=keep_alive,
        )

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        keep_alive: int | None = None,
    ) -> LLMResponse:
        """Generate a response using conversation history."""

        if not messages:
            raise ValueError(
                "Conversation must contain at least one message."
            )

        retention = (
            self._config.keep_alive
            if keep_alive is None
            else keep_alive
        )

        if type(retention) is not int or retention < 0:
            raise ValueError(
                "keep_alive must be a non-negative integer."
            )

        logger.info(
            "Inference started. Model: %s, Messages: %d, Tools: %d",
            self._config.model,
            len(messages),
            len(tools) if tools else 0,
        )

        try:
            response = self._client.chat(
                model=self._config.model,
                messages=messages,
                tools=tools,
                stream=False,
                think=self._config.thinking,
                keep_alive=retention,
                options={
                    "num_ctx": self._config.context_length,
                    "num_predict": self._config.max_output_tokens,
                    "temperature": self._config.temperature,
                },
            )

        except httpx.TimeoutException as error:
            logger.error("LLM inference request timed out.")

            raise LLMTimeoutError(
                "The language model inference request timed out."
            ) from error

        except (ConnectionError, httpx.RequestError) as error:
            logger.error("Connection to Ollama failed.")

            raise LLMConnectionError(
                "Unable to communicate with the Ollama server."
            ) from error

        except ResponseError as error:
            logger.error(
                "Inference failed. HTTP status: %s",
                error.status_code,
            )

            if error.status_code == 404:
                raise LLMModelNotFoundError(
                    f"Model '{self._config.model}' is unavailable."
                ) from error

            raise LLMResponseError(
                f"Ollama inference failed (HTTP {error.status_code})."
            ) from error

        result = self._parse_response(
            response.model_dump(exclude_none=True)
        )

        logger.info(
            "Inference completed. Duration: %.2f s, "
            "Generated tokens: %d, Speed: %.2f tokens/s, "
            "Tool calls: %d",
            result.metrics.total_duration_seconds,
            result.metrics.generated_tokens,
            result.metrics.tokens_per_second,
            len(result.tool_calls),
        )

        if result.done_reason == "length":
            logger.warning(
                "Response reached the configured output token limit."
            )

        return result

    # --------------------------------------------------
    # Response Processing
    # --------------------------------------------------

    @staticmethod
    def _parse_response(
        response: dict[str, Any],
    ) -> LLMResponse:
        """Convert the Ollama response into application objects."""

        message = response.get("message")

        if not isinstance(message, dict):
            raise LLMResponseError(
                "Inference response does not contain a valid message."
            )

        tool_calls: list[ToolCall] = []

        raw_tool_calls = message.get("tool_calls") or []

        if not isinstance(raw_tool_calls, list):
            raise LLMResponseError(
                "Invalid tool call collection."
            )

        for raw_tool_call in raw_tool_calls:
            if not isinstance(raw_tool_call, dict):
                raise LLMResponseError(
                    "Invalid tool call structure."
                )

            function = raw_tool_call.get("function")

            if not isinstance(function, dict):
                raise LLMResponseError(
                    "Tool call does not contain a valid function."
                )

            name = function.get("name")
            arguments = function.get("arguments", {})

            if not isinstance(name, str) or not name.strip():
                raise LLMResponseError(
                    "Tool call contains an invalid function name."
                )

            if not isinstance(arguments, dict):
                raise LLMResponseError(
                    "Tool call arguments must be a dictionary."
                )

            tool_calls.append(
                ToolCall(
                    name=name,
                    arguments=arguments,
                )
            )

        metrics = InferenceMetrics(
            total_duration_seconds=(
                response.get("total_duration", 0)
                / NANOSECONDS_PER_SECOND
            ),
            load_duration_seconds=(
                response.get("load_duration", 0)
                / NANOSECONDS_PER_SECOND
            ),
            prompt_eval_duration_seconds=(
                response.get("prompt_eval_duration", 0)
                / NANOSECONDS_PER_SECOND
            ),
            eval_duration_seconds=(
                response.get("eval_duration", 0)
                / NANOSECONDS_PER_SECOND
            ),
            prompt_tokens=response.get("prompt_eval_count", 0),
            generated_tokens=response.get("eval_count", 0),
        )

        return LLMResponse(
            model=response.get("model", ""),
            content=message.get("content") or "",
            done=response.get("done", False),
            done_reason=response.get("done_reason", ""),
            tool_calls=tuple(tool_calls),
            metrics=metrics,
            assistant_message=message,
        )



