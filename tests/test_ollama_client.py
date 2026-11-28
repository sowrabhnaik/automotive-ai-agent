
"""
Automotive AI Intelligence Agent (AAIA)
Module: test_ollama_client

Description:
    Automated unit tests for the Ollama client.
    Tests use mocked SDK responses and do not require
    a running Ollama server or a loaded language model.
"""

from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from ollama import ResponseError

from aaia.llm.ollama_client import (
    InferenceMetrics,
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    OllamaClient,
)
from aaia.utils.config_loader import LLMConfig

# ==================================================
# Test Constants
# ==================================================

TEST_MODEL = "qwen3:1.7b"
TEST_BASE_URL = "http://127.0.0.1:11434"
TEST_PROMPT = "Explain CAN FD."


# ==================================================
# Test Fixtures
# ==================================================


@pytest.fixture
def llm_config() -> LLMConfig:
    """Provide a deterministic language model configuration."""

    return LLMConfig(
        provider="ollama",
        base_url=TEST_BASE_URL,
        model=TEST_MODEL,
        timeout=120,
        context_length=4096,
        max_output_tokens=1024,
        temperature=0.1,
        thinking=False,
        keep_alive=0,
    )


@pytest.fixture
def mock_sdk() -> MagicMock:
    """Replace the real Ollama SDK with a mock object."""

    with patch(
        "aaia.llm.ollama_client.Client"
    ) as mock_client_class:

        yield mock_client_class.return_value


@pytest.fixture
def client(
    llm_config: LLMConfig,
    mock_sdk: MagicMock,
) -> OllamaClient:
    """Create an Ollama client using the mocked SDK."""

    return OllamaClient(llm_config)


@pytest.fixture
def sample_response() -> dict[str, Any]:
    """Provide a simulated successful inference response."""

    return {
        "model": TEST_MODEL,
        "message": {
            "role": "assistant",
            "content": (
                "CAN FD supports payloads of up to 64 bytes."
            ),
        },
        "done": True,
        "done_reason": "stop",
        "total_duration": 4_000_000_000,
        "load_duration": 1_000_000_000,
        "prompt_eval_duration": 100_000_000,
        "eval_duration": 2_000_000_000,
        "prompt_eval_count": 20,
        "eval_count": 100,
    }


@pytest.fixture
def sample_tool_response(
    sample_response: dict[str, Any],
) -> dict[str, Any]:
    """Provide a simulated response containing a tool call."""

    sample_response["message"] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "function": {
                    "name": "get_vehicle_recalls",
                    "arguments": {
                        "make": "Honda",
                        "model": "Accord",
                        "year": 2005,
                    },
                }
            }
        ],
    }

    return sample_response


@pytest.fixture
def recall_tool() -> dict[str, Any]:
    """Provide a sample automotive tool definition."""

    return {
        "type": "function",
        "function": {
            "name": "get_vehicle_recalls",
            "description": "Retrieve vehicle safety recalls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "make": {"type": "string"},
                    "model": {"type": "string"},
                    "year": {"type": "integer"},
                },
                "required": ["make", "model", "year"],
            },
        },
    }


# ==================================================
# Test Helpers
# ==================================================


def configure_response(
    mock_sdk: MagicMock,
    response_data: dict[str, Any],
) -> None:
    """Configure the mock SDK to return a chat response."""

    mock_response = MagicMock()
    mock_response.model_dump.return_value = response_data

    mock_sdk.chat.return_value = mock_response


def configure_models(
    mock_sdk: MagicMock,
    model_names: list[str],
) -> None:
    """Configure the mock SDK to return available models."""

    models = []

    for model_name in model_names:
        model = MagicMock()
        model.model = model_name
        models.append(model)

    mock_sdk.list.return_value.models = models


# ==================================================
# Client Initialization Tests
# ==================================================


def test_client_initialization(
    client: OllamaClient,
) -> None:
    """TC-LLM-001: Verify configured model initialization."""

    assert client.model == TEST_MODEL


# ==================================================
# Model Verification Tests
# ==================================================


def test_list_models(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-002: Verify installed model listing."""

    configure_models(
        mock_sdk,
        [TEST_MODEL, "qwen3:4b"],
    )

    models = client.list_models()

    assert models == [TEST_MODEL, "qwen3:4b"]
    mock_sdk.list.assert_called_once()


def test_verify_model_success(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-003: Verify that an installed model is accepted."""

    configure_models(mock_sdk, [TEST_MODEL])

    client.verify_model()

    mock_sdk.list.assert_called_once()


def test_verify_model_not_found(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-004: Reject an unavailable configured model."""

    configure_models(mock_sdk, ["qwen3:4b"])

    with pytest.raises(LLMModelNotFoundError):
        client.verify_model()


# ==================================================
# Inference Tests
# ==================================================


def test_generate_success(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_response: dict[str, Any],
) -> None:
    """TC-LLM-005: Verify successful inference processing."""

    configure_response(mock_sdk, sample_response)

    response = client.generate(TEST_PROMPT)

    assert response.model == TEST_MODEL
    assert response.content == (
        sample_response["message"]["content"]
    )
    assert response.done is True
    assert response.done_reason == "stop"
    assert response.has_tool_calls is False


def test_inference_parameters(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_response: dict[str, Any],
) -> None:
    """TC-LLM-006: Verify inference configuration forwarding."""

    configure_response(mock_sdk, sample_response)

    client.generate(TEST_PROMPT)

    mock_sdk.chat.assert_called_once()

    arguments = mock_sdk.chat.call_args.kwargs

    assert arguments["model"] == TEST_MODEL
    assert arguments["stream"] is False
    assert arguments["think"] is False
    assert arguments["keep_alive"] == 0

    assert arguments["options"] == {
        "num_ctx": 4096,
        "num_predict": 1024,
        "temperature": 0.1,
    }

    messages = arguments["messages"]

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == TEST_PROMPT


def test_chat_conversation_history(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_response: dict[str, Any],
) -> None:
    """TC-LLM-007: Verify conversation history forwarding."""

    configure_response(mock_sdk, sample_response)

    messages = [
        {
            "role": "system",
            "content": "You are an automotive assistant.",
        },
        {
            "role": "user",
            "content": "What is CAN?",
        },
        {
            "role": "assistant",
            "content": "Controller Area Network.",
        },
        {
            "role": "user",
            "content": "What is CAN FD?",
        },
    ]

    client.chat(messages)

    arguments = mock_sdk.chat.call_args.kwargs

    assert arguments["messages"] == messages


# ==================================================
# Tool Calling Tests
# ==================================================


def test_tool_call_parsing(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_tool_response: dict[str, Any],
) -> None:
    """TC-LLM-008: Verify structured tool-call extraction."""

    configure_response(
        mock_sdk,
        sample_tool_response,
    )

    response = client.generate(
        "Find recalls for a 2005 Honda Accord."
    )

    assert response.has_tool_calls is True
    assert len(response.tool_calls) == 1

    tool_call = response.tool_calls[0]

    assert tool_call.name == "get_vehicle_recalls"

    assert tool_call.arguments == {
        "make": "Honda",
        "model": "Accord",
        "year": 2005,
    }

    assert response.content == ""

    assert response.assistant_message == (
        sample_tool_response["message"]
    )


def test_tool_definition_forwarding(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_tool_response: dict[str, Any],
    recall_tool: dict[str, Any],
) -> None:
    """TC-LLM-009: Verify tool definitions reach the SDK."""

    configure_response(
        mock_sdk,
        sample_tool_response,
    )

    client.generate(
        prompt="Find vehicle recalls.",
        tools=[recall_tool],
    )

    arguments = mock_sdk.chat.call_args.kwargs

    assert arguments["tools"] == [recall_tool]


# ==================================================
# Performance Tests
# ==================================================


def test_inference_metrics(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_response: dict[str, Any],
) -> None:
    """TC-LLM-010: Verify inference metric conversion."""

    configure_response(mock_sdk, sample_response)

    response = client.generate(TEST_PROMPT)
    metrics = response.metrics

    assert metrics.total_duration_seconds == pytest.approx(4.0)
    assert metrics.load_duration_seconds == pytest.approx(1.0)

    assert metrics.prompt_eval_duration_seconds == (
        pytest.approx(0.1)
    )

    assert metrics.eval_duration_seconds == pytest.approx(2.0)

    assert metrics.prompt_tokens == 20
    assert metrics.generated_tokens == 100

    assert metrics.tokens_per_second == pytest.approx(50.0)


def test_zero_duration_metrics() -> None:
    """TC-LLM-011: Prevent division by zero."""

    metrics = InferenceMetrics(
        total_duration_seconds=0.0,
        load_duration_seconds=0.0,
        prompt_eval_duration_seconds=0.0,
        eval_duration_seconds=0.0,
        prompt_tokens=0,
        generated_tokens=0,
    )

    assert metrics.tokens_per_second == 0.0


# ==================================================
# Input Validation Tests
# ==================================================


@pytest.mark.parametrize("prompt", ["", " ", "\n", "\t"])
def test_empty_prompt(
    client: OllamaClient,
    mock_sdk: MagicMock,
    prompt: str,
) -> None:
    """TC-LLM-012: Reject empty and whitespace-only prompts."""

    with pytest.raises(ValueError):
        client.generate(prompt)

    mock_sdk.chat.assert_not_called()


def test_empty_conversation(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-013: Reject an empty message collection."""

    with pytest.raises(ValueError):
        client.chat([])

    mock_sdk.chat.assert_not_called()


# ==================================================
# Error Handling Tests
# ==================================================


@pytest.mark.parametrize(
    "exception",
    [
        ConnectionError("Server unavailable"),
        httpx.ConnectError("Connection refused"),
    ],
)
def test_connection_failure(
    client: OllamaClient,
    mock_sdk: MagicMock,
    exception: Exception,
) -> None:
    """TC-LLM-014: Translate SDK connection failures."""

    mock_sdk.chat.side_effect = exception

    with pytest.raises(LLMConnectionError):
        client.generate(TEST_PROMPT)


def test_request_timeout(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-015: Translate inference timeout errors."""

    mock_sdk.chat.side_effect = httpx.ReadTimeout(
        "Request timed out"
    )

    with pytest.raises(LLMTimeoutError):
        client.generate(TEST_PROMPT)


def test_server_response_error(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-016: Translate server-side response failures."""

    mock_sdk.chat.side_effect = ResponseError(
        "Internal server error",
        status_code=500,
    )

    with pytest.raises(LLMResponseError):
        client.generate(TEST_PROMPT)


def test_inference_model_not_found(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-017: Handle missing models during inference."""

    mock_sdk.chat.side_effect = ResponseError(
        "Model not found",
        status_code=404,
    )

    with pytest.raises(LLMModelNotFoundError):
        client.generate(TEST_PROMPT)


# ==================================================
# Response Validation Tests
# ==================================================


@pytest.mark.parametrize(
    "invalid_response",
    [
        {},
        {"message": None},
        {"message": "invalid message"},
    ],
)
def test_invalid_response(
    client: OllamaClient,
    mock_sdk: MagicMock,
    invalid_response: dict[str, Any],
) -> None:
    """TC-LLM-018: Reject invalid response structures."""

    configure_response(mock_sdk, invalid_response)

    with pytest.raises(LLMResponseError):
        client.generate(TEST_PROMPT)


def test_invalid_tool_arguments(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_tool_response: dict[str, Any],
) -> None:
    """TC-LLM-019: Reject invalid tool-call argument types."""

    sample_tool_response["message"]["tool_calls"][0][
        "function"
    ]["arguments"] = "invalid arguments"

    configure_response(
        mock_sdk,
        sample_tool_response,
    )

    with pytest.raises(LLMResponseError):
        client.generate(TEST_PROMPT)


# ==================================================
# Memory Management Tests
# ==================================================


def test_keep_alive_override(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_response: dict[str, Any],
) -> None:
    """TC-LLM-020: Verify temporary model retention override."""

    configure_response(mock_sdk, sample_response)

    client.generate(
        prompt=TEST_PROMPT,
        keep_alive=60,
    )

    arguments = mock_sdk.chat.call_args.kwargs

    assert arguments["keep_alive"] == 60


def test_invalid_keep_alive(
    client: OllamaClient,
    mock_sdk: MagicMock,
) -> None:
    """TC-LLM-021: Reject invalid model retention values."""

    with pytest.raises(ValueError):
        client.generate(
            prompt=TEST_PROMPT,
            keep_alive=-1,
        )

    mock_sdk.chat.assert_not_called()


# ==================================================
# Output Limit Tests
# ==================================================


def test_output_truncation(
    client: OllamaClient,
    mock_sdk: MagicMock,
    sample_response: dict[str, Any],
) -> None:
    """TC-LLM-022: Identify output token limit termination."""

    sample_response["done_reason"] = "length"

    configure_response(mock_sdk, sample_response)

    response = client.generate(TEST_PROMPT)

    assert response.done is True
    assert response.done_reason == "length"
