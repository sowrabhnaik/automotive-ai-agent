"""
Automotive AI Intelligence Agent (AAIA)
Module: main

Description:
    Application entry point responsible for initialization,
    interactive command processing, conversation management,
    inference statistics, and graceful shutdown.
"""

import argparse
import sys
from dataclasses import dataclass
from typing import Any

from aaia.llm.ollama_client import (
    DEFAULT_SYSTEM_PROMPT,
    LLMError,
    LLMResponse,
    OllamaClient,
)
from aaia.utils.config_loader import (
    AppConfig,
    ConfigLoader,
    ConfigurationError,
)
from aaia.utils.logger import (
    LoggingConfigurationError,
    get_logger,
    setup_logging,
    shutdown_logging,
)

# ==================================================
# Constants
# ==================================================

EXIT_SUCCESS = 0
EXIT_FAILURE = 1

# Maximum number of previous user-assistant exchanges.
MAX_HISTORY_TURNS = 4

# Conservative heuristic for limiting input size.
CHARS_PER_TOKEN_ESTIMATE = 3

# Reserve space for message formatting overhead.
CONTEXT_SAFETY_MARGIN = 256

EXIT_COMMANDS = ("/exit", "/quit")

logger = get_logger(__name__)


# ==================================================
# Session Statistics
# ==================================================


@dataclass(slots=True)
class SessionStatistics:
    """Tracks inference statistics for the current session."""

    successful_requests: int = 0
    failed_requests: int = 0

    total_prompt_tokens: int = 0
    total_generated_tokens: int = 0

    total_inference_duration: float = 0.0
    total_generation_duration: float = 0.0

    def record_success(self, response: LLMResponse) -> None:
        """Record a successful inference operation."""

        metrics = response.metrics

        self.successful_requests += 1

        self.total_prompt_tokens += metrics.prompt_tokens
        self.total_generated_tokens += metrics.generated_tokens

        self.total_inference_duration += metrics.total_duration_seconds

        self.total_generation_duration += metrics.eval_duration_seconds

    def record_failure(self) -> None:
        """Record a failed inference operation."""

        self.failed_requests += 1

    @property
    def total_requests(self) -> int:
        """Return the total number of inference attempts."""

        return self.successful_requests + self.failed_requests

    @property
    def average_inference_duration(self) -> float:
        """Calculate average successful inference duration."""

        if self.successful_requests == 0:
            return 0.0

        return self.total_inference_duration / self.successful_requests

    @property
    def average_generation_speed(self) -> float:
        """Calculate aggregate token generation speed."""

        if self.total_generation_duration <= 0:
            return 0.0

        return self.total_generated_tokens / self.total_generation_duration


# ==================================================
# Interactive Application
# ==================================================


class AutomotiveAIApplication:
    """Provides the interactive automotive AI application."""

    def __init__(
        self,
        config: AppConfig,
        client: OllamaClient,
    ) -> None:
        """Initialize application state."""

        self._config = config
        self._client = client

        self._statistics = SessionStatistics()

        self._messages: list[dict[str, Any]] = []

        self._reset_conversation()

    # --------------------------------------------------
    # Application Lifecycle
    # --------------------------------------------------

    def run(self) -> int:
        """Start the interactive application loop."""

        self._display_banner()

        logger.info("Interactive application started.")

        try:
            while True:
                user_input = input("\nYou > ").strip()

                if not user_input:
                    continue

                if user_input.lower() in EXIT_COMMANDS:
                    break

                if user_input.startswith("/"):
                    self._handle_command(user_input)
                    continue

                self._process_prompt(user_input)

        except (KeyboardInterrupt, EOFError):
            print("\nExit requested.")

        finally:
            logger.info("Interactive application stopped.")

        print("\nThank you for using AAIA.")

        return EXIT_SUCCESS

    # --------------------------------------------------
    # Conversation Management
    # --------------------------------------------------

    def _reset_conversation(self) -> None:
        """Reset conversation while preserving the system prompt."""

        self._messages = [
            {
                "role": "system",
                "content": DEFAULT_SYSTEM_PROMPT,
            }
        ]

    @staticmethod
    def _estimate_message_tokens(
        messages: list[dict[str, Any]],
    ) -> int:
        """Estimate input token usage using message lengths."""

        total_characters = sum(
            len(str(message.get("content", ""))) for message in messages
        )

        estimated_tokens = (
            total_characters + CHARS_PER_TOKEN_ESTIMATE - 1
        ) // CHARS_PER_TOKEN_ESTIMATE

        # Approximate per-message formatting overhead.
        estimated_tokens += len(messages) * 8

        return estimated_tokens

    def _prepare_messages(
        self,
        prompt: str,
    ) -> list[dict[str, Any]]:
        """Prepare a bounded conversation for inference."""

        messages = self._messages.copy()

        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        # Preserve system message, current user prompt,
        # and a bounded number of completed exchanges.
        max_messages = (MAX_HISTORY_TURNS * 2) + 2

        while len(messages) > max_messages:
            del messages[1:3]

        input_token_budget = (
            self._config.llm.context_length
            - self._config.llm.max_output_tokens
            - CONTEXT_SAFETY_MARGIN
        )

        # Remove oldest complete conversation exchanges.
        while (
            self._estimate_message_tokens(messages) > input_token_budget
            and len(messages) > 2
        ):
            del messages[1:3]

        # Reject oversized prompts instead of silently
        # removing important parts of the current request.
        if self._estimate_message_tokens(messages) > input_token_budget:
            raise ValueError(
                "Prompt is too large for the configured context. "
                "Please provide a shorter prompt."
            )

        return messages

    # --------------------------------------------------
    # Prompt Processing
    # --------------------------------------------------

    def _process_prompt(self, prompt: str) -> None:
        """Process a user prompt and display the model response."""

        try:
            messages = self._prepare_messages(prompt)

        except ValueError as error:
            print(f"\nInput error: {error}")
            return

        try:
            response = self._client.chat(messages)

            if response.has_tool_calls:
                raise LLMError("Tool execution is not available yet.")

            if not response.done:
                raise LLMError("The inference response is incomplete.")

            if not response.content.strip():
                raise LLMError("The model returned an empty response.")

        except LLMError as error:
            self._statistics.record_failure()

            logger.warning(
                "Inference request failed: %s",
                error,
            )

            print(f"\nError: {error}")

            return

        # Update conversation history only after a
        # successful inference operation.
        messages.append(response.assistant_message)

        self._messages = messages

        # Retain only the latest completed exchanges.
        while len(self._messages) > (MAX_HISTORY_TURNS * 2) + 1:
            del self._messages[1:3]

        self._statistics.record_success(response)

        print(f"\nAAIA > {response.content}")

        if response.done_reason == "length":
            print("\n[Warning] Response reached the configured output token limit.")

        self._display_inference_metrics(response)

    # --------------------------------------------------
    # Command Processing
    # --------------------------------------------------

    def _handle_command(self, command: str) -> None:
        """Execute an application-specific CLI command."""

        normalized_command = command.lower()

        match normalized_command:
            case "/help":
                self._display_help()

            case "/clear":
                self._reset_conversation()

                logger.info("Conversation history cleared.")

                print("\nConversation history cleared.")

            case "/stats":
                self._display_session_statistics()

            case "/model":
                self._display_model_information()

            case _:
                print("\nUnknown command. Type /help for available commands.")

    # --------------------------------------------------
    # Display Functions
    # --------------------------------------------------

    def _display_banner(self) -> None:
        """Display application startup information."""

        print("\n" + "=" * 60)

        print(self._config.application.name)

        print("=" * 60)

        print(f"Version : {self._config.application.version}")
        print(f"Model   : {self._client.model}")
        print(f"Context : {self._config.llm.context_length} tokens")

        print("=" * 60)

        print("Type /help for available commands.")
        print("External automotive data tools are not yet enabled.")

    @staticmethod
    def _display_help() -> None:
        """Display available application commands."""

        print("\nAvailable commands:")
        print("-" * 45)

        print("/help   - Display available commands")
        print("/clear  - Reset conversation history")
        print("/stats  - Display session statistics")
        print("/model  - Display model configuration")
        print("/exit   - Exit the application")
        print("/quit   - Exit the application")

        print("-" * 45)

    def _display_model_information(self) -> None:
        """Display the active language model configuration."""

        config = self._config.llm

        print("\nModel configuration:")
        print("-" * 45)

        print(f"Provider          : {config.provider}")
        print(f"Model             : {config.model}")
        print(f"Server            : {config.base_url}")
        print(f"Context length    : {config.context_length}")
        print(f"Max output tokens : {config.max_output_tokens}")
        print(f"Temperature       : {config.temperature}")
        print(f"Thinking mode     : {config.thinking}")
        print(f"Keep alive        : {config.keep_alive} seconds")
        print(f"Request timeout   : {config.timeout} seconds")

        print("-" * 45)

    @staticmethod
    def _display_inference_metrics(
        response: LLMResponse,
    ) -> None:
        """Display metrics for the latest inference operation."""

        metrics = response.metrics

        print("\n" + "-" * 60)

        print(
            f"Inference: {metrics.total_duration_seconds:.2f}s"
            f" | Tokens: {metrics.generated_tokens}"
            f" | Speed: {metrics.tokens_per_second:.2f} tokens/s"
        )

        print("-" * 60)

    def _display_session_statistics(self) -> None:
        """Display accumulated session performance statistics."""

        stats = self._statistics

        print("\nSession statistics:")
        print("-" * 45)

        print(f"Total requests      : {stats.total_requests}")
        print(f"Successful requests : {stats.successful_requests}")
        print(f"Failed requests     : {stats.failed_requests}")
        print(f"Prompt tokens       : {stats.total_prompt_tokens}")
        print(f"Generated tokens    : {stats.total_generated_tokens}")

        print(f"Total inference     : {stats.total_inference_duration:.2f}s")

        print(f"Average inference   : {stats.average_inference_duration:.2f}s")

        print(f"Generation speed    : {stats.average_generation_speed:.2f} tokens/s")

        print(f"Retained exchanges  : {(len(self._messages) - 1) // 2}")

        print("-" * 45)


# ==================================================
# Application Initialization
# ==================================================


def parse_arguments() -> argparse.Namespace:
    """Parse application command-line arguments."""

    parser = argparse.ArgumentParser(description="Automotive AI Intelligence Agent")

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to an alternative YAML configuration file.",
    )

    return parser.parse_args()


def main() -> int:
    """Initialize and execute the application."""

    arguments = parse_arguments()

    logging_initialized = False

    try:
        # Load and validate application configuration.
        config = ConfigLoader(arguments.config).load()

        # Initialize centralized logging.
        setup_logging(config.logging)

        logging_initialized = True

        logger.info(
            "Initializing %s version %s",
            config.application.name,
            config.application.version,
        )

        # Initialize and verify language model.
        client = OllamaClient(config.llm)

        client.verify_model()

        # Start the interactive application.
        application = AutomotiveAIApplication(
            config=config,
            client=client,
        )

        return application.run()

    except ConfigurationError as error:
        print(
            f"Configuration error: {error}",
            file=sys.stderr,
        )

        return EXIT_FAILURE

    except LoggingConfigurationError as error:
        print(
            f"Logging initialization error: {error}",
            file=sys.stderr,
        )

        return EXIT_FAILURE

    except LLMError as error:
        if logging_initialized:
            logger.error(
                "Language model initialization failed: %s",
                error,
            )

        print(
            f"Language model error: {error}",
            file=sys.stderr,
        )

        return EXIT_FAILURE

    except KeyboardInterrupt:
        print("\nApplication interrupted.")

        return EXIT_SUCCESS

    finally:
        if logging_initialized:
            logger.info("Application shutdown completed.")

            shutdown_logging()


# ==================================================
# Entry Point
# ==================================================

if __name__ == "__main__":
    sys.exit(main())
