"""
Automotive AI Intelligence Agent (AAIA)
Module: config_loader

Description:
    Loads, validates, and provides centralized application
    configuration from a YAML file.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# ==================================================
# Constants
# ==================================================

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "settings.yaml"

SUPPORTED_PROVIDERS = ("ollama",)

SUPPORTED_LOG_LEVELS = (
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
)


# ==================================================
# Custom Exceptions
# ==================================================


class ConfigurationError(Exception):
    """Raised when application configuration is invalid."""


# ==================================================
# Configuration Data Classes
# ==================================================


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    """General application configuration."""

    name: str
    version: str


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Language model configuration."""

    provider: str
    base_url: str
    model: str
    timeout: int = 120
    context_length: int = 4096
    max_output_tokens: int = 1024
    temperature: float = 0.1
    thinking: bool = False
    keep_alive: int = 0


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """Application logging configuration."""

    level: str = "INFO"
    directory: str = "logs"
    filename: str = "aaia.log"


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Complete application configuration."""

    application: ApplicationConfig
    llm: LLMConfig
    logging: LoggingConfig


# ==================================================
# Configuration Loader
# ==================================================


class ConfigLoader:
    """Loads and validates application configuration."""

    def __init__(
        self,
        config_path: str | Path | None = None,
    ) -> None:

        self._config_path = (
            Path(config_path).expanduser().resolve()
            if config_path is not None
            else DEFAULT_CONFIG_PATH
        )

    @property
    def config_path(self) -> Path:
        """Return the configuration file path."""

        return self._config_path

    def load(self) -> AppConfig:
        """Load, validate, and return application configuration."""

        raw_config = self._read_yaml()

        try:
            application = ApplicationConfig(
                **self._get_section(raw_config, "application")
            )

            llm = LLMConfig(**self._get_section(raw_config, "llm"))

            logging_config = LoggingConfig(**self._get_section(raw_config, "logging"))

        except TypeError as error:
            raise ConfigurationError(
                f"Invalid configuration parameters: {error}"
            ) from error

        config = AppConfig(
            application=application,
            llm=llm,
            logging=logging_config,
        )

        self._validate(config)

        return config

    def _read_yaml(self) -> dict[str, Any]:
        """Read and safely parse the YAML configuration file."""

        if not self._config_path.is_file():
            raise ConfigurationError(
                f"Configuration file not found: {self._config_path}"
            )

        try:
            with self._config_path.open(
                mode="r",
                encoding="utf-8",
            ) as config_file:
                raw_config = yaml.safe_load(config_file)

        except yaml.YAMLError as error:
            raise ConfigurationError(
                f"Invalid YAML syntax: {self._config_path}"
            ) from error

        except (OSError, UnicodeError) as error:
            raise ConfigurationError(
                f"Unable to read configuration: {self._config_path}"
            ) from error

        if not isinstance(raw_config, dict):
            raise ConfigurationError("Configuration must contain a YAML mapping.")

        return raw_config

    @staticmethod
    def _get_section(
        raw_config: dict[str, Any],
        section_name: str,
    ) -> dict[str, Any]:
        """Retrieve a required configuration section."""

        section = raw_config.get(section_name)

        if not isinstance(section, dict):
            raise ConfigurationError(f"Missing or invalid section: '{section_name}'")

        if not all(isinstance(key, str) for key in section):
            raise ConfigurationError(f"Invalid parameter names in '{section_name}'")

        return section

    @staticmethod
    def _validate(config: AppConfig) -> None:
        """Validate all application configuration parameters."""

        application = config.application
        llm = config.llm
        logging_config = config.logging

        # Validate required string parameters.
        string_parameters = {
            "application.name": application.name,
            "application.version": application.version,
            "llm.provider": llm.provider,
            "llm.base_url": llm.base_url,
            "llm.model": llm.model,
            "logging.level": logging_config.level,
            "logging.directory": logging_config.directory,
            "logging.filename": logging_config.filename,
        }

        for parameter, value in string_parameters.items():
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"'{parameter}' must be a non-empty string.")

        # Validate LLM provider.
        if llm.provider not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(f"Unsupported LLM provider: '{llm.provider}'")

        # Validate the inference server URL.
        if not llm.base_url.startswith(("http://", "https://")):
            raise ConfigurationError("LLM base_url must use HTTP or HTTPS.")

        # Validate positive integer parameters.
        integer_parameters = {
            "llm.timeout": llm.timeout,
            "llm.context_length": llm.context_length,
            "llm.max_output_tokens": llm.max_output_tokens,
        }

        for parameter, value in integer_parameters.items():
            if type(value) is not int or value <= 0:
                raise ConfigurationError(f"'{parameter}' must be a positive integer.")

        # Reserve context space for prompts and tool results.
        if llm.max_output_tokens >= llm.context_length:
            raise ConfigurationError(
                "max_output_tokens must be less than context_length."
            )

        # Validate temperature.
        if (
            type(llm.temperature) not in (int, float)
            or not 0.0 <= llm.temperature <= 2.0
        ):
            raise ConfigurationError("Temperature must be between 0.0 and 2.0.")

        # Validate thinking mode.
        if not isinstance(llm.thinking, bool):
            raise ConfigurationError("Thinking mode must be a Boolean value.")

        # Validate model retention duration.
        if type(llm.keep_alive) is not int or llm.keep_alive < 0:
            raise ConfigurationError("keep_alive must be a non-negative integer.")

        # Validate logging level.
        if logging_config.level not in SUPPORTED_LOG_LEVELS:
            raise ConfigurationError(
                f"Unsupported logging level: '{logging_config.level}'"
            )
