"""
Automotive AI Intelligence Agent (AAIA)
Module: nhtsa_server

Description:
    MCP server providing access to official NHTSA
    vehicle recall and consumer complaint information.
"""

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

from aaia.utils.config_loader import ConfigLoader
from aaia.utils.logger import (
    get_logger,
    setup_logging,
    shutdown_logging,
)

# ==================================================
# Constants
# ==================================================

SERVER_NAME = "aaia-nhtsa"

NHTSA_BASE_URL = "https://api.nhtsa.gov"

RECALLS_ENDPOINT = "/recalls/recallsByVehicle"

COMPLAINTS_ENDPOINT = "/complaints/complaintsByVehicle"

NHTSA_TIMEOUT_SECONDS = 30.0

MIN_MODEL_YEAR = 1900

MAX_RECORD_LIMIT = 10

DEFAULT_RECALL_LIMIT = 3

DEFAULT_COMPLAINT_LIMIT = 3

MAX_TEXT_LENGTH = 350

MAX_COMPONENT_CATEGORIES = 10

SOURCE_NAME = "National Highway Traffic Safety Administration"

RECALL_LOOKUP_URL = "https://www.nhtsa.gov/recalls"

logger = get_logger(__name__)


# ==================================================
# MCP Server Initialization
# ==================================================

mcp = FastMCP(SERVER_NAME)


# ==================================================
# Custom Exceptions
# ==================================================


class NHTSAError(Exception):
    """Base exception for NHTSA operations."""


class NHTSAConnectionError(NHTSAError):
    """Raised when communication with NHTSA fails."""


class NHTSAResponseError(NHTSAError):
    """Raised when NHTSA returns an invalid response."""


class VehicleValidationError(NHTSAError):
    """Raised when vehicle parameters are invalid."""


# ==================================================
# Input Validation
# ==================================================


def validate_vehicle(
    make: str,
    model: str,
    year: int,
    limit: int,
) -> None:
    """Validate vehicle identification and query limits."""

    if not isinstance(make, str) or not make.strip():
        raise VehicleValidationError("Vehicle make must be a non-empty string.")

    if not isinstance(model, str) or not model.strip():
        raise VehicleValidationError("Vehicle model must be a non-empty string.")

    if len(make) > 100 or len(model) > 100:
        raise VehicleValidationError("Vehicle make or model is too long.")

    maximum_year = datetime.now(UTC).year + 2

    if type(year) is not int or not MIN_MODEL_YEAR <= year <= maximum_year:
        raise VehicleValidationError(
            f"Model year must be between {MIN_MODEL_YEAR} and {maximum_year}."
        )

    if type(limit) is not int or not 1 <= limit <= MAX_RECORD_LIMIT:
        raise VehicleValidationError(
            f"Record limit must be between 1 and {MAX_RECORD_LIMIT}."
        )


# ==================================================
# Data Processing Utilities
# ==================================================


def truncate_text(
    value: Any,
    max_length: int = MAX_TEXT_LENGTH,
) -> str:
    """Limit text size before sending data to the model."""

    if value is None:
        return ""

    text = str(value).strip()

    if len(text) <= max_length:
        return text

    return text[: max_length - 3] + "..."


def build_vehicle_parameters(
    make: str,
    model: str,
    year: int,
) -> dict[str, str]:
    """Construct NHTSA vehicle query parameters."""

    return {
        "make": make.strip(),
        "model": model.strip(),
        "modelYear": str(year),
    }


def build_source_url(
    endpoint: str,
    parameters: dict[str, str],
) -> str:
    """Construct a traceable source URL."""

    url = httpx.URL(
        f"{NHTSA_BASE_URL}{endpoint}",
        params=parameters,
    )

    return str(url)


# ==================================================
# NHTSA REST API Communication
# ==================================================


def fetch_nhtsa_records(
    endpoint: str,
    parameters: dict[str, str],
) -> list[dict[str, Any]]:
    """Retrieve and validate records from the NHTSA API."""

    url = f"{NHTSA_BASE_URL}{endpoint}"

    logger.info(
        "NHTSA request started. Endpoint: %s",
        endpoint,
    )

    try:
        with httpx.Client(
            timeout=NHTSA_TIMEOUT_SECONDS,
            headers={"Accept": "application/json"},
        ) as client:
            response = client.get(
                url,
                params=parameters,
            )

    except httpx.TimeoutException as error:
        logger.error("NHTSA request timed out.")

        raise NHTSAConnectionError("NHTSA request timed out.") from error

    except httpx.RequestError as error:
        logger.error("NHTSA communication failed.")

        raise NHTSAConnectionError("Unable to communicate with NHTSA.") from error

    try:
        response.raise_for_status()

    except httpx.HTTPStatusError as error:
        logger.error(
            "NHTSA HTTP error: %d",
            response.status_code,
        )

        raise NHTSAResponseError(
            f"NHTSA returned HTTP {response.status_code}."
        ) from error

    try:
        payload = response.json()

    except ValueError as error:
        raise NHTSAResponseError("NHTSA returned invalid JSON.") from error

    if not isinstance(payload, dict):
        raise NHTSAResponseError("Invalid NHTSA response structure.")

    records = payload.get("results")

    if not isinstance(records, list):
        raise NHTSAResponseError(
            "NHTSA response does not contain a valid results list."
        )

    if not all(isinstance(record, dict) for record in records):
        raise NHTSAResponseError("NHTSA returned malformed records.")

    logger.info(
        "NHTSA request completed. Records received: %d",
        len(records),
    )

    return records


# ==================================================
# Recall Data Processing
# ==================================================


def normalize_recall(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Extract relevant information from a recall record."""

    return {
        "campaign_number": record.get("NHTSACampaignNumber"),
        "manufacturer": record.get("Manufacturer"),
        "report_date": record.get("ReportReceivedDate"),
        "component": record.get("Component"),
        "summary": truncate_text(record.get("Summary")),
        "consequence": truncate_text(record.get("Consequence")),
        "remedy": truncate_text(record.get("Remedy")),
    }


# ==================================================
# Complaint Data Processing
# ==================================================


def normalize_complaint(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Extract relevant information from a consumer complaint."""

    return {
        "odi_number": record.get("odiNumber"),
        "components": record.get("components"),
        "incident_date": record.get("dateOfIncident"),
        "crash": record.get("crash"),
        "fire": record.get("fire"),
        "injuries": record.get("numberOfInjuries"),
        "summary": truncate_text(record.get("summary")),
    }


def summarize_components(
    records: list[dict[str, Any]],
) -> dict[str, int]:
    """Count reported complaints by component category."""

    component_counts: Counter[str] = Counter()

    for record in records:
        raw_components = record.get("components")

        if not isinstance(raw_components, str):
            component_counts["UNKNOWN"] += 1
            continue

        # A single complaint may identify multiple components.
        # Count each category only once per complaint.
        components = {
            component.strip().upper()
            for component in raw_components.split(",")
            if component.strip()
        }

        if not components:
            components = {"UNKNOWN"}

        component_counts.update(components)

    return dict(component_counts.most_common(MAX_COMPONENT_CATEGORIES))


# ==================================================
# MCP Tool 01: Vehicle Recalls
# ==================================================


@mcp.tool()
def get_vehicle_recalls(
    make: str,
    model: str,
    year: int,
    limit: int = DEFAULT_RECALL_LIMIT,
) -> dict[str, Any]:
    """
    Retrieve official NHTSA vehicle safety recall campaigns.

    Args:
        make: Vehicle manufacturer, such as Honda.
        model: Vehicle model, such as Accord.
        year: Vehicle model year, such as 2005.
        limit: Maximum number of detailed records to return.

    Returns:
        Recall campaign information, record counts,
        and official source references.

    Results apply to the requested model year and do not
    establish the outstanding recall status of a specific VIN.
    """

    validate_vehicle(make, model, year, limit)

    parameters = build_vehicle_parameters(
        make,
        model,
        year,
    )

    records = fetch_nhtsa_records(
        RECALLS_ENDPOINT,
        parameters,
    )

    recalls = [normalize_recall(record) for record in records[:limit]]

    return {
        "status": "success",
        "source": SOURCE_NAME,
        "source_url": build_source_url(
            RECALLS_ENDPOINT,
            parameters,
        ),
        "retrieved_at": datetime.now(UTC).isoformat(),
        "vehicle": {
            "make": make.strip(),
            "model": model.strip(),
            "year": year,
        },
        "total_records": len(records),
        "returned_records": len(recalls),
        "results_truncated": len(records) > len(recalls),
        "recalls": recalls,
        "vin_lookup_url": RECALL_LOOKUP_URL,
        "disclaimer": (
            "Model-year recall results do not establish "
            "VIN-specific recall applicability or repair status. "
            "Detailed records may contain shortened text."
        ),
    }


# ==================================================
# MCP Tool 02: Vehicle Complaints
# ==================================================


@mcp.tool()
def get_vehicle_complaints(
    make: str,
    model: str,
    year: int,
    limit: int = DEFAULT_COMPLAINT_LIMIT,
) -> dict[str, Any]:
    """
    Retrieve and summarize NHTSA consumer vehicle complaints.

    Args:
        make: Vehicle manufacturer, such as Honda.
        model: Vehicle model, such as Accord.
        year: Vehicle model year, such as 2005.
        limit: Maximum number of detailed complaints to return.

    Returns:
        Complaint counts, component categories, sample
        complaints, and official source references.

    Consumer complaints are reports, not confirmed defects.
    """

    validate_vehicle(make, model, year, limit)

    parameters = build_vehicle_parameters(
        make,
        model,
        year,
    )

    records = fetch_nhtsa_records(
        COMPLAINTS_ENDPOINT,
        parameters,
    )

    component_summary = summarize_components(records)

    complaints = [normalize_complaint(record) for record in records[:limit]]

    return {
        "status": "success",
        "source": SOURCE_NAME,
        "source_url": build_source_url(
            COMPLAINTS_ENDPOINT,
            parameters,
        ),
        "retrieved_at": datetime.now(UTC).isoformat(),
        "vehicle": {
            "make": make.strip(),
            "model": model.strip(),
            "year": year,
        },
        "total_records": len(records),
        "returned_records": len(complaints),
        "results_truncated": len(records) > len(complaints),
        "complaints_by_component": component_summary,
        "sample_complaints": complaints,
        "disclaimer": (
            "Complaints are consumer reports, not verified defects. "
            "A complaint may involve multiple component categories. "
            "Counts do not establish vehicle failure rates. "
            "Detailed records may contain shortened text."
        ),
    }


# ==================================================
# Server Lifecycle
# ==================================================


def main() -> None:
    """Initialize logging and start the NHTSA MCP server."""

    config = ConfigLoader().load()

    # Give the MCP subprocess its own log file to prevent
    # competing log rotations with the main application.
    server_logging = replace(
        config.logging,
        filename="nhtsa_server.log",
    )

    setup_logging(server_logging)

    try:
        logger.info(
            "Starting MCP server: %s",
            SERVER_NAME,
        )

        mcp.run(transport="stdio")

    finally:
        logger.info("NHTSA MCP server stopped.")

        shutdown_logging()


# ==================================================
# Entry Point
# ==================================================

if __name__ == "__main__":
    main()
