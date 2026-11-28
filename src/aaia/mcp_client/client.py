"""
Automotive AI Intelligence Agent (AAIA)
Module: client

Description:
    Generic MCP client supporting server lifecycle management,
    dynamic tool discovery, tool execution, structured response
    processing, and Ollama-compatible tool definitions.
"""

import asyncio
import json
import sys
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

from aaia.utils.logger import get_logger

# ==================================================
# Constants
# ==================================================

DEFAULT_TIMEOUT_SECONDS = 60

MAX_DISCOVERY_PAGES = 100

logger = get_logger(__name__)


# ==================================================
# Custom Exceptions
# ==================================================


class MCPError(Exception):
    """Base exception for MCP client operations."""


class MCPConnectionError(MCPError):
    """Raised when an MCP server connection fails."""


class MCPDiscoveryError(MCPError):
    """Raised when MCP tool discovery fails."""


class MCPToolNotFoundError(MCPError):
    """Raised when a requested tool is not registered."""


class MCPToolExecutionError(MCPError):
    """Raised when an MCP tool execution fails."""


class MCPRegistrationError(MCPError):
    """Raised when server or tool registration fails."""


# ==================================================
# Data Classes
# ==================================================


@dataclass(frozen=True, slots=True)
class MCPTool:
    """Represents a tool discovered from an MCP server."""

    name: str
    description: str
    server_name: str
    input_schema: dict[str, Any]

    def to_ollama_format(self) -> dict[str, Any]:
        """Convert the MCP tool into an Ollama tool definition."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(self.input_schema),
            },
        }


@dataclass(frozen=True, slots=True)
class MCPToolResult:
    """Represents the result of an MCP tool execution."""

    tool_name: str
    server_name: str
    success: bool
    content: str
    structured_content: dict[str, Any] | None = None

    def to_model_content(self) -> str:
        """Return a serialized result suitable for the LLM."""

        if self.structured_content is not None:
            return json.dumps(
                self.structured_content,
                ensure_ascii=False,
                separators=(",", ":"),
            )

        return self.content


# ==================================================
# MCP Client
# ==================================================


class MCPClient:
    """Manages MCP servers, sessions, and registered tools."""

    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the MCP client."""

        if type(timeout) is not int or timeout <= 0:
            raise ValueError("MCP timeout must be a positive integer.")

        self._timeout = timeout

        self._sessions: dict[str, ClientSession] = {}

        self._tools: dict[str, MCPTool] = {}

        self._exit_stack = AsyncExitStack()

        self._active = False

        self._owner_task: asyncio.Task[Any] | None = None

    # --------------------------------------------------
    # Context Manager and Lifecycle
    # --------------------------------------------------

    async def __aenter__(self) -> "MCPClient":
        """Initialize asynchronous resource management."""

        if self._active:
            raise MCPConnectionError("MCP client is already active.")

        await self._exit_stack.__aenter__()

        self._owner_task = asyncio.current_task()

        self._active = True

        logger.info("MCP client initialized.")

        return self

    async def __aexit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        """Release MCP sessions and subprocess resources."""

        await self.close()

    def _ensure_active(self) -> None:
        """Verify that the client is active."""

        if not self._active:
            raise MCPConnectionError(
                "MCP client is not active. Use an asynchronous context manager."
            )

    def _ensure_owner_task(self) -> None:
        """Enforce same-task connection and cleanup."""

        if asyncio.current_task() is not self._owner_task:
            raise MCPConnectionError(
                "MCP server lifecycle operations must execute "
                "in the task that opened the client."
            )

    async def close(self) -> None:
        """Close all MCP sessions and subprocesses."""

        if not self._active:
            return

        self._ensure_owner_task()

        logger.info(
            "Closing MCP client. Connected servers: %d",
            len(self._sessions),
        )

        try:
            await self._exit_stack.aclose()

        finally:
            self._sessions.clear()
            self._tools.clear()

            self._active = False
            self._owner_task = None

        logger.info("MCP client closed.")

    # --------------------------------------------------
    # Server Connection
    # --------------------------------------------------

    async def connect_server(
        self,
        name: str,
        module: str,
    ) -> None:
        """Launch and connect to a Python MCP server."""

        self._ensure_active()
        self._ensure_owner_task()

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Server name must be a non-empty string.")

        if not isinstance(module, str) or not module.strip():
            raise ValueError("Server module must be a non-empty string.")

        if name in self._sessions:
            raise MCPRegistrationError(f"Server '{name}' is already connected.")

        server_parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", module],
        )

        logger.info(
            "Connecting to MCP server: %s",
            name,
        )

        # Keep new resources isolated until initialization
        # and tool discovery have completed successfully.
        async with AsyncExitStack() as pending_stack:
            try:
                read_stream, write_stream = await pending_stack.enter_async_context(
                    stdio_client(server_parameters)
                )

                session = await pending_stack.enter_async_context(
                    ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=timedelta(seconds=self._timeout),
                    )
                )

                await session.initialize()

            except Exception as error:
                logger.error(
                    "MCP server initialization failed: %s",
                    name,
                )

                raise MCPConnectionError(
                    f"Unable to initialize server '{name}': {error}"
                ) from error

            # Discover tools before committing the connection.
            discovered_tools = await self._discover_tools(
                server_name=name,
                session=session,
            )

            # Reject duplicate names without changing the
            # existing tool registry.
            for tool_name in discovered_tools:
                if tool_name in self._tools:
                    raise MCPRegistrationError(
                        f"Tool '{tool_name}' is already registered."
                    )

            # Transfer resource ownership to the client.
            self._exit_stack.push_async_callback(pending_stack.pop_all().aclose)

            self._sessions[name] = session
            self._tools.update(discovered_tools)

        logger.info(
            "MCP server connected: %s. Tools discovered: %d",
            name,
            len(discovered_tools),
        )

    # --------------------------------------------------
    # Tool Discovery
    # --------------------------------------------------

    async def _discover_tools(
        self,
        server_name: str,
        session: ClientSession,
    ) -> dict[str, MCPTool]:
        """Discover all tools exposed by an MCP server."""

        discovered: dict[str, MCPTool] = {}

        cursor: str | None = None
        seen_cursors: set[str] = set()

        try:
            for _ in range(MAX_DISCOVERY_PAGES):
                if cursor is None:
                    response = await session.list_tools()
                else:
                    response = await session.list_tools(
                        cursor=cursor,
                    )

                for tool in response.tools:
                    if tool.name in discovered:
                        raise MCPRegistrationError(
                            f"Duplicate tool '{tool.name}' from server '{server_name}'."
                        )

                    discovered[tool.name] = MCPTool(
                        name=tool.name,
                        description=tool.description or "",
                        server_name=server_name,
                        input_schema=deepcopy(tool.inputSchema),
                    )

                cursor = response.nextCursor

                if cursor is None:
                    return discovered

                if cursor in seen_cursors:
                    raise MCPDiscoveryError("Repeated MCP pagination cursor.")

                seen_cursors.add(cursor)

            raise MCPDiscoveryError("Maximum MCP discovery pages exceeded.")

        except MCPError:
            raise

        except Exception as error:
            raise MCPDiscoveryError(
                f"Unable to discover tools from server '{server_name}': {error}"
            ) from error

    # --------------------------------------------------
    # Server and Tool Registry
    # --------------------------------------------------

    def list_servers(self) -> list[str]:
        """Return the names of connected MCP servers."""

        self._ensure_active()

        return list(self._sessions)

    def list_tools(self) -> list[MCPTool]:
        """Return all registered MCP tools."""

        self._ensure_active()

        return deepcopy(list(self._tools.values()))

    def get_tool(self, name: str) -> MCPTool:
        """Retrieve a registered tool by name."""

        self._ensure_active()

        tool = self._tools.get(name)

        if tool is None:
            raise MCPToolNotFoundError(f"Tool '{name}' is not registered.")

        return deepcopy(tool)

    def get_ollama_tools(self) -> list[dict[str, Any]]:
        """Return registered tools in Ollama-compatible format."""

        self._ensure_active()

        return [tool.to_ollama_format() for tool in self._tools.values()]

    # --------------------------------------------------
    # Tool Execution
    # --------------------------------------------------

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolResult:
        """Execute a registered MCP tool."""

        self._ensure_active()

        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a dictionary.")

        tool = self.get_tool(name)

        session = self._sessions.get(tool.server_name)

        if session is None:
            raise MCPConnectionError(f"Server '{tool.server_name}' is not connected.")

        logger.info(
            "Executing MCP tool: %s. Server: %s",
            name,
            tool.server_name,
        )

        try:
            response = await session.call_tool(
                name=name,
                arguments=arguments or {},
                read_timeout_seconds=timedelta(seconds=self._timeout),
            )

        except Exception as error:
            logger.error(
                "MCP tool request failed: %s",
                name,
            )

            raise MCPToolExecutionError(
                f"Tool '{name}' request failed: {error}"
            ) from error

        result = self._parse_tool_result(
            tool=tool,
            response=response,
        )

        if not result.success:
            logger.warning(
                "MCP tool returned an error: %s",
                name,
            )

            raise MCPToolExecutionError(
                f"Tool '{name}' returned an error: "
                f"{result.content or 'No error details provided.'}"
            )

        logger.info(
            "MCP tool completed successfully: %s",
            name,
        )

        return result

    # --------------------------------------------------
    # Response Processing
    # --------------------------------------------------

    @staticmethod
    def _parse_tool_result(
        tool: MCPTool,
        response: CallToolResult,
    ) -> MCPToolResult:
        """Convert an MCP response into an application result."""

        text_parts: list[str] = []

        for item in response.content:
            if isinstance(item, TextContent):
                text_parts.append(item.text)

        content = "\n".join(text_parts)

        # Prefer native structured MCP responses.
        structured_content = response.structuredContent

        # Support servers that return JSON as plain text.
        if structured_content is None and content:
            try:
                parsed_content = json.loads(content)

                if isinstance(parsed_content, dict):
                    structured_content = parsed_content

            except json.JSONDecodeError:
                # Ordinary text responses are also valid.
                pass

        return MCPToolResult(
            tool_name=tool.name,
            server_name=tool.server_name,
            success=not response.isError,
            content=content,
            structured_content=structured_content,
        )
