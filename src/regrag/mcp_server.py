"""Expose RegRAG's tools over the Model Context Protocol.

Any MCP client (Claude Desktop, Claude Code, an IDE, another agent) can then search the
regulations and run the cold-chain calculations.

Run:  python -m regrag.mcp_server                 # stdio
      python -m regrag.mcp_server --http          # streamable HTTP on :8765/mcp
Built on the MCP Python SDK v2 (MCPServer, formerly FastMCP).
"""
import sys

from mcp.server.mcpserver import MCPServer

from regrag.tools import coldchain, regulations

server = MCPServer(
    name="regrag",
    instructions="Search pharma cold-chain / GDP regulations with citations, and run "
                 "deterministic temperature-log calculations.",
)


@server.tool()
def search_regulations(query: str, sources: list[str] | None = None) -> str:
    """Search the regulations. Returns passages with [source, page] citation tags."""
    return regulations.search_regulations(query, sources)


@server.tool()
def get_section(source: str, section_contains: str) -> str:
    """Fetch a section's text by source name and a phrase from its heading."""
    return regulations.get_section(source, section_contains)


@server.tool()
def analyze_temperature_log(temps_c: list[float], low_c: float, high_c: float,
                            interval_min: float) -> dict:
    """Minutes out of range, longest excursion, min/max and mean kinetic temperature."""
    return coldchain.excursion_summary(temps_c, low_c, high_c, interval_min).as_dict()


@server.tool()
def analyze_logger_file(name: str, low_c: float, high_c: float, interval_min: float) -> dict:
    """Summarize a stored logger file (see the regrag://loggers resource)."""
    temps = coldchain.load_logger_file(name)
    return coldchain.excursion_summary(temps, low_c, high_c, interval_min).as_dict()


@server.resource("regrag://loggers")
def loggers() -> str:
    """Names of the stored temperature logger files."""
    return "\n".join(coldchain.list_logger_files())


@server.resource("regrag://sources")
def sources() -> str:
    """The list of regulation sources in the index."""
    return "\n".join(regulations.list_sources())


if __name__ == "__main__":
    if "--http" in sys.argv:
        server.run(transport="streamable-http", host="0.0.0.0", port=8765)
    else:
        server.run()
