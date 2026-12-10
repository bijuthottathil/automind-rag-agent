import asyncio
import json

from regrag.mcp_server import server


def test_mcp_lists_tools_and_runs_calculation():
    async def run():
        names = {t.name for t in await server.list_tools()}
        assert {"search_regulations", "get_section", "analyze_temperature_log"} <= names
        res = await server.call_tool("analyze_temperature_log",
                                     {"temps_c": [5, 9, 10, 5], "low_c": 2, "high_c": 8,
                                      "interval_min": 15})
        return json.loads(res.content[0].text)

    out = asyncio.run(run())
    assert out["minutes_above"] == 30
