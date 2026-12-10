"""LangChain tool wrappers. Docstrings are the tool descriptions the model sees."""
import json

from langchain_core.tools import tool

from regrag.tools import coldchain, regulations


@tool
def search_regulations(query: str, sources: list[str] | None = None) -> str:
    """Search cold-chain and GDP regulations. Returns passages with citation tags.
    Use precise regulatory terms. Optionally restrict to source names from list_sources."""
    return regulations.search_regulations(query, sources)


@tool
def list_sources() -> list[str]:
    """List the regulation sources available to search."""
    return regulations.list_sources()


@tool
def get_section(source: str, section_contains: str) -> str:
    """Fetch the text of a section by source name and a phrase from its heading,
    e.g. source='EU GDP 2013/C 343/01', section_contains='Transportation'."""
    return regulations.get_section(source, section_contains)


@tool
def analyze_temperature_log(temps_c: list[float], low_c: float, high_c: float,
                            interval_min: float) -> str:
    """Summarize a temperature logger: minutes below/above range, longest excursion,
    min, max and mean kinetic temperature. Use for any calculation on readings."""
    return json.dumps(coldchain.excursion_summary(temps_c, low_c, high_c, interval_min).as_dict())


@tool
def mean_kinetic_temperature(temps_c: list[float]) -> float:
    """Mean kinetic temperature (deg C) of equally spaced readings, delta H = 83.144 kJ/mol."""
    return coldchain.mean_kinetic_temperature(temps_c)


@tool
def list_logger_files() -> list[str]:
    """List the temperature logger files available for analysis."""
    return coldchain.list_logger_files()


@tool
def analyze_logger_file(name: str, low_c: float, high_c: float, interval_min: float) -> str:
    """Load a logger file by name (see list_logger_files) and summarize excursions and MKT
    against the product's range [low_c, high_c] for the file's reading interval."""
    temps = coldchain.load_logger_file(name)
    return json.dumps(coldchain.excursion_summary(temps, low_c, high_c, interval_min).as_dict())


RESEARCH_TOOLS = [search_regulations, list_sources, get_section,
                  analyze_temperature_log, mean_kinetic_temperature,
                  list_logger_files, analyze_logger_file]
