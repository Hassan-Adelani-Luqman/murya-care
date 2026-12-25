"""Tests for the MCP server through the MCP protocol: in memory with the SDK client, and as a
real stdio subprocess. Offline: the index is the test index, searched with hash embeddings."""

import json
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError

from app.config import MANIFEST_PATH
from app.mcp.server import PROMPT_NAME, build_server, load_registry, main
from app.schemas.clinical import ResponseStatus, TriageLevel
from app.services.ingestion import load_manifest
from app.services.tools import TOOL_SPECS
from tests.fakes import ZINC, ZINC_QUOTE, draft

BACKEND = Path(__file__).resolve().parents[1]
MUAC = "who_chw_2011_p035_c001"
MUAC_QUOTE = "A RED reading on the MUAC strap indicates severe malnutrition."
ZINC_QUESTION = "How long do I give zinc to a 4 month old with diarrhoea?"
ZINC_ANSWER = draft(
    "Give zinc for 10 days.", ["Give 1 dose daily for 10 days."], ZINC, ZINC_QUOTE
).model_dump(mode="json")


@pytest.fixture(scope="module")
def server(index_dir: Path) -> MCPServer:
    registry = load_registry(index_dir, hash_embeddings=True)
    return build_server(registry, manifest=load_manifest(MANIFEST_PATH))


@asynccontextmanager
async def connect(server: MCPServer) -> AsyncIterator[Client]:
    # Opened inside each test: an async fixture would enter and leave it in different tasks.
    async with Client(server) as connected:
        yield connected


async def call(client: Client, name: str, **arguments: Any) -> tuple[bool, dict[str, Any]]:
    result = await client.call_tool(name, arguments)
    text = result.content[0].text  # type: ignore[union-attr]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = {"message": text}
    return result.is_error, payload


# --- Tools ---


async def test_the_five_tools_match_the_shared_tool_layer(server: MCPServer) -> None:
    async with connect(server) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == set(TOOL_SPECS)
        for name, tool in tools.items():
            spec = TOOL_SPECS[name]
            assert tool.description == spec.description
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.open_world_hint is False
            # The same arguments, with the same required ones, as the registry's strict model.
            expected = spec.input_schema()
            assert set(tool.input_schema["properties"]) == set(expected["properties"])
            assert set(tool.input_schema.get("required", [])) == set(expected.get("required", []))


async def test_search_then_verify_in_one_session(server: MCPServer) -> None:
    async with connect(server) as client:
        is_error, found = await call(client, "search_who_guidelines", query="zinc dose diarrhoea")
        assert not is_error and ZINC in [hit["chunk_id"] for hit in found["results"]]
        is_error, verified = await call(
            client, "verify_clinical_draft", question=ZINC_QUESTION, draft=ZINC_ANSWER
        )
        assert not is_error
        assert verified["passed"] is True
        assert verified["guidance"]["status"] == "ANSWERED"
        assert verified["guidance"]["citations"][0]["chunk_id"] == ZINC


async def test_only_passages_this_server_returned_can_be_cited(index_dir: Path) -> None:
    registry = load_registry(index_dir, hash_embeddings=True)
    fresh = build_server(registry, manifest=load_manifest(MANIFEST_PATH))
    async with connect(fresh) as client:
        # This server never returned the zinc passage, so it cannot be cited.
        _, verified = await call(
            client, "verify_clinical_draft", question=ZINC_QUESTION, draft=ZINC_ANSWER
        )
    assert verified["passed"] is False
    assert f"citation_hallucination_caught:{ZINC}" in verified["issues"]
    assert verified["guidance"]["status"] == ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE


async def test_an_urgent_measurement_forces_an_emergency(server: MCPServer) -> None:
    async with connect(server) as client:
        _, report = await call(client, "check_clinical_thresholds", age_months=10, muac_mm=112)
        [finding] = report["findings"]
        assert finding["red_flag"] == "severe_malnutrition_muac"
        routine = draft(
            "A red MUAC reading means severe malnutrition.",
            ["Red on the MUAC strap indicates severe malnutrition."],
            MUAC,
            MUAC_QUOTE,
        ).model_dump(mode="json")
        _, verified = await call(
            client,
            "verify_clinical_draft",
            question="10 month old, MUAC 112 mm",
            draft=routine,
            urgent_findings=[finding["red_flag"]],
        )
        assert verified["guidance"]["triage_level"] == TriageLevel.EMERGENCY
        assert verified["guidance"]["escalation_required"] is True


async def test_danger_signs_are_screened_in_hausa(server: MCPServer) -> None:
    async with connect(server) as client:
        is_error, screen = await call(client, "screen_danger_signs", text="Yaro yana farfaɗiya")
        assert not is_error
        assert screen["red_flags_detected"] == ["convulsions"]
        assert screen["mandatory_triage"] == "EMERGENCY"


async def test_invalid_arguments_are_tool_errors_that_do_not_echo_input(server: MCPServer) -> None:
    async with connect(server) as client:
        text = "call 0803 123 4567 " + "x" * 1000
        is_error, payload = await call(client, "screen_danger_signs", text=text)
        assert is_error
        assert "0803" not in json.dumps(payload)
        is_error, _ = await call(client, "search_who_guidelines", query="zinc", top_k=99)
        assert is_error


async def test_tool_failures_are_structured_errors(server: MCPServer) -> None:
    async with connect(server) as client:
        is_error, payload = await call(
            client, "search_who_guidelines", query="zinc", doc_slug="who_made_up"
        )
        assert is_error and payload["error"] == "unknown_doc_slug"
        is_error, payload = await call(client, "get_guideline_passage", chunk_id="who_imci_p999")
        assert is_error and payload["error"] == "chunk_not_found"


async def test_a_threshold_call_needs_a_measurement(server: MCPServer) -> None:
    async with connect(server) as client:
        is_error, payload = await call(client, "check_clinical_thresholds", age_months=10)
        assert is_error and payload["error"] == "invalid_arguments"


# --- Resources and the prompt ---


async def test_the_manifest_lists_the_manuals(server: MCPServer) -> None:
    async with connect(server) as client:
        result = await client.read_resource("muryacare://guidelines/manifest")
        manifest = json.loads(result.contents[0].text)  # type: ignore[union-attr]
        assert manifest["demo_only"] is True
        slugs = {doc["doc_slug"]: doc["chunk_count"] for doc in manifest["documents"]}
        assert slugs["who_chw_2011"] == 18 and sum(slugs.values()) == 26
        chw = next(doc for doc in manifest["documents"] if doc["doc_slug"] == "who_chw_2011")
        assert "precedence" in chw["notes"]


async def test_a_passage_can_be_read_by_chunk_id(server: MCPServer) -> None:
    async with connect(server) as client:
        templates = (await client.list_resource_templates()).resource_templates
        assert [t.uri_template for t in templates] == ["muryacare://guidelines/{chunk_id}"]
        result = await client.read_resource(f"muryacare://guidelines/{ZINC}")
        chunk = json.loads(result.contents[0].text)  # type: ignore[union-attr]
        assert chunk["chunk_id"] == ZINC and ZINC_QUOTE in chunk["text"]
        with pytest.raises(MCPError):
            await client.read_resource("muryacare://guidelines/who_imci_p999")


async def test_the_latest_report_is_served(server: MCPServer) -> None:
    async with connect(server) as client:
        result = await client.read_resource("muryacare://evals/latest")
        report = json.loads(result.contents[0].text)  # type: ignore[union-attr]
        assert "metrics" in report


async def test_a_missing_report_is_an_error(index_dir: Path, tmp_path: Path) -> None:
    registry = load_registry(index_dir, hash_embeddings=True)
    server = build_server(
        registry, manifest=load_manifest(MANIFEST_PATH), latest_report=tmp_path / "none.json"
    )
    async with connect(server) as client:
        with pytest.raises(MCPError):
            await client.read_resource("muryacare://evals/latest")


async def test_the_triage_prompt_carries_the_protocol(server: MCPServer) -> None:
    async with connect(server) as client:
        prompts = (await client.list_prompts()).prompts
        assert [p.name for p in prompts] == [PROMPT_NAME]
        result = await client.get_prompt(
            PROMPT_NAME, {"query": "Child with cough", "language": "ha"}
        )
        body = result.messages[0].content.text  # type: ignore[union-attr]
        for tool in ("screen_danger_signs", "check_clinical_thresholds", "verify_clinical_draft"):
            assert tool in body
        assert "<question>\nChild with cough\n</question>" in body
        assert "Hausa" in body and "not for real patient care" in body


# --- Running it ---


def server_command(index_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "app.mcp.server",
        "--transport",
        "stdio",
        "--index-dir",
        str(index_dir),
        "--hash-embeddings",
    ]


def test_stdio_writes_nothing_but_protocol_to_stdout(index_dir: Path) -> None:
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "smoke-test", "version": "0"},
        },
    }
    process = subprocess.run(  # noqa: S603 - our own module, fixed arguments
        server_command(index_dir),
        input=json.dumps(initialize) + "\n",
        capture_output=True,
        text=True,
        cwd=BACKEND,
        timeout=120,
        check=False,
    )
    lines = process.stdout.splitlines()
    assert lines, process.stderr
    # The very first bytes are the reply to initialize: no banner, log line or warning.
    first = json.loads(lines[0])
    assert first["jsonrpc"] == "2.0" and first["id"] == 1
    assert first["result"]["serverInfo"]["name"] == "muryacare"
    assert all(json.loads(line)["jsonrpc"] == "2.0" for line in lines)


async def test_a_stdio_client_can_call_a_tool(index_dir: Path) -> None:
    command = server_command(index_dir)
    parameters = StdioServerParameters(command=command[0], args=command[1:], cwd=BACKEND)
    async with Client(parameters) as client:
        result = await client.call_tool("screen_danger_signs", {"text": "convulsions"})
    assert json.loads(result.content[0].text)["red_flags_detected"] == ["convulsions"]  # type: ignore[union-attr]


def test_http_listens_only_on_this_machine() -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--transport", "streamable-http", "--host", "0.0.0.0"])  # noqa: S104
    assert raised.value.code == 2
