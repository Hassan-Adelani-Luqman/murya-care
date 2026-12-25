"""Contract tests: the Claude Skill, .mcp.json and the setup guide agree with the live server."""

import json
import re
from pathlib import Path

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from app.config import MANIFEST_PATH, REPO_ROOT
from app.mcp.server import PROMPT_NAME, SERVER_NAME, build_server, load_registry
from app.services.ingestion import load_manifest

SKILL_DIR = REPO_ROOT / ".claude" / "skills" / "muryacare-clinical-triage"
SKILL = SKILL_DIR / "SKILL.md"
SETUP_GUIDE = REPO_ROOT / "docs" / "mcp_setup.md"
MCP_CONFIG = REPO_ROOT / ".mcp.json"

# Backticked names shaped like the server's tools, so a renamed or invented tool is caught.
_TOOL_LIKE = re.compile(r"`((?:screen|search|get|check|verify|submit)_[a-z_]+)`")
_RESOURCE = re.compile(r"`(muryacare://[^`]+)`")
_LINK = re.compile(r"\]\(([^)#]+)\)")


def frontmatter(text: str) -> dict[str, str]:
    """The ``---`` block at the top of SKILL.md: one ``key: value`` per line."""
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert match, "SKILL.md must start with a --- frontmatter block"
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(": ")
        assert sep and re.fullmatch(r"[a-z_]+", key), f"Not a key: value line: {line!r}"
        assert key not in fields, f"Duplicate key {key!r}"
        fields[key] = value.strip()
    return fields


def skill_texts() -> dict[Path, str]:
    files = [SKILL, *sorted((SKILL_DIR / "references").glob("*.md"))]
    return {path: path.read_text(encoding="utf-8") for path in files}


@pytest.fixture(scope="module")
def server(index_dir: Path) -> MCPServer:
    registry = load_registry(index_dir, hash_embeddings=True)
    return build_server(registry, manifest=load_manifest(MANIFEST_PATH))


async def live_surface(server: MCPServer) -> tuple[set[str], set[str], set[str]]:
    async with Client(server) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        resources = {str(r.uri) for r in (await client.list_resources()).resources}
        templates = {
            t.uri_template for t in (await client.list_resource_templates()).resource_templates
        }
        prompts = {p.name for p in (await client.list_prompts()).prompts}
    return tools, resources | templates, prompts


# --- The Skill ---


def test_the_frontmatter_is_valid() -> None:
    fields = frontmatter(SKILL.read_text(encoding="utf-8"))
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL_DIR.name
    assert re.fullmatch(r"[a-z0-9-]{1,64}", fields["name"])
    description = fields["description"]
    assert 50 <= len(description) <= 1024
    assert "<" not in description and ">" not in description
    assert "MCP" in description and "Not for real patient" in description


def test_the_skill_stays_lean() -> None:
    body = SKILL.read_text(encoding="utf-8")
    assert len(body.splitlines()) < 100  # details belong in references/


def test_every_linked_file_exists() -> None:
    for path, text in skill_texts().items():
        for target in _LINK.findall(text):
            if target.startswith(("http://", "https://")):
                continue
            assert (path.parent / target).resolve().exists(), f"{path.name} links to {target}"
    linked = set(_LINK.findall(SKILL.read_text(encoding="utf-8")))
    for reference in (SKILL_DIR / "references").glob("*.md"):
        assert f"references/{reference.name}" in linked, f"{reference.name} is never linked"


async def test_every_tool_the_skill_names_is_live(server: MCPServer) -> None:
    tools, resources, prompts = await live_surface(server)
    for path, text in skill_texts().items():
        named = set(_TOOL_LIKE.findall(text))
        assert named <= tools, f"{path.name} names tools the server does not have: {named - tools}"
        uris = set(_RESOURCE.findall(text))
        assert uris <= resources, f"{path.name} names unknown resources: {uris - resources}"
    # The protocol in SKILL.md covers every tool.
    assert set(_TOOL_LIKE.findall(SKILL.read_text(encoding="utf-8"))) == tools
    assert prompts == {PROMPT_NAME}


# --- .mcp.json and the setup guide ---


def test_the_claude_code_config_starts_this_server() -> None:
    config = json.loads(MCP_CONFIG.read_text(encoding="utf-8"))
    entry = config["mcpServers"][SERVER_NAME]
    assert entry["command"] == "uv"
    args = entry["args"]
    assert args[:3] == ["run", "--directory", "backend"]
    assert args[args.index("-m") + 1] == "app.mcp.server"
    assert args[args.index("--transport") + 1] == "stdio"
    assert "env" not in entry  # no keys: the server calls no model


async def test_the_setup_guide_lists_the_live_surface(server: MCPServer) -> None:
    tools, resources, prompts = await live_surface(server)
    guide = SETUP_GUIDE.read_text(encoding="utf-8")
    for name in tools | resources | prompts:
        assert f"`{name}`" in guide, f"docs/mcp_setup.md does not mention {name}"
    assert set(_TOOL_LIKE.findall(guide)) <= tools
    assert "not for real patient care" in guide
