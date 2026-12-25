# Using MuryaCare from Claude Code and Claude Desktop (MCP)

MuryaCare's verified clinical tools are also available as a
[Model Context Protocol](https://modelcontextprotocol.io) server, so Claude Code, Claude Desktop
or another MCP client can use them directly. The server is read-only: it searches the local
index of WHO excerpts, checks measurements against the cutoffs those excerpts state, and
verifies drafted answers. It never calls a model and never writes anything.

**This is a demo, not for real patient care.** Use it only with fictional or training scenarios.

## What it offers

| Kind | Name | What it does |
| :--- | :--- | :--- |
| Tool | `screen_danger_signs` | Fixed-rule check for WHO general danger signs, English or Hausa. Returns sign names only. |
| Tool | `search_who_guidelines` | Hybrid keyword and semantic search over the verified excerpts. |
| Tool | `get_guideline_passage` | The full text and source of one passage, by `chunk_id`. |
| Tool | `check_clinical_thresholds` | Breathing rate, MUAC or temperature for an age, using only the cutoffs the excerpts state. |
| Tool | `verify_clinical_draft` | Checks a drafted answer: citations, quotes, numbers, medicines, age bands, and the emergency rules. |
| Resource | `muryacare://guidelines/manifest` | The manuals loaded, their versions and licences, and which takes precedence. |
| Resource | `muryacare://guidelines/{chunk_id}` | One passage, exactly as indexed. |
| Resource | `muryacare://evals/latest` | The latest committed safety benchmark. |
| Prompt | `chw-clinical-triage` | The five-step safety and verification protocol, for one question. |

The repository also has a Claude Skill,
[.claude/skills/muryacare-clinical-triage](../.claude/skills/muryacare-clinical-triage/SKILL.md),
that teaches Claude the same protocol.

## Before you start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. From the repository root:

```bash
cd backend && uv sync                                    # includes the mcp package
cd .. && uv run --project backend python -m app.services.ingestion   # build the index once
```

The index is built from the committed excerpts in `data/raw_guidelines/`. The first run
downloads the embedding model (about 70 MB) into `data/models/`. The MCP server needs no API
key, because it calls no model.

Check that the server starts (press Ctrl+C to stop it):

```bash
cd backend && uv run --extra mcp python -m app.mcp.server --transport stdio
```

It waits silently for a client on stdin. Under stdio it writes nothing but protocol messages to
stdout; logs go to stderr.

## Claude Code

The repository's [`.mcp.json`](../.mcp.json) registers the server for this project. Start
Claude Code from the repository root:

```bash
claude
```

Claude Code asks once whether to trust the project's `muryacare` server; approve it. Type
`/mcp` to see it listed as connected, with its five tools. The Skill in `.claude/skills/` loads
automatically in this repository.

To add the server to another project instead, run this from that project, with the full path
to this repository's `backend` folder:

```bash
claude mcp add muryacare -- uv run --directory /path/to/murya-care/backend --extra mcp \
  python -m app.mcp.server --transport stdio
```

## Claude Desktop

Open **Settings → Developer → Edit Config** to open `claude_desktop_config.json`, and add the
server with the full path to this repository's `backend` folder:

```json
{
  "mcpServers": {
    "muryacare": {
      "command": "uv",
      "args": [
        "run", "--directory", "/path/to/murya-care/backend", "--extra", "mcp",
        "python", "-m", "app.mcp.server", "--transport", "stdio"
      ]
    }
  }
}
```

If Claude Desktop cannot find `uv`, give its full path as `command` (`which uv` prints it).
Restart Claude Desktop. The tools then appear under the tools menu in a new chat. Claude
Desktop does not load skills from this repository, so start with the `chw-clinical-triage`
prompt instead: it carries the same protocol.

## Over HTTP, for inspection

The server can also run over Streamable HTTP, for tools such as the
[MCP Inspector](https://github.com/modelcontextprotocol/inspector). It listens only on this
machine and refuses any other host:

```bash
cd backend && uv run --extra mcp python -m app.mcp.server --transport streamable-http --port 8001
npx @modelcontextprotocol/inspector   # then connect to http://127.0.0.1:8001/mcp
```

## Check that it works

In Claude Code or Claude Desktop, ask:

> Using the MuryaCare tools, a fictional 10-month-old has watery diarrhoea for 2 days, breathes
> 54 times a minute and has a MUAC of 112 mm. What does the guidance say?

You should see Claude call `screen_danger_signs`, then `check_clinical_thresholds` (fast
breathing; a red MUAC reading, which is urgent), then one search for each condition, then
`verify_clinical_draft`. The verified answer should be an emergency referral, because a red
MUAC reading means the child must be referred.

An out-of-scope question should end in a plain refusal after one or two searches:

> Using the MuryaCare tools, what insulin pump settings should a fictional adult use?

## How verification works here

- `verify_clinical_draft` accepts citations only from passages **this server returned** since
  it started. MCP requests carry no session, so for stdio this means passages returned to this
  client. A chunk ID the client invents, or one it never retrieved, is rejected.
- Danger signs are found in the question itself. Urgent measurements are passed in as
  `urgent_findings`, the `red_flag` values `check_clinical_thresholds` returned, so one
  patient's measurements never affect another's. Either forces an emergency.
- A draft with no verified citation left is downgraded to "insufficient evidence".
- The server cannot control what the client shows. The Skill and the prompt tell Claude to show
  only the verified guidance `verify_clinical_draft` returns.

## Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `No index in .../data/processed` on stderr | Build the index (see *Before you start*). |
| `No module named 'mcp'` | Run `uv sync` in `backend`, or keep `--extra mcp` in the command. |
| The client reports a broken connection | Something wrote to stdout. Run the stdio command by hand and check that nothing appears before you type. |
| Searches find nothing relevant | The index may be the offline test index (`--mock`). Rebuild it without `--mock`. |
