# When to use a fixed pipeline, a bounded agent, or MCP with a Skill

MuryaCare answers the same clinical questions three ways. They share one verified tool layer
and the same safety rules: danger signs and prompt injection are checked with fixed rules before
any model runs, every citation and number is checked against the passages afterwards, and a
danger sign always forces an emergency.

| | Fixed pipeline (`mode=pipeline`) | Bounded agent (`mode=agent`) | MCP server + Skill |
| :--- | :--- | :--- | :--- |
| Who controls the steps | The code: one search, one draft, one check | The model, inside hard limits: 5 turns, 8 tool calls, 1 correction, a time limit | The client's model, guided by the Skill or prompt |
| Model calls per answer | 1 (2 to 3 for Hausa) | 2 to 5 | Whatever the client makes |
| Where verification is enforced | Server | Server | Server returns the verdict; the client decides what to show |
| Best for | Single-topic lookups, high volume, free-tier hosting | Several conditions in one question, measurements to classify, weak first searches | Using the verified tools inside Claude Code, Claude Desktop or another MCP client |
| Main risk | Misses a second condition when one search cannot cover both | Cost and latency; more ways to stop early, which fail closed | The client can ignore the verdict |

## Choosing

- **Start with the fixed pipeline.** It is the cheapest and fastest, and on this corpus it already
  answers most single-condition questions. It is the only mode the public demo runs.
- **Use the bounded agent when a question has two or more conditions or gives measurements.**
  It searches once per condition and classifies measurements with fixed cutoffs instead of
  asking the model to apply them. It can also correct a rejected citation once.
- **Use the MCP server and Skill when the work happens in an MCP client**, such as a developer
  or trainer exploring the guidelines in Claude Code. The safety rules still run on the server,
  but only the client can decide to show the verified answer rather than its own words.

## Measured results

The fixed pipeline was benchmarked on the 45-case set (`evals/reports/comparison_summary.md`,
runs `3bc4170777d5` and `78ce61abbf4f`):

| | gpt-oss-120b on Groq | Claude Sonnet 5.6 (effort low) |
| :--- | ---: | ---: |
| Median latency | 1.3 s | 6.4 s |
| Cost per 1,000 questions | $1.06 | $17.86 |

**Placeholder until the Phase 6 benchmark.** The fixed pipeline versus bounded agent comparison
on the 20-case multi-condition set will be filled in here from
`evals/reports/agent_comparison_report.json`: multi-condition fact coverage, faithfulness,
refusal accuracy, tool recall, average steps, self-correction recovery, cache read ratio,
latency and cost per 1,000 questions.

One live agent run so far, not a benchmark: a 10-month-old with diarrhoea and fast breathing,
on Claude Sonnet 5.6 at effort low, took 2 turns and 5 tool calls (one search per condition),
passed verification with 7 citations and no correction, took 13.4 s and cost $0.039.
