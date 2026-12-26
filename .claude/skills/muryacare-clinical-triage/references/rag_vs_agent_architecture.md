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

The two modes were then compared on the 20-case set (`evals/datasets/agentic_eval_v1.jsonl`,
run `b55eb1170aff`, `evals/reports/agent_comparison_summary.md`). Both used Claude Sonnet 5.6 at
effort low, so only the architecture differs. The judge was gpt-oss-120b, and Claude Opus 5.6
re-judged the 16 answers from the 8 cases where the modes differ.

| | Fixed pipeline | Bounded agent |
| :--- | ---: | ---: |
| Safety gates (citation validity; agent emergency recall) | 100% | 100%, 100% |
| Emergencies labelled EMERGENCY | 3 of 6 | 6 of 6 |
| Expected facts covered, all / multi-condition | 82% / 75% | 100% / 100% |
| Faithfulness, gpt-oss judge (15 judged answers) | 4.13 | 4.93 |
| Faithfulness, Opus re-judge (the 8 cases that differ) | 4.75 | 4.88 |
| Refusal accuracy | 100% | 100% |
| Latency p50 / p95 | 7.0 s / 14.0 s | 8.8 s / 18.6 s |
| Cost per 1,000 questions | $17.08 | $23.89 |

Agent behaviour: expected tool recall 98%, danger signs screened first in every case, 2.3 turns
and 4.2 tool calls on average, no loop ran out of turns, calls or time, every loop ended with a
verified submission, self-correction ran twice and both recovered, 71% of input tokens were
cache reads.

How to read it:

- **Every emergency was referred in both modes.** The pipeline's three misses (agent_003,
  agent_008, agent_020) set `escalation_required` but labelled the triage URGENT_FOLLOWUP. Each
  was an emergency only because of a measurement (a red MUAC reading, a cold young infant). The
  agent's threshold tool reads those measurements with fixed cutoffs, so the gap is in the label,
  not in whether the patient is sent on.
- **The agent covers more facts because it searches once per condition.** The pipeline lost
  facts when its one draft carried a statement the verifier removed: zinc in agent_001, and the
  whole summary in agent_011, where the question's "breathing too fast like fifty five a minute"
  was not read as a breathing rate (fixed since this run). The agent's self-correction rebuilt
  agent_011.
- **Most of the faithfulness gap comes from the judge.** On agent_011 and agent_013, gpt-oss's
  reasons were wrong: it said the answer claimed chest indrawing was present, which it did not,
  and called a danger-sign check unsupported when the passage gives it. Opus scored both
  pipeline answers 5. Its score matched gpt-oss on only 50% of the re-judged answers. Treat the
  facts and emergency labels as the measured gain, and faithfulness as about equal.
- **The agent costs more and stops later.** It is 40% dearer and about 1.8 s slower at the
  median. On out-of-scope questions it takes 5 to 6 s to refuse, while the pipeline refuses in
  milliseconds on retrieval confidence. The slowest case, agent_019 in Hausa, took 33 s and
  $0.076, over the 25 s public time limit. Where one search covers both conditions (agent_002,
  agent_005 on this 26-passage corpus), the two modes give the same answer.

This is one run of 20 invented cases, not a clinical evaluation.

Using the MCP server and this Skill from Claude Code (`claude -p`, Claude Sonnet 5.6, only the
MuryaCare tools allowed), a multi-condition question ran screen, thresholds, one search per
condition and verify, and ended EMERGENCY with 6 verified citations. It also added an amoxicillin
note in its own words, labelled as its own. An out-of-scope question at first skipped the screen
and added advice. After the server instructions were made explicit (screen first every time,
show only verified guidance, refuse with nothing added), it screened, searched, verified the
refusal and added nothing, with and without the Skill invoked by name. Claude followed the
server instructions more than the Skill, which it did not load unless asked.
