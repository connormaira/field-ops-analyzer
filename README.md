# field-ops-analyzer

Finds which sites miss scheduled jobs for reasons they can control, and refuses to publish numbers it can't trust.

**[Watch the 90-second demo](https://www.loom.com/share/94733a5ee87c4f488863e7fd4037963f)**

Rank sites by revenue lost to missed jobs and you mostly rank them by size. This tool asks a different question: **what share of a site's lost revenue comes from causes it controls**, and how does that compare with the whole company?

| Site | Missed jobs | Lost revenue | Controllable | vs company |
|---|---:|---:|---:|---:|
| BIR ⚑ | 58 | $114,958 | 73.6% | 2.10× |
| FIR | 65 | $125,747 | 31.8% | 0.91× |
| ELM | 121 | $245,220 | 33.9% | 0.97× |

BIR ranks seventh of nine sites by dollars and worst by mix. A dollar ranking hides it. See the [full sample report](sample_output/report.md).

## Bad data is blocked, not averaged in

The sample data has five planted defects:

| Defect | Risk | Handling |
|---|---|---|
| A sheet name changes mid-year | Later months load as empty | Names are matched loosely |
| A site is renamed (`OAK` to `OKW`) | One site splits into two | Both names map to one site |
| Hours are corrupt (standard > actual) | Labor efficiency reads above 100% | That labor figure is suppressed |
| A month is missing | Totals are short | A warning appears in the report |
| Two sites open mid-year | Small samples look alarming | Sites under 20 missed jobs are never flagged |

Suppression is narrow: a corrupt labor figure is withheld, while revenue from the same month is still used.

Files are checked as they load:

- A row with a blank or invalid value is left out and named in the report's warnings.
- Columns are found by header name, so a reordered sheet still loads correctly.
- Two workbooks for the same month stop the run, because using both would count the month twice.

## The AI layer and its five gates

A Claude agent can answer questions using six read-only tools. Plain code, not another model, decides what gets through.

| Gate | Blocks |
|---|---|
| G1 Schema | Unknown tools, wrong or extra arguments, and any dataset other than the one asked about |
| G2 Floors | Attempts to lower the minimum sample size or use an out-of-range threshold |
| G3 Suppression | A suppressed labor figure leaving a tool as a number |
| G4 Grounding | Figures in the model's prose, and citations of facts no tool returned |
| G5 Limits | Too many tool calls; also a kill switch |

**How G4 works:** the model writes a summary without figures and lists the facts to show. Code looks each one up and prints it beside its own site and metric. The model can't invent a printed number or move one to the wrong site. If its answer is rejected twice, you get the standard report instead. `--narrate` uses the same check and drops the narrative on the first rejection.

**What G4 doesn't catch:** a wrong claim made only in words, such as naming the wrong site as worst.

The MCP server exposes the same six tools with G1, G2, G3 and G5, and lets the client pick the dataset. G4 doesn't apply there, because the connected client writes the final answer.

**Tested live:** on December 28, 2026, both live API tests passed in one run on Claude Opus 5.5. In each, G4 rejected the model's first answer and accepted its corrected one. Two questions show that the loop works. They don't measure accuracy.

## Run it

Needs Python 3.12.

```bash
pip install -r requirements.txt
python -m src.cli generate
python -m src.cli analyze -o out/report.md
python -m pytest -q
```

These need `ANTHROPIC_API_KEY` and cost money:

```bash
python -m src.cli analyze --narrate
python -m src.agent "Which site has the worst controllable mix?"
```

MCP server over stdio:

```bash
python -m src.agent.mcp_server
```

With Docker:

```bash
docker build -t field-ops-analyzer .
docker run --rm field-ops-analyzer                                   # sample report
docker run --rm field-ops-analyzer python -m pytest -q               # tests
docker run --rm -i field-ops-analyzer python -m src.agent.mcp_server # MCP server
```

`analyze --strict` exits non-zero when a blocking data issue is found, for use in CI.

## Layout

```
src/                 load, validate, analyze and report; no AI
src/narrate.py       optional AI summary
src/agent/           tools, gates, agent loop, MCP server
evals/cases.jsonl    scripted agent cases, run by the test suite
tests/               offline tests; live API tests are skipped by default
```

## Data

All data here is synthetic, produced by `src/generate_sample_data.py` from a seeded random generator. Site codes are tree names, and volumes and prices are invented round numbers.

## License

[MIT](LICENSE)

Built by **Connor Maira** · [LinkedIn](https://www.linkedin.com/in/connor-maira-471858201/)
