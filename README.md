# Market Summary Agent

A LangGraph agent that explains a ticker's latest price move in a few sentences, and checks its own text before showing it. Prices and headlines come from Yahoo Finance.

Language models are good at writing a market note and unreliable with the numbers in it. They also tend to offer a reason for a move when there isn't one. This project deals with both:

- **The model never calculates.** Python works out every figure first, such as the daily change and how it compares with a typical day.
- **Every draft is checked by code.** A draft is rejected if it contains a number that isn't in the facts, gets a direction wrong, or gives a reason without citing a headline that was actually retrieved.
- **"No clear reason" is a valid answer.** The report says so when the headlines don't fit the move.

## How it works

```mermaid
flowchart LR
    prices[Load prices and<br>calculate facts] --> research{Research}
    research -- calls tools --> tools[Headlines<br>Compare with another symbol]
    tools --> research
    research -- done --> write[Write draft]
    write --> check{Check}
    check -- passes --> report[Report]
    check -- problems, first draft --> write
    check -- problems, second draft --> template[Plain report<br>from the facts]
    template --> report
```

The model decides what to research. It can compare the move with an index, a sector fund or a competitor, read the headlines, or skip both on a quiet day. It gets at most three rounds of research and two drafts, so cost and run time are bounded. If both drafts fail or the model can't be reached, the reader gets a plain report filled in from the facts.

## Run it

You need Python 3.11 or later.

```bash
pip install -r requirements.txt
python main.py AAPL --no-llm    # facts only, no API key needed

cp .env.example .env            # then add your OpenAI key
python main.py AAPL
python main.py EURUSD --json    # structured output, including any rejected drafts
```

Real output of the first command, run on December 23, 2026 before the market opened:

```text
AAPL, session of 2026-12-22

AAPL fell 0.14% to 341.54. That is 0.1 times its typical daily move over the previous 20 days. Volume was 0.7 times its average.

Facts
  last price: 341.54
  previous close: 342.01
  change: -0.4700
  daily change: -0.14%
  5-day change: +4.23%
  typical daily move over 20 days: 1.16%
  move as a multiple of typical: 0.1
  volume: 32,482,204
  average volume over 20 days: 47,380,085
  volume as a multiple of average: 0.7

Note: No language model was used. This text was filled in from the facts above.
```

## Design choices

**Checks are code, not a second model.** The same draft always gets the same verdict, and each rejection has a specific reason that goes back to the writer. Numbers are compared at the precision written, so 1.8% matches 1.82% but 1.83% does not.

**Moves are judged against the ticker's own history.** A 2% day means something different for a utility than for a small biotech. The report compares each move with the average size of the previous 20 daily moves, leaving out the day being explained.

**Only news from the right days counts.** Headlines published after the session's day are dropped, since they can't have caused the move.

**Unfinished sessions are marked.** While the market is open, the report says so and leaves out volume, because a partial day can't be compared with full ones.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run the full graph with a scripted model and invented prices, so they need no network or API key. They cover revision after a rejected draft, the fallback when every draft fails, model outages, tool errors and the research limit.

## Limitations

- The checks confirm that a cited headline exists and that numbers match. They can't tell whether the headline really caused the move, or whether a correct number was attached to the wrong name.
- How often the model's first draft fails the checks has not been measured yet. `--json` lists rejected drafts, which is the starting point for that evaluation.
- Yahoo Finance is an unofficial data source, reached through [yfinance](https://github.com/ranaroussi/yfinance), and can be delayed or rate limited.

This is a portfolio project, not investment advice.
