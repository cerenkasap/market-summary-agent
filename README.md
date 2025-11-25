# Market Summary Agent

A tiny LangGraph project that generates a simple **daily market summary** for a given ticker.

From a business perspective, it mimics what a junior analyst might do:
1. Look up price move.
2. Scan a few headlines.
3. Summarize what happened today in natural language.

# Conceptual Flow

User → Fetch price & volume → Fetch headlines → Summarize move → Build final report

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env  # edit with your OpenAI key
python main.py AAPL
