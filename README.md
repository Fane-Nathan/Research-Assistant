# Research Assistant

Ask questions about research papers and get answers built from the papers' abstracts, or from web pages you choose. It searches by keyword and by meaning, combines the two rankings, and gives the best passages to a language model.

- **Demo:** [research-assistant-docs.streamlit.app](https://research-assistant-docs.streamlit.app/). It goes to sleep when nobody uses it, so press the button to wake it.
- **Docs:** [cag-portfolio.vercel.app/docs](https://cag-portfolio.vercel.app/docs/)

## How it works

1. **Collect:** papers come from arXiv (title and abstract), web pages and PDFs from their addresses.
2. **Split and index:** the text is cut into five-sentence chunks, each embedded with Gemini and added to a BM25 keyword index.
3. **Search:** a question runs through both indexes, and reciprocal rank fusion merges the two lists.
4. **Answer:** the top chunks go to Gemini. If every Gemini model fails, Groq is tried.

## Set up

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Fane-Nathan/Research-Assistant.git
cd Research-Assistant
pip install -r requirements.txt
cp .env.example .env   # then put your key in it
```

## Use it

As a web app:

```bash
streamlit run app.py
```

Or from the command line:

```bash
# Add papers and pages to the knowledge base
python scripts/cli.py fetch --arxiv-query "retrieval augmented generation" --num-arxiv 10
python scripts/cli.py fetch --web_urls https://example.com/article

# Ask a question
python scripts/cli.py recommend "How does reranking help retrieval?"
```

Add `--general` to let the model use its own knowledge beside the passages, and `--concise` for a shorter answer.

## Limits

- Answers rest on abstracts, not on the full text of a paper.
- It reads only the web pages you name, and follows no links.

## Tests

```bash
pip install pytest
pytest
```

The tests need no API key and no internet.

## Licence

MIT, see [LICENSE](LICENSE).
