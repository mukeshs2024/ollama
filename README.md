# Cricket AI Chatbot (Ollama RAG)

A local cricket question-answering app adapted from the original Ollama mini app. It retrieves the three most relevant facts using embeddings and cosine similarity, then sends them to Qwen as context.

## Setup (Windows PowerShell)

Install Ollama and Python if you haven't already. Open PowerShell in this extracted folder, then run:

```powershell
python -m pip install -r requirements.txt
ollama pull qwen3.5:2b
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest
python main.py
```

If Ollama is not running, start the Ollama desktop app or run `ollama serve` in a separate terminal. Already installed models can be reused; check them with `ollama list`.

## Example questions

- Who won the first IPL season?
- What is the difference between ODI and T20I?
- What is a yorker?
- How is batting strike rate calculated?
- Who captained India in the 2011 ODI World Cup?

Type `exit` to stop the chatbot.

## Notebook

Open `exp.ipynb` in VS Code or Jupyter using the Python environment where you installed the requirements. Run cells in order. The first cell installs the dependencies; the notebook uses the same models and dataset as `main.py`.

## Files

- `main.py`: interactive terminal chatbot.
- `exp.ipynb`: step-by-step RAG experiment.
- `cricket-facts.txt`: 152 original plain-text cricket facts, one fact per line.
- `requirements.txt`: Ollama Python client and notebook kernel.

The knowledge base includes rules, terminology, bowling and batting techniques, formats, statistics formulas, historical international cricket and selected IPL facts through 2025. It is not a live scores or comprehensive statistics database. The chatbot is instructed to say when context is insufficient, but generated answers may still be imperfect. The vector database is rebuilt each time the program starts.

Reference starting points for checking rules and historical data:
- MCC Laws of Cricket: https://www.lords.org/mcc/about-the-laws-of-cricket
- ICC formats: https://www.icc-cricket.com/about/cricket/game-formats/the-three-formats
- ICC playing conditions: https://www.icc-cricket.com/about/cricket/rules-and-regulations/playing-conditions
- IPL historical winners: https://indianexpress.com/article/sports/ipl/ipl-full-list-winners-rcb-vs-pbks-final-indian-premier-league-10045237/

The Python syntax, notebook schema and mocked retrieval/chat flow were checked; actual model inference requires Ollama on your computer.
