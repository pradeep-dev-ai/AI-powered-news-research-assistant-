# RockyBot: News Research Tool 📈

A Streamlit-based AI research assistant that lets you paste up to **3 news article URLs**, processes them into a searchable vector store, and answers any question you ask — with source citations.

Built with **LangChain 0.3.x / 1.x**, **OpenAI GPT-3.5-Turbo**, **FAISS**, and **pure LCEL** (LangChain Expression Language).

---

## Features

- Paste 1–3 news article URLs and process them in one click
- Automatically loads, splits, and embeds article content using OpenAI Embeddings
- Stores embeddings locally using FAISS (no database required)
- Answers questions using GPT-3.5-Turbo with retrieved context
- Displays source URLs alongside every answer
- Expandable debug panel shows the exact chunks retrieved for each answer
- Built entirely on `langchain_core` LCEL primitives — no deprecated `langchain.chains` imports

---

## Project Structure

```
rockybot/
├── rockybot_app.py        # Main Streamlit application
├── requirements.txt       # Python dependencies
├── Dockerfile             # Docker container definition
├── .env                   # Your OpenAI API key (not committed to git)
├── .dockerignore          # Files excluded from Docker build
├── .gitignore             # Files excluded from git
└── faiss_store_openai/    # Auto-created after first URL processing
    ├── index.faiss
    └── index.pkl
```

---

## How It Works

```
URLs
 │
 ▼
UnstructuredURLLoader        ← fetches and parses raw HTML
 │
 ▼
RecursiveCharacterTextSplitter  ← splits into 1000-char overlapping chunks
 │
 ▼
OpenAIEmbeddings             ← converts each chunk to a vector
 │
 ▼
FAISS.save_local()           ← persists the vector index to disk
 │
 ▼  (on question)
FAISS.load_local()           ← reloads the index
 │
 ▼
Retriever (top-3 similarity) ← finds the most relevant chunks
 │
 ▼
ChatPromptTemplate           ← injects chunks + question into prompt
 │
 ▼
ChatOpenAI (gpt-3.5-turbo)   ← generates the answer
 │
 ▼
StrOutputParser              ← returns plain answer string + source metadata
```

---

## Quickstart (Local)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rockybot.git
cd rockybot
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your OpenAI API key

Create a `.env` file in the project root:

```bash
echo "OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx" > .env
```

Or create it manually:

```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
```

### 5. Run the app

```bash
streamlit run rockybot_app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## Quickstart (Docker)

### 1. Build the image

```bash
docker build -t rockybot .
```

### 2. Run the container

```bash
docker run -p 8501:8501 --env-file .env rockybot
```

The app is available at **http://localhost:8501**.

> **Note:** The FAISS vector store is written inside the container and is lost when the container stops. To persist it across runs, mount a local volume:
>
> ```bash
> docker run -p 8501:8501 --env-file .env \
>   -v $(pwd)/faiss_store_openai:/app/faiss_store_openai \
>   rockybot
> ```

---

## Environment Variables

| Variable         | Required | Description                        |
|------------------|----------|------------------------------------|
| `OPENAI_API_KEY` | Yes      | Your OpenAI API key (`sk-...`)     |

---

## Dependencies

| Package                    | Purpose                                           |
|----------------------------|---------------------------------------------------|
| `langchain`                | Core LangChain framework                          |
| `langchain-core`           | LCEL primitives (Runnable, Prompt, Parser)        |
| `langchain-openai`         | ChatOpenAI + OpenAIEmbeddings                     |
| `langchain-community`      | UnstructuredURLLoader, FAISS vector store         |
| `langchain-text-splitters` | RecursiveCharacterTextSplitter                    |
| `openai`                   | Underlying OpenAI Python SDK                      |
| `tiktoken`                 | Tokenizer used by OpenAIEmbeddings                |
| `faiss-cpu`                | Local vector similarity search                    |
| `unstructured`             | HTML parsing for UnstructuredURLLoader            |
| `streamlit`                | Web UI framework                                  |
| `python-dotenv`            | Loads `OPENAI_API_KEY` from `.env`                |

---

## Usage Guide

1. **Open the app** at `http://localhost:8501`
2. **Paste URLs** — enter 1 to 3 news article URLs in the left sidebar
3. **Click "Process URLs"** — the app loads each article, splits the text, generates embeddings, and saves the FAISS index locally
4. **Ask a question** — type any question in the main input box and press Enter
5. **View the answer** — the answer appears along with the source URLs and an optional panel showing the exact retrieved text chunks

---

## Notes

- The FAISS index is saved to `faiss_store_openai/` in the working directory after the first "Process URLs" run. Subsequent questions reuse this index without re-processing.
- To index new URLs, click "Process URLs" again — this overwrites the existing index.
- `faiss-gpu` can be substituted for `faiss-cpu` in `requirements.txt` if you have an NVIDIA GPU for faster similarity search on large indexes.
- This app uses `gpt-3.5-turbo`. To switch models, change the `model` parameter in `get_llm()`.

---

## .gitignore

Add the following to avoid committing secrets and generated files:

```
.env
faiss_store_openai/
venv/
__pycache__/
*.pyc
.DS_Store
```

---

## License

MIT
