
import os
import time
import streamlit as st
from dotenv import load_dotenv


# ── LangChain imports ────────────────────────────────────────────────────────
# All imports come from langchain_* sub-packages only.
# langchain.chains and langchain.chains.combine_documents are NOT imported
# because they cannot be resolved in strict environments (pyright / pylance).
# The chain is built entirely with langchain_core LCEL primitives instead.
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

# ── Load .env (reads OPENAI_API_KEY) ─────────────────────────────────────────
load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────
FAISS_STORE_PATH = "faiss_store_openai"   # folder written by FAISS.save_local()
NUM_URLS = 3


# ── Cached singletons ─────────────────────────────────────────────────────────
# @st.cache_resource ensures these expensive objects are created only once
# and reused across all Streamlit reruns (every button click / key press).

@st.cache_resource
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings()


@st.cache_resource
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.9,
        max_tokens=500,
    )


# ── Helper ────────────────────────────────────────────────────────────────────
def format_docs(docs: list) -> str:
    """
    Joins retrieved Document chunks into one string so it can be
    injected into the prompt as the {context} variable.
    """
    return "\n\n".join(doc.page_content for doc in docs)


# ── LCEL chain ────────────────────────────────────────────────────────────────
def build_chain(retriever):
    """
    Pure LCEL retrieval-augmented QA chain.

    Input : question string
    Output: {"answer": str, "context": list[Document]}

    Pipeline
    ────────
    question (str)
        │
        ├─► retriever          ──► list[Document]  "context"     (for sources)
        ├─► retriever|format   ──► str             "context_str" (for prompt)
        └─► passthrough        ──► str             "question"    (unchanged)
        │
        ▼
    step2:
        ├─► prompt | llm | parser  ──► str   "answer"
        └─► passthrough context    ──► list  "context"
    """
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are RockyBot, a professional news research assistant.\n"
            "Use ONLY the retrieved news context below to answer the question "
            "accurately and concisely.\n"
            "If the context does not contain enough information, say so.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ])

    llm = get_llm()

    # Step 1 — retrieve once, branch into three parallel outputs
    step1 = RunnableParallel(
        context=retriever,
        context_str=retriever | format_docs,
        question=RunnablePassthrough(),
    )

    # Step 2 — generate answer + carry raw docs forward
    answer_chain = (
        (lambda x: {"context": x["context_str"], "question": x["question"]})
        | prompt
        | llm
        | StrOutputParser()
    )

    step2 = RunnableParallel(
        answer=answer_chain,
        context=lambda x: x["context"],
    )

    return step1 | step2


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RockyBot – News Research Tool",
    page_icon="📈",
    layout="centered",
)

st.title("RockyBot: News Research Tool 📈")
st.caption("Paste up to 3 news article URLs, process them, then ask questions.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("News Article URLs")

urls = []
for i in range(NUM_URLS):
    url = st.sidebar.text_input(
        f"URL {i + 1}",
        placeholder="https://example.com/article",
        key=f"url_{i}",
    )
    urls.append(url)

process_url_clicked = st.sidebar.button("🔄 Process URLs", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How to use:**\n"
    "1. Paste 1–3 news article URLs above.\n"
    "2. Click **Process URLs**.\n"
    "3. Ask a question in the main area.\n"
)

main_placeholder = st.empty()


# ── Step 1 : Load → Split → Embed → Save ─────────────────────────────────────
if process_url_clicked:
    valid_urls = [u.strip() for u in urls if u.strip()]

    if not valid_urls:
        st.sidebar.error("Please enter at least one URL.")
        st.stop()

    with st.status("Processing URLs…", expanded=True) as status:

        # 1a. Load articles
        st.write("📥 Loading articles…")
        loader = UnstructuredURLLoader(urls=valid_urls)
        data = loader.load()
        st.write(f"   Loaded {len(data)} document(s).")

        # 1b. Split into overlapping chunks
        st.write("✂️  Splitting into chunks…")
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ".", ","],
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        docs = splitter.split_documents(data)
        st.write(f"   {len(docs)} chunk(s) created.")

        # 1c. Embed and build FAISS index
        st.write("🧠 Embedding chunks…")
        embeddings = get_embeddings()
        vectorstore = FAISS.from_documents(docs, embeddings)
        time.sleep(1)

        # 1d. Save to disk (FAISS native — NOT pickle)
        #     pickle() raises TypeError on FAISS objects (C++ thread locks).
        st.write("💾 Saving vector store…")
        vectorstore.save_local(FAISS_STORE_PATH)

        status.update(label="✅ Ready! Ask your question below.", state="complete")


# ── Step 2 : Question → Retrieve → Answer ────────────────────────────────────
query = main_placeholder.text_input(
    "Question:",
    placeholder="e.g. What are the key takeaways from these articles?",
)

if query:
    if not os.path.exists(FAISS_STORE_PATH):
        st.error("No vector store found. Please process URLs first.")
        st.stop()

    with st.spinner("Thinking…"):

        # 2a. Reload index
        embeddings = get_embeddings()
        vectorstore = FAISS.load_local(
            FAISS_STORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True,   # required by LangChain 0.1+
        )

        # 2b. Retriever — top 3 most similar chunks
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3},
        )

        # 2c. Run chain
        chain = build_chain(retriever)
        result = chain.invoke(query)
        # result = {
        #   "answer":  "...",
        #   "context": [Document, ...]
        # }

    # 2d. Answer
    st.header("Answer")
    st.write(result["answer"])

    # 2e. Sources — deduplicated from Document.metadata["source"]
    context_docs = result.get("context", [])
    sources = list({
        doc.metadata.get("source", "")
        for doc in context_docs
        if doc.metadata.get("source", "").strip()
    })

    if sources:
        st.subheader("Sources:")
        for source in sources:
            st.write(source)

    # 2f. Debug expander — see exactly what was retrieved
    if context_docs:
        with st.expander("📄 View retrieved context chunks"):
            for i, doc in enumerate(context_docs, 1):
                src = doc.metadata.get("source", "unknown")
                st.markdown(f"**Chunk {i}** — `{src}`")
                preview = doc.page_content[:500]
                if len(doc.page_content) > 500:
                    preview += "…"
                st.text(preview)
                st.divider()
