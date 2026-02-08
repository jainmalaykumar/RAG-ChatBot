# rag_engine.py
# ============================================================
# High-Performance RAG Engine
# - LangChain v1 Compatible
# - Supports TXT + PDF
# - YAML configurable
# - 4-bit Quantization optimization
# ============================================================

import os
import torch

# HF Model
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline
)

# LangChain components
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Modern chain tools
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)


# ============================================================
# RAG CHATBOT
# ============================================================

class RAGChatbot:

    # ---------------------------------------------------------
    def __init__(self, cfg):
        self.cfg = cfg

        print("\n⚙️ Initializing High-Performance RAG System")

        self.source_dir = self._resolve_source_path()
        self.vector_db = self._build_vector_db()
        self.llm = self._load_llm()
        self.chain = self._build_chain()

    # ---------------------------------------------------------
    # Resolve path robustly
    # ---------------------------------------------------------
    def _resolve_source_path(self):
        base = os.path.dirname(os.path.abspath(__file__))
        src = os.path.join(base, self.cfg["data"]["source_dir"])

        if not os.path.exists(src):
            raise FileNotFoundError(f"Source folder not found:\n{src}")

        print(f"📂 Using documents from: {src}")
        return src

    # ---------------------------------------------------------
    # Load TXT + PDF documents
    # ---------------------------------------------------------
    def _load_documents(self):

        docs = []

        # TXT files
        txt_loader = DirectoryLoader(
            self.source_dir,
            glob="**/*.txt",
            loader_cls=TextLoader
        )
        docs.extend(txt_loader.load())

        # PDF files
        for root, _, files in os.walk(self.source_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    path = os.path.join(root, f)
                    docs.extend(PyPDFLoader(path).load())

        if len(docs) == 0:
            raise ValueError(
                f"No supported documents found in {self.source_dir}\n"
                "Add .txt or .pdf files."
            )

        print(f"📄 Loaded {len(docs)} documents")
        return docs

    # ---------------------------------------------------------
    # Vector DB
    # ---------------------------------------------------------
    def _build_vector_db(self):

        persist_dir = self.cfg["retrieval"]["vector_db_path"]

        embeddings = HuggingFaceEmbeddings(
            model_name=self.cfg["retrieval"]["embeddings_model"]
        )

        # Load existing DB
        if os.path.exists(persist_dir) and os.listdir(persist_dir):
            print("📦 Loading existing Chroma DB...")
            return Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings
            )

        print("📚 Building Vector DB...")

        docs = self._load_documents()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg["retrieval"]["chunk_size"],
            chunk_overlap=self.cfg["retrieval"]["chunk_overlap"]
        )

        chunks = splitter.split_documents(docs)

        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir
        )

        vectordb.persist()
        print("✅ Vector DB ready")

        return vectordb

    # ---------------------------------------------------------
    # Load LLM with optional quantization
    # ---------------------------------------------------------
    def _load_llm(self):

        model_name = self.cfg["model"]["name"]
        quant = self.cfg["model"]["quantization"]["enabled"]

        print(f"🧠 Loading model: {model_name}")
        print(f"⚡ Quantization enabled: {quant}")

        quant_config = None

        if quant:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(
                    torch,
                    self.cfg["model"]["quantization"]["compute_dtype"]
                ),
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=quant_config
        )

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.cfg["model"]["max_tokens"],
            temperature=self.cfg["model"]["temperature"]
        )

        return HuggingFacePipeline(pipeline=pipe)

    # ---------------------------------------------------------
    # Build modern LCEL chain
    # ---------------------------------------------------------
    def _build_chain(self):

        retriever = self.vector_db.as_retriever(
            search_kwargs={"k": self.cfg["retrieval"]["k_docs"]}
        )

        prompt = PromptTemplate(
            template="""
Answer ONLY using the provided context.
If not found, say "I don't know".

Context:
{context}

Question:
{question}
""",
            input_variables=["context", "question"]
        )

        def format_docs(docs):
            return "\n\n".join(d.page_content for d in docs)

        chain = (
            RunnableParallel({
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
            | prompt
            | self.llm
            | StrOutputParser()
        )

        return chain

    # ---------------------------------------------------------
    # Ask interface
    # ---------------------------------------------------------
    def ask(self, question):
        return self.chain.invoke(question)
