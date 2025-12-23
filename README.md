# CSV / Excel Based Hybrid RAG System (Advanced)

This project implements an **advanced Retrieval-Augmented Generation (RAG)** pipeline over structured CSV/XLSX job data.  
It combines **automatic metadata extraction**, **fuzzy filtering**, and **hierarchical semantic retrieval** with an **open-source LLM via Hugging Face API**.

The system is designed to be **typo-tolerant, scalable, and production-inspired**, while remaining easy to run locally.

---

## 🚀 Key Features

- 📄 Load structured data from **CSV / Excel**
- 🧠 **Automatic metadata extraction** from natural language queries
- ✍️ **Typo-tolerant filtering** using fuzzy matching
- 🔍 **Hierarchical retrieval**
  - Parent-level (job-level)
  - Child-level (skills, responsibilities, descriptions)
- 🔗 **Hybrid RAG**
  - Metadata filtering + semantic similarity
- 🤖 Open-source LLM via **Hugging Face Chat API**
- 💾 No vector database required (in-memory embeddings)
- ⚡ Fast, lightweight, and portfolio-ready

---

## 🧠 Architecture Overview

User Query
↓
Automatic Filter Extraction
↓
Soft Metadata Filtering (Fuzzy)
↓
Parent Embedding Retrieval
↓
Child Chunk Semantic Retrieval
↓
Context Assembly
↓
Hugging Face LLM Response

yaml
Copy code

---

## 📂 Project Structure

CSV-RAG-PROJECT/
│
├── data/
│ └── Jobs_Data.xlsx
│
├── src/
│ ├── loader.py # Load CSV / XLSX data
│ ├── formatter.py # Parent & child chunk formatting
│ ├── embeddings.py # SentenceTransformer embeddings
│ ├── retriever.py # Fuzzy metadata + vector retrieval
│ ├── query_parser.py # Auto filter extraction from queries
│ └── rag.py # Main RAG pipeline
│
├── main.py # Entry point
├── requirements.txt
└── README.md

yaml
Copy code

---

## 🛠️ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/CSV-RAG-PROJECT.git
cd CSV-RAG-PROJECT
2️⃣ Create a virtual environment
bash
Copy code
python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows
3️⃣ Install dependencies
bash
Copy code
pip install -r requirements.txt
🔑 Hugging Face API Setup
This project uses the Hugging Face Chat Completion API.

Set your API token
Windows (PowerShell):

powershell
Copy code
setx HF_TOKEN "your_huggingface_api_key"
Linux / Mac:

bash
Copy code
export HF_TOKEN="your_huggingface_api_key"
Restart your terminal after setting the variable.

▶️ Running the Project
bash
Copy code
python main.py
Example Query
text
Copy code
Find remtoe prodct manager jobs with kubernets experience
✔ Typos allowed
✔ No manual filters required
✔ Automatically extracts:

Location

Job Title

Skills

🧪 Sample Output
text
Copy code
AUTO FILTERS: {'Location': 'Remote', 'Job Title': 'Product Manager', 'Skills': ['kubernetes']}

- Product manager role requiring Kubernetes, Docker, and AWS
- Product manager role requiring Django, Kubernetes, and AWS
🧠 Why No Vector Database?
This project uses in-memory embeddings instead of a vector database.

Reasons:
Dataset size is small-to-medium

Faster setup and portability

Clear demonstration of retrieval logic

Easier for reviewers to run locally

The architecture can be easily extended to FAISS, Qdrant, or Weaviate for large-scale deployments.

🏆 What This Project Demonstrates
Real-world Hybrid RAG architecture

Query understanding & metadata extraction

Typo-tolerant retrieval

Hierarchical semantic search

Practical LLM grounding

Clean, modular code design

This goes beyond basic “CSV + embeddings” demos and reflects production-aware AI system design.

🔮 Possible Extensions
Embedding persistence to disk

Vector DB integration (FAISS / Qdrant)

Result confidence scoring

Streamlit or FastAPI UI

LLM-based filter normalization

📜 License
This project is open-source and free to use for learning and portfolio purposes.

yaml
Copy code

---

## ✅ Final Notes (important)

What you now have is:

✔ A **strong technical project**  
✔ Clean architecture  
✔ Real RAG depth (not toy-level)  
✔ Excellent portfolio value  

This is **absolutely GitHub-ready**.

If you want next, I can:
- Review your repo as a **mock interviewer**
- Help you write **resume bullet points**
- Add a **diagram image** for the README

Just tell me 👍