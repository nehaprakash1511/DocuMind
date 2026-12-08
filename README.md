# DocuMind — Enterprise Document Intelligence Assistant



**An intelligent, privacy-focused document question-answering system powered by Retrieval-Augmented Generation (RAG)-style retrieval.**



DocuMind helps users search and understand information across uploaded PDF and Word documents using natural-language questions. It combines semantic search and keyword-based retrieval to identify relevant evidence and generate concise, source-grounded answers.



## Key Features



\- **Multi-document support:** Upload and process multiple PDF and DOCX files.

\- **Semantic search:** Uses Sentence Transformers to understand the meaning of questions and document content.

\- **Hybrid retrieval:** Combines semantic similarity with BM25 keyword search.

\- **Evidence-based answers:** Extracts relevant information from retrieved document content.

\- **Source references:** Displays document names and PDF page numbers or DOCX paragraph/table locations.

\- **Unsupported-question handling:** Refuses to answer when sufficient supporting evidence cannot be found.

\- **Conversational interaction:** Maintains conversation context during a session.

\- **Local processing:** Uses locally executed retrieval and answer-processing components without requiring a hosted LLM API.

\- **System monitoring:** Provides resource and application insights.



## Technology Stack



| Component | Technology |

|---|---|

| Frontend | Streamlit |

| Programming Language | Python |

| PDF Processing | PyMuPDF |

| Word Document Processing | python-docx |

| Embeddings | Sentence Transformers |

| Embedding Model | all-MiniLM-L6-v2 |

| Semantic Retrieval | Scikit-learn |

| Keyword Retrieval | BM25 |

| Similarity Measurement | Cosine Similarity |

| Data Processing | NumPy, Pandas |

| Visualization | Plotly |

| System Monitoring | psutil |



## System Architecture



1\. **Document Ingestion:** Extracts text and document metadata from PDF and DOCX files.

2\. **Preprocessing:** Divides extracted content into manageable text chunks with overlapping context.

3\. **Embedding Generation:** Converts document chunks and user questions into vector representations.

4\. **Hybrid Retrieval:** Combines semantic similarity and BM25 keyword matching to identify relevant evidence.

5\. **Answer Generation:** Selects relevant evidence sentences and produces concise, grounded responses.

6\. **Citation and Validation:** Displays source references and refuses unsupported questions.

7\. **User Interface:** Presents the document workspace, question-answering interface and supporting insights through Streamlit.



## Project Structure



```text

DocuMind/

│

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

│

├── src/

│   ├── ingestion/

│   │   └── document_loader.py

│   ├── preprocessing/

│   │   └── chunker.py

│   ├── retrieval/

│   │   ├── embedding_engine.py

│   │   └── hybrid_search.py

│   └── generation/

│       ├── answer_engine.py

│       └── conversation_memory.py

│

├── DocuMind_Sample_Benefits.docx

├── create_sample_docx.py

├── test_answer.py

├── test_docx_ingestion.py

└── test_refusal.py

```



## Installation and Setup



### 1. Clone the repository



```bash

git clone https://github.com/nehaprakash1511/DocuMind.git

cd DocuMind

```



### 2. Create a virtual environment



```bash

python -m venv .venv

```



### 3. Activate the environment



**Windows PowerShell:**



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



### 4. Install dependencies



```bash

python -m pip install -r requirements.txt

```



### 5. Run the application



```bash

python -m streamlit run app.py

```



The application will open in your browser at the local Streamlit address.



**Note:** The Sentence Transformer model may need to be downloaded the first time it is used. Subsequent runs can use the locally cached model.



## Testing



The project includes test scripts for important functionality:



```bash

python test_docx_ingestion.py

python test_answer.py

python test_refusal.py

```



Tested scenarios include:



\- PDF document question answering.

\- DOCX document ingestion and question answering.

\- Retrieval of relevant document information.

\- Source reference generation.

\- Refusal of questions unsupported by uploaded documents.



## Privacy and Limitations



DocuMind performs document extraction, retrieval and evidence-based answer processing locally. It does not currently integrate a hosted generative LLM API.



The answer engine uses evidence extraction rather than free-form LLM generation. This helps keep responses grounded in retrieved document content, but users should still verify important information against the original documents.



The application currently supports PDF and DOCX documents. Uploaded document processing and indexing are performed within the local application environment.



## Future Enhancements



\- Optional local or hosted LLM integration.

\- FAISS-based vector indexing where supported.

\- Advanced reranking and retrieval evaluation.

\- Scalable document processing.

\- Docker-based deployment.

\- Enterprise authentication and access controls.



## Project Information



**Project:** DocuMind — Enterprise Retrieval-Augmented Document Intelligence Assistant



**Category:** Artificial Intelligence | Natural Language Processing | Information Retrieval



**Interface:** Streamlit



**Repository:** https://github.com/nehaprakash1511/DocuMind



\---



*Built as part of an AI project portfolio.*




