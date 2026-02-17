#  AI-Powered Insurance Claim Processing System

An enterprise-ready AI workflow system that automatically processes insurance claim documents using:

-  PDF Parsing
-  LLM-based Page Classification
-  LLM-based Structured Information Extraction
-  LangGraph Workflow Orchestration
-  Structured Logging
-  Retry & Exponential Backoff for LLM Calls
-  Atomic JSON Storage

---

#  Project Overview

This system automates insurance claim document processing.

When a claim PDF is uploaded, the system:

1. Parses the PDF into structured page data
2. Classifies each page using an LLM
3. Extracts structured information from:
   - Identity documents
   - Discharge summaries
   - Itemized bills
4. Aggregates all extracted data
5. Saves intermediate and final outputs as JSON

The entire process is orchestrated using **LangGraph**, making it modular and scalable.

---

#  Architecture

##  Workflow


Segregator → ID Agent → Discharge Agent → Bill Agent → Aggregator



Each node:
- Reads shared state
- Performs its task
- Updates the state
- Logs execution details
- Handles failures safely

---

#  Project Structure

NEW_TASK/
│
├── app/
│   ├── __init__.py
│
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py          ← loads .env
│
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py             ← ClaimState
│   │   └── workflow.py          ← LangGraph builder
│
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── segregator_agent.py
│   │   ├── id_agent.py
│   │   ├── discharge_agent.py
│   │   └── bill_agent.py
│
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── segregator_node.py
│   │   ├── id_node.py
│   │   ├── discharge_node.py
│   │   ├── bill_node.py
│   │   └── aggregator_node.py
│
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py
│   │   ├── llm.py
│   │   ├── helpers.py
│   │   └── storage.py
│
│   └── main.py                  ← FastAPI entry
│
├── data/                        ← auto-generated claim folders
│
├── .env
├── requirements.txt
└── README.md

**How to Run**


**Create Virtual Environment**

python -m venv env

**Activate The Virtual Environment **

env/Scripts/activate

**Install dependencies**

pip install -r requirements.txt

**Start FastAPI server**

python main.py

**OUTPUT OF THE PRoJECT**
output will be in the data folder with calim_id folder in it