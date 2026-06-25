# CrediTrust Complaint Analysis Assistant (RAG System)

## Overview

Customer complaint data contains lots of valuable insights an organization can have. But when there are hundreds of thousands or even millions of complaints, manually reading and analyzing them becomes difficult.

This project builds an end-to-end **Retrieval-Augmented Generation (RAG) system** that enables stakeholders at the CrediTrust Financial org. to interact with large-scale customer complaint data using natural language. Instead of manually searching through complaint records, users can ask questions such as:

* Why are customers unhappy with credit cards?
* What fraud-related issues are customers reporting?
* What themes appear most frequently in savings account complaints?
* Why are customers dissatisfied with dispute resolution processes?

This system retrieves the most relevant complaint narratives from a large complaint database and uses a Large Language Model (LLM) to generate evidence-based answers grounded in real customer experiences.


```text
Basically I built an enterprise-style RAG pipeline that enables stakeholders to query over 1.3M+ financial complaint excerpts and receive evidence-backed insights through semantic retrieval and LLM-powered analysis.
```

---

## Business Problem

CrediTrust operates across multiple financial product lines, including:

* Credit Cards
* Personal Loans
* Savings Accounts
* Money Transfers

As complaint volume grows, Customer Support teams, Product Managers, Risk Analysts, and Compliance teams face significant challenges:

* Identifying recurring customer pain points
* Detecting emerging product issues
* Understanding customer sentiment at scale
* Extracting actionable insights from thousands of narratives
* Reducing the time spent manually reviewing complaints

This project addresses those challenges by transforming raw complaint data into an intelligent question-answering system that provides fast, transparent, and traceable insights.

---

## Project Workflow

### 1. Exploratory Data Analysis & Preprocessing

The CFPB complaint dataset was explored to understand:

* Complaint distribution across products
* Narrative availability
* Complaint text characteristics
* Data quality and completeness

The dataset was then filtered to retain only the target financial products and cleaned through text normalization and preprocessing.

---

### 2. Text Chunking & Semantic Representation

Large complaint narratives were divided into smaller overlapping chunks to preserve contextual meaning while improving retrieval precision.

Each chunk was converted into a dense semantic vector using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

These embeddings allow the system to search by meaning rather than simple keyword matching.

---

### 3. Vector Search & Retrieval

A FAISS vector index was used to efficiently search over more than one million complaint chunks.

When a user submits a question:

1. The question is embedded into vector space.
2. Similarity search identifies the most relevant complaint excerpts.
3. The top-ranked chunks are returned as supporting evidence.

This ensures that the system retrieves information based on semantic relevance rather than exact wording.

---

### 4. Retrieval-Augmented Generation (RAG)

Retrieved complaint excerpts are injected into a carefully designed prompt and provided to a Large Language Model.

The model is instructed to:

* Use only retrieved evidence
* Avoid unsupported claims
* Refuse to answer when sufficient evidence is unavailable

This grounding mechanism significantly reduces hallucinations and improves answer reliability.

---

### 5. Evaluation

The system was evaluated using representative business questions covering:

* Credit card complaints
* Fraud and unauthorized transactions
* Billing disputes
* Customer service issues
* Savings account concerns
* Money transfer problems

Generated answers were manually assessed for:

* Relevance
* Context alignment
* Retrieval quality
* Faithfulness to source evidence

The evaluation demonstrated strong retrieval performance and reliable evidence-grounded responses.

---

### 6. Interactive User Interface

A Gradio-based web application was developed to allow non-technical users to interact with the system.

Features include:

* Natural language question input
* AI-generated responses
* Source evidence display
* Complaint traceability
* Clear/reset functionality

By displaying the retrieved source chunks alongside generated answers, users can verify where conclusions originated and build trust in the system.

---

## Technology Stack

### Data Processing

* Python
* Pandas
* NumPy

### Embeddings & Retrieval

* Sentence Transformers
* all-MiniLM-L6-v2
* FAISS

### Large Language Model

* Qwen 2.5 7B Instruct
* Hugging Face Inference API

### User Interface

* Gradio

---

## Key Outcomes

This project demonstrates how modern Retrieval-Augmented Generation systems can transform large-scale unstructured complaint data into an interactive knowledge system.

The final solution enables:

* Faster complaint analysis
* Evidence-backed decision making
* Improved visibility into customer pain points
* Reduced manual review effort
* Greater accessibility for non-technical stakeholders

Rather than searching through thousands of complaint records, users can ask questions directly and receive grounded answers supported by real customer evidence.

---

## Running the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

The Gradio interface will launch locally and allow users to interact with the complaint analysis assistant through a conversational experience powered by Retrieval-Augmented Generation.
