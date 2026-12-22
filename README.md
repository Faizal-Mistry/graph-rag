# GraphRAG with Neo4j + Gemini: SEC 10-K filings + institutional holdings

An end-to-end GraphRAG application with a web app (Streamlit + FastAPI) and a terminal interface. It combines
**unstructured data** (companies' SEC 10-K annual reports, as PDFs) with
**structured data** (CSV files of filings and asset-manager holdings) in one
Neo4j knowledge graph, then answers questions with four retrieval strategies,
from plain vector search to LLM-generated Cypher. An **agent memory** in the same database
remembers conversations, the user, and how each answer was produced.

It follows the design of Neo4j's [graphrag-ebook](https://github.com/neo4j-product-examples/graphrag-ebook)
example, but replaces its manual steps with code (see [Differences from the reference repo](#differences-from-the-reference-repo)).

```
 UNSTRUCTURED  10-K PDFs ─► select sections ─► chunk ─► embed (Gemini) ─► extract entities (Gemini, schema + company list)
                                                                                  │
                                                                                  ▼
 Neo4j:   (Document)<-[:FROM_DOCUMENT]-(Chunk {embedding})<-[:FROM_CHUNK]-(Company)-[:FACES_RISK]->(RiskFactor)
              ▲                                                               │  ▲     -[:HAS_METRIC]->(FinancialMetric)
              └────────────────────[:FILED]───────────────────────────────────┘  │     -[:MENTIONS]->(Product) ...
                                                                                 [:OWNS {shares, value}]
                                                                                  │
 STRUCTURED    Company_Filings.csv  ─► MERGE (Company)-[:FILED]->(Document)     (AssetManager)
               Asset_Manager_Holdings.csv ─► MERGE (AssetManager)-[:OWNS]->(Company)

 QUESTIONS     question ─► router (Gemini) ─┬─► vector / graph / hybrid retriever ─┐
                                            └─► Text2Cypher retriever ─────────────┴─► Gemini ─► answer + sources (+ Cypher)
```

**Stack:** [neo4j-graphrag](https://neo4j.com/docs/neo4j-graphrag-python/current/) (the official
Neo4j GraphRAG package: `SimpleKGPipeline`, retrievers, `GraphRAG`), Neo4j Aura Free (with APOC),
Google Gemini (free tier) for the LLM and the embeddings, `pypdf`, `rich` for the terminal,
FastAPI + uvicorn for the backend and Streamlit for the frontend.

## The data

| File | Content | How it enters the graph |
|---|---|---|
| `data/form10k-sample/*.pdf` | 8 SEC 10-K annual reports (Apple, Microsoft, NVIDIA, Amazon, PayPal, PG&E, Alphabet, Verde Bio) | LLM pipeline: entities and relationships extracted by Gemini |
| `data/Company_Filings.csv` | Company name, ticker, CIK, CUSIP, and the PDF each company filed | `MERGE`: company properties, `(Company)-[:FILED]->(Document)` |
| `data/Asset_Manager_Holdings.csv` | 120 13F holdings rows: which of 15 asset managers own how many shares of which company (Q3 2023) | `MERGE`: `(AssetManager)-[:OWNS {shares, value, ...}]->(Company)` |

The CSVs are used as they come from the reference repo. They contain known
inconsistencies: `0001096906-23-001489.pdf` is Verde Bio Holdings' 10-K but is
listed as APPLE INC; Apple's real 10-K row has ticker INTC; Intel's has INTL;
the Alphabet PDF has no row; and the Intel, AIG and McDonald's PDFs are not in
the folder. `ingest` reports filings whose PDF is missing.

## How the two kinds of data are connected

Company nodes are the bridge. The CSVs do end up in the graph, but by a different route from the PDFs:

| | PDFs | CSVs |
|---|---|---|
| Read by | Gemini (entity extraction) | plain Python and Cypher, no LLM |
| Chunked and embedded | yes | no, so vector search never finds a CSV row directly |
| Become | `Document`, `Chunk`, `RiskFactor`, `FinancialMetric`, ... | `AssetManager` nodes, `OWNS` and `FILED` relationships, company properties |
| Why | free text has to be interpreted | rows and columns are already structured; an LLM would add cost and errors |

Example for NVIDIA, which is one node with facts from both sources:

```
(BlackRock Inc.)-[:OWNS {shares: 179720414}]->(NVIDIA CORPORATION)-[:FACES_RISK]->(Supply Chain Constraints)
      from Asset_Manager_Holdings.csv            shared node              from the NVIDIA 10-K PDF
```

Both sides must agree on company names, so:

1. **One company registry** ([companies.py](src/graphrag_app/companies.py)) is built from both CSVs.
   Names are compared after normalization (`"PayPal Holdings, Inc."`, `"PAYPAL HLDGS INC"` and
   `"PAYPAL"` are the same company).
2. **The extraction prompt** ([ingest.py](src/graphrag_app/ingest.py), `build_prompt`) tells Gemini
   *which company filed the document* (10-K text says "we" and "the Company", not the name) and the
   list of approved company names to use exactly.
3. **Reconciliation** ([structured.py](src/graphrag_app/structured.py), `reconcile_companies`) merges
   any Company nodes the LLM still spelled differently into one canonical node (APOC `mergeNodes`).
4. **The CSV load** uses `MERGE` on the canonical name, so holdings attach to the same Company nodes
   that carry the extracted risks and metrics. `FILED` matches documents by **file name**, so it works
   on any operating system.

The CSVs are therefore used twice: before extraction as the list of approved company names, and
after it as data.

## What it demonstrates

| Concept | Where |
|---|---|
| Knowledge-graph construction from PDFs with a guided schema | [schema.py](src/graphrag_app/schema.py), [ingest.py](src/graphrag_app/ingest.py) |
| Structured CSV data loaded with batched `UNWIND … MERGE` and linked to the LLM-built graph | [structured.py](src/graphrag_app/structured.py) |
| Entity resolution: library exact-match plus normalized company-name merging | `perform_entity_resolution=True`, `reconcile_companies` |
| Prompt customization: filer context and an approved entity list | `build_prompt` |
| Section-aware document loading (10-K Items 1, 1A, 7, optionally 7A) with a size budget | `load_document_text` |
| Vector index and full-text index on chunks | `create_vector_index`, `create_fulltext_index` |
| **vector**: baseline RAG | `VectorRetriever` |
| **graph**: vector search, then Cypher from each chunk to its filer, the extracted facts and the filer's largest holders | `VectorCypherRetriever` + [`GRAPH_CONTEXT_QUERY`](src/graphrag_app/retrievers.py) |
| **hybrid**: vector + keyword search, then the same graph traversal | `HybridCypherRetriever` |
| **text2cypher**: the LLM writes Cypher over both data sources (read-only queries enforced) | `Text2CypherRetriever` |
| **auto**: an LLM router chooses Text2Cypher or hybrid, and falls back to hybrid if the Cypher fails or returns nothing | [qa.py](src/graphrag_app/qa.py) |
| **Agent memory**: short-term, long-term and reasoning memory stored in Neo4j | [memory.py](src/graphrag_app/memory.py) |
| Free-tier friendly: request pacing and retry with backoff on HTTP 429 | [clients.py](src/graphrag_app/clients.py) |

## Differences from the reference repo

| graphrag-ebook | This project |
|---|---|
| OpenAI | Google Gemini (free tier) |
| Jupyter notebooks | Terminal application, plus a web app with a separate API |
| CSVs loaded by hand in Neo4j Data Importer | CSVs loaded in code as part of `ingest` (or `load-csv`); Data Importer still possible with `CSV_LOADER=console` |
| Join on exact name strings | Normalized names plus APOC merging of duplicate Company nodes |
| `FILED` joins on full paths (separate Windows/Mac importer models) | Joins on file name |
| Prompt lists approved companies | Also names the company that filed the document |
| Whole PDFs, `time.sleep(21)` between files | Selected 10-K sections with a size budget, per-request pacing and retries |
| Vector + Cypher and Text2Cypher retrievers | Adds hybrid search, an automatic router with fallback, and persistent agent memory |

## Project layout

```
graph rag/
├── main.py                      # entry point: python main.py <command>
├── requirements.txt
├── .env.example                 # copy to .env and fill in
├── data/
│   ├── form10k-sample/          # 10-K PDFs (unstructured)
│   ├── Company_Filings.csv      # company -> filing (structured)
│   └── Asset_Manager_Holdings.csv  # asset manager -> holdings (structured)
├── ui/                          # Streamlit frontend (talks only to the API)
│   ├── app.py                   # page setup, navigation, sidebar
│   ├── client.py                # HTTP client for the API
│   ├── components.py            # shared HTML, SVG and formatting
│   ├── views/                   # Ask, Companies and Memory pages
│   └── assets/                  # CSS and logos
├── .streamlit/config.toml       # colours, fonts, server settings
├── cypher/
│   └── after_data_importer.cypher  # only needed with CSV_LOADER=console
├── backups/
│   ├── graph-backup.json.gz     # knowledge graph backup, kept in git (no agent memory)
│   └── private/                 # backups that include memory; ignored by git
└── src/graphrag_app/
    ├── config.py                # settings from .env
    ├── clients.py               # Neo4j driver, Gemini LLM (rate-paced), Gemini embedder
    ├── companies.py             # company registry from the CSVs, name normalization
    ├── schema.py                # knowledge-graph schema + schema text for Text2Cypher
    ├── ingest.py                # PDF loading, SimpleKGPipeline, orchestration of all steps
    ├── structured.py            # CSV loading (MERGE), FILED links, company reconciliation
    ├── retrievers.py            # the four retrievers and their Cypher/prompts
    ├── memory.py                # agent memory: conversations, user facts, reasoning traces
    ├── qa.py                    # message understanding, routing, GraphRAG generation, fallbacks
    ├── explore.py               # read-only queries for the Companies page
    ├── api.py                   # FastAPI backend
    ├── backup.py                # backup and restore of the graph
    └── cli.py                   # terminal commands
```

---

## Step-by-step setup (Windows)

### Step 1: Create a Neo4j Aura Free database

1. Go to <https://console.neo4j.io> and sign in.
2. Create a new **AuraDB Free** instance.
3. **Download the credentials file** when it is shown (the password is shown only once).
   It contains `NEO4J_URI`, `NEO4J_USERNAME` and `NEO4J_PASSWORD`.
4. Wait until the instance status is **Running** (a minute or two).

### Step 2: Get a free Gemini API key

1. Go to <https://aistudio.google.com/apikey>.
2. Click **Create API key** and copy it.

### Step 3: Create the virtual environment and install dependencies

Open PowerShell in the project folder:

```powershell
cd path\to\this\folder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If PowerShell refuses to run `Activate.ps1`, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.
> (In Git Bash use `source .venv/Scripts/activate`; in cmd use `.venv\Scripts\activate.bat`.)

### Step 4: Configure `.env`

```powershell
copy .env.example .env
notepad .env
```

Fill in `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` (from step 1) and
`GOOGLE_API_KEY` (from step 2). Leave the rest at their defaults for now.

### Step 5: Check the connections

```powershell
python main.py check
```

This connects to Neo4j, sends a one-word prompt to the Gemini chat model and
embeds a test sentence. If the chat model name is rejected, run
`python main.py check --list-models` and put one of the listed names in
`GEMINI_MODEL` in `.env`.

### Step 6: Build the knowledge graph

```powershell
python main.py ingest
```

One command runs every step, in this order:

1. **PDFs** (`data/form10k-sample`): the sections in `TENK_SECTIONS` (up to 15,000 characters
   each) are chunked, embedded and sent to Gemini for entity extraction. The default Items 1, 1A
   and 7 give about 81 chunks; adding Item 7A gives 96. This is the slow part: about **10-15 minutes** on the free tier, because LLM
   calls are paced to `LLM_REQUESTS_PER_MINUTE`.
2. **Reconciliation**: Company nodes spelled differently are merged into one.
3. **CSVs**: companies, 15 asset managers, 120 `OWNS` holdings and the `FILED` links are
   loaded with `MERGE`. Takes a few seconds.
4. **Chunk tagging and indexes**: each chunk gets its filing company (`Chunk.company`), then the
   vector and full-text indexes are created.

Running `ingest` again skips PDFs already in the graph and refreshes the CSV data. Other options:

```powershell
python main.py ingest --reset       # delete and rebuild the documents and CSV data (agent memory is kept)
python main.py load-csv             # only (re)load the CSV data, no LLM calls
python main.py ingest --skip-csv    # only the documents
python main.py ingest --path "C:\docs\another_10k.pdf"
```

### Step 7: Look at the graph

```powershell
python main.py stats
```

With `TENK_SECTIONS=Item1,Item1a,Item7,Item7a` the graph holds 8 documents, 96 chunks,
10 companies, 15 asset managers, 120 `OWNS` and 7 `FILED` relationships. The counts of risks,
metrics and products vary between runs, because Gemini extracts them.

In the Aura console (**Query**), these show both data sources meeting on Company nodes:

```cypher
// Holdings (CSV) and risks (PDF) of one company
MATCH p=(:AssetManager)-[:OWNS]->(c:Company {name:'NVIDIA CORPORATION'})-[:FACES_RISK]->(:RiskFactor)
RETURN p LIMIT 50

// Risk factors shared between companies
MATCH p=(:Company)-[:FACES_RISK]->(r:RiskFactor)<-[:FACES_RISK]-(:Company) RETURN p

// From a chunk of text to the company that filed it and who owns that company
MATCH p=(:Chunk)-[:FROM_DOCUMENT]->(:Document)<-[:FILED]-(:Company)<-[:OWNS]-(:AssetManager)
RETURN p LIMIT 25
```

### Step 8: Ask questions

```powershell
# Let the router pick the strategy
python main.py ask "Which asset managers own companies that face supply chain risks?"

# Force a strategy and print the retrieved context
python main.py ask "Why is PG&E exposed to wildfire liabilities?" --mode graph --show-context

# Same question, every strategy, side by side
python main.py compare "What does NVIDIA say about competition in its risk factors?"

# Interactive chat (/mode, /context, /memory, /why, /good, /bad, /new, /exit)
python main.py chat
```

## Web app

```powershell
python main.py serve
```

This starts both servers; press Ctrl+C to stop them:

| | Address | What it does |
|---|---|---|
| Frontend (Streamlit) | <http://127.0.0.1:8501> | the pages you see |
| Backend (FastAPI on uvicorn) | <http://127.0.0.1:8000/docs> | answers, graph data and memory as a JSON API, with interactive documentation |

```
Browser ─► Streamlit (ui/) ─HTTP─► FastAPI (api.py) ─► GraphRAG engine (qa.py) ─► Neo4j + Gemini
```

- **Ask**: chat with live progress. Next to each answer: the steps taken, the generated Cypher, the rows
  or passages used, and thumbs up/down for reasoning memory.
- **Companies**: who owns a company (CSV) and what it risks (PDF), meeting at the same node.
- **Memory**: the three kinds of memory of the current profile, with buttons to forget or clear.

Colours mean the same everywhere: teal is CSV data, ochre is PDF data, plum is memory.

Use `--api-port` and `--ui-port` if a port is taken, and `--no-browser` to not open one. To run the servers
in separate terminals (with `--reload` for development):

```powershell
uvicorn graphrag_app.api:app --app-dir src --reload
streamlit run ui/app.py
```

Both servers listen on this computer only. The API has **no login**, so don't expose it to a network as it is.

## Agent memory

`ask` and `chat` use memory by default (`--no-memory` turns it off; `compare` never uses it).

| Memory | What it stores | What it is for |
|---|---|---|
| **Short-term** | messages of the current conversation | follow-ups: "What are **its** risks?" |
| **Long-term** | facts and preferences the user states ("I cover NVIDIA", "use bullet points") | personal answers in later conversations: "the companies **I cover**" |
| **Reasoning** | per answer: route, Cypher, passages used, outcome, feedback | explaining answers (`/why`) and reusing Cypher that worked |

```
(User)-[:HAS_CONVERSATION]->(Conversation)-[:HAS_MESSAGE]->(Message)-[:NEXT_MESSAGE]->(Message)
(User)-[:HAS_FACT]->(Fact)-[:ABOUT]->(Company)          (User)-[:HAS_PREFERENCE]->(Preference)
(Message)-[:TRIGGERED]->(ReasoningTrace)-[:HAS_STEP]->(ReasoningStep)-[:RETRIEVED]->(Chunk)
```

How one message is handled:

1. **Recall** the messages of this conversation and the user's facts and preferences.
2. **Understand** (one Gemini call, which replaces the router): rewrite the message as a complete
   question, choose the route, and pick out anything worth remembering. If "it" has no meaning in
   this conversation, the app asks which company is meant instead of guessing.
3. **Retrieve and answer**. For Text2Cypher, the Cypher of similar past questions is added as examples.
   Only the query is reused, never the old answer.
4. **Save** the messages, new memories and reasoning steps in one transaction.

```powershell
python main.py chat                    # new conversation; long-term memory still applies
python main.py chat --resume           # continue the last conversation
python main.py chat --user priya       # a separate memory
python main.py memory                  # what is stored
python main.py memory why              # how the last answer was produced
python main.py memory clear            # delete this user's memory
```

See it in the Aura console:

```cypher
// What the assistant knows about the user, joined to the PDF data
MATCH p=(:User)-[:HAS_FACT]->(:Fact)-[:ABOUT]->(:Company)-[:FACES_RISK]->(:RiskFactor) RETURN p LIMIT 50

// From a question to the exact passages behind its answer
MATCH p=(:Message)-[:TRIGGERED]->(:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep)-[:RETRIEVED]->(:Chunk)
RETURN p LIMIT 25
```

Good to know:

- A new conversation (`/new`) starts with an empty short-term memory. Questions from other conversations
  are read only when the user asks about them ("what did I ask earlier?").
- New information replaces old: the old fact is kept with `superseded_at` but no longer used.
- Asking to forget something deletes that fact, but not the original chat message. `memory clear` deletes both.
- `/bad` stops that answer's Cypher from being reused. It does not correct the answer.
- `--user` only separates memories; it is **not** a login. Anyone with database access can read them all.
- The design follows Neo4j Labs' [agent-memory](https://github.com/neo4j-labs/agent-memory). That package
  is not used, because it is in beta, async-only and does not document Gemini API-key support.

## Alternative: import the CSVs in the Aura console (Data Importer)

Like the reference repo, the CSV data can be loaded by hand with Aura's **Data Importer** instead
of code. Set `CSV_LOADER=console` in `.env` so `ingest` only processes the PDFs (it still reads the
CSVs for company names and filer hints in the prompt). If the CSV data was already loaded by code,
remove it first with `python main.py remove-csv-data`.

In Data Importer, upload both CSV files and define this model (use exactly these names, because the
retrievers and Text2Cypher expect them):

| Element | File | ID / mapping | Properties (column → property, type) |
|---|---|---|---|
| Node `Company` | Asset_Manager_Holdings.csv | `companyName` → `name` (ID) | `ticker` → `ticker` (String) |
| Node `AssetManager` | Asset_Manager_Holdings.csv | `managerName` → `managerName` (ID) | `managerCik` → `managerCik` (Integer) |
| Node `Document` | Company_Filings.csv | `path_Windows` → `path` (ID) | — |
| Rel `OWNS` (AssetManager → Company) | Asset_Manager_Holdings.csv | from `managerName`, to `companyName` | `shares` (Integer), `Value` → `value` (Float), `share_value` (Float), `position_status` (String), `cusip` (String) |
| Rel `FILED` (Company → Document) | Company_Filings.csv | from `name`, to `path_Windows` | — |

Then run [cypher/after_data_importer.cypher](cypher/after_data_importer.cypher) in the Aura **Query**
tool, one statement at a time. It merges "PAYPAL HLDGS INC" into PAYPAL, points `FILED` at the
ingested documents (matched by file name), removes the duplicate Document nodes, and shows how to
drop Data Importer's uniqueness constraint on `Company.name` (otherwise later `ingest` runs of new
PDFs fail).

Known difference from the code loader: a relationship mapping keyed only on manager and company
keeps one `OWNS` per pair, so the two Alphabet share classes held by Ameriprise and Northern Trust
become one relationship each (118 instead of 120). The code loader keys `OWNS` on CUSIP as well.

## Company-aware retrieval

Similarity search alone doesn't know which company a passage belongs to: asked about
*NVIDIA's* competition, it can return *Alphabet's* competition passage. So when a question
names a company (by name, alias such as "PayPal Holdings", or ticker such as "AAPL"), the
`vector`, `graph` and `hybrid` modes search only that company's 10-K chunks. Hybrid search
can't pre-filter, so it becomes filtered graph search for that question. The terminal shows
a note when this happens. If no chunk matches (for example Alphabet, whose PDF has no row in
`Company_Filings.csv`), the search runs over all documents.

## Example questions (tested)

| Question | Mode chosen | What it shows |
|---|---|---|
| Which asset managers hold the most Apple shares, and what are the positions worth? | text2cypher | aggregation over CSV holdings |
| Which asset managers own companies that face supply chain risks? | text2cypher | **one query over both sources**: `OWNS` (CSV) + `FACES_RISK` (PDF) |
| Which risk factors are shared by more than one company? | text2cypher | cross-company links created by entity resolution |
| What does NVIDIA say about competition in its risk factors? | graph (filtered) | company-aware retrieval, cited passages |
| Why is PG&E exposed to wildfire liabilities? | graph (filtered) | explanation from the 10-K text |
| How does NVIDIA describe the competition it faces? | graph (filtered) | a limit: NVIDIA's detailed "Competition" subsection is about 31,000 characters into Item 1, beyond the 15,000-character budget, so only the risk summary is available. Raise `MAX_CHARS_PER_SECTION` and re-ingest with `--reset` to include it |

More questions that need both sources, or facts from the PDFs:

| Question | Expected answer |
|---|---|
| Which risk factors are shared by the companies Berkshire Hathaway owns? | risks shared by Apple and Amazon, e.g. Interest Rate Risk, Supply Chain Disruptions |
| How did NVIDIA's net income change from fiscal year 2022 to 2023? | fell from $9,752M to $4,368M |
| What liabilities did PG&E report for each wildfire? | Dixie $1.175B, Kincade $1.025B, Zogg $400M, Mosquito $100M |
| What was Tesla's revenue in 2023? | it should say it doesn't know: Tesla is not in the data |

## Backup and restore

Aura Free pauses an instance after **3 days without any write**, doesn't resume it by itself, and
**deletes it after 30 days paused**. Free instances have no automatic backups. Rebuilding with
`ingest` takes about 15 minutes and many Gemini calls, so this project keeps its own backup.

```powershell
python main.py backup                # knowledge graph only -> backups/graph-backup.json.gz
python main.py backup --with-memory  # also agent memory   -> backups/private/full-backup.json.gz
python main.py restore               # load backups/graph-backup.json.gz into an empty database
python main.py restore --replace     # delete what is in the database first (asks to confirm)
python main.py restore --file backups/private/full-backup.json.gz
```

- **No Gemini calls.** The backup includes the chunk embeddings, the indexes and the constraints,
  so a restored graph answers questions straight away.
- **`backups/graph-backup.json.gz` is committed to git** (under 1 MB). It contains only the data
  from the PDFs and CSVs: no credentials, no agent memory, and file paths relative to the project.
- **Backups with memory stay on your computer.** They contain people's conversations, so
  `backups/private/` is git-ignored. Don't publish them.
- **Restore into a new instance:** create it in the Aura console, put its details in `.env`, run
  `python main.py check`, then `python main.py restore`.
- **Keep it current:** run `backup` again after `ingest` or `load-csv`, and commit the new file.
- To keep an instance from pausing, use the app with memory on every couple of days (saving a
  conversation is a write), and check it says **Running** in the console before a demo.

## Known limitations

- **Only part of each 10-K is ingested.** With four sections and the 15,000-character budget, that is
  about 356,000 of 1.47 million characters (24%). This is a free-tier choice, not a technical limit.
- **Apple's data includes another company's.** `Company_Filings.csv` lists Verde Bio Holdings' 10-K
  under APPLE INC, so questions about Apple's CEO can return Scott Cox, and some small Apple figures
  are Verde Bio's. To fix it, correct that CSV row and run `ingest --reset`.
- **Alphabet has no `FILED` link**, and its PDF covers fiscal 2015 while the others cover 2022 or 2023.
- **Intel, AIG and McDonald's have holdings but no PDF**, so there are no risks or metrics for them.
- **Similar risks are not always merged.** "Foreign Exchange Risk" and "Foreign Currency Risk" stay
  separate nodes, so counts of shared risks can be too low.
- **Extraction and generated Cypher come from an LLM** and can be wrong. Use `--show-context` and the
  printed Cypher to check an answer.

## Configuration reference (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | — | Aura credentials (required) |
| `NEO4J_DATABASE` | `neo4j` | database name (newer Aura instances: the instance ID) |
| `GOOGLE_API_KEY` | — | Gemini API key (required) |
| `GEMINI_MODEL` | `gemini-3.5-flash` | chat model for extraction, routing, Cypher and answers |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | vector size; re-ingest with `--reset` if you change it |
| `LLM_REQUESTS_PER_MINUTE` | `8` | pacing for the free tier; raise it on a paid tier |
| `DOCUMENTS_DIR` | `data/form10k-sample` | PDFs/Markdown for the LLM pipeline |
| `FILINGS_CSV`, `HOLDINGS_CSV` | `data/Company_Filings.csv`, `data/Asset_Manager_Holdings.csv` | structured data |
| `CSV_LOADER` | `code` | `code`: `ingest` loads the CSVs; `console`: you import them with Data Importer |
| `TENK_SECTIONS` | `Item1,Item1a,Item7` | 10-K sections to ingest (add `Item7a` for market risk); re-ingest with `--reset` after changing it |
| `MAX_CHARS_PER_SECTION` | `15000` | characters kept per section; `0` = everything (about 1.5M characters, too much for the free tier) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `4000`, `200` | characters per chunk / overlap |
| `MEMORY_USER` | `default` | whose memory to use (`--user` overrides it) |
| `MEMORY_HISTORY_MESSAGES` | `10` | recent messages of the conversation given to Gemini |

## Troubleshooting

- **`429 RESOURCE_EXHAUSTED`**: you hit the Gemini free-tier quota. The app retries with
  backoff; if it keeps happening, lower `LLM_REQUESTS_PER_MINUTE`, or wait for the daily quota to reset.
- **`Unable to retrieve routing information` / `ServiceUnavailable`**: run `python main.py -v check`
  to see the underlying cause.
  - Aura instance paused or still starting: resume it in the Aura console. (Free instances pause after inactivity.)
  - `CERTIFICATE_VERIFY_FAILED: self-signed certificate in certificate chain`: the Windows
    certificate store lacks the root that Aura's certificate uses. The app already handles this:
    it verifies `+s` URIs against the `certifi` CA bundle (see `create_driver` in
    [clients.py](src/graphrag_app/clients.py)). Make sure `certifi` is installed (`pip install -r requirements.txt`).
  - `DatabaseNotFound`: newer Aura instances name the database after the instance ID
    (e.g. `NEO4J_DATABASE=xxxxxxxx`), not `neo4j`.
- **`There is no such vector schema index: chunk_embeddings`**: run `python main.py ingest` first.
- **Few or no entities after ingestion**: run with `-v` to see the extractor's warnings, e.g.
  `python main.py -v ingest --reset`.
- **"Filings … whose PDF is not in the graph"** after ingest: `Company_Filings.csv` lists the
  Intel, AIG and McDonald's 10-Ks, but those PDFs are not in `data/form10k-sample`. Their
  holdings are still loaded; they just have no document text.
- **An answer says the documents don't cover something you know is in the 10-K**: the passage
  may be outside the ingested sections or the per-section budget (`TENK_SECTIONS`,
  `MAX_CHARS_PER_SECTION`). Raising them means more chunks and more LLM calls.
- **Anything else**: add `-v` to any command for the full traceback.
