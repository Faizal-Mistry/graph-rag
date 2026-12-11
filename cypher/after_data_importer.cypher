// =============================================================================
// Run in the Aura console (Query tool) AFTER importing the two CSV files with
// Data Importer. Run the statements one at a time, in order.
//
// Data Importer matches values exactly. Two things in this data need more
// than an exact match, so we finish the connection here with Cypher:
//   1. The holdings CSV names PayPal "PAYPAL HLDGS INC"; the filings CSV and the
//      graph built from the PDFs use "PAYPAL".
//   2. Data Importer's Document nodes are keyed on the CSV's relative path
//      (data/form10k-sample/<file>.pdf), while the documents ingested by the
//      pipeline store an absolute path plus the file name in `name`.
// =============================================================================


// --- 1. Merge "PAYPAL HLDGS INC" into the existing PAYPAL node ---------------
// The PAYPAL node carries the risks and metrics from the PDF; the other one
// carries the holdings (OWNS) from the CSV. Merge them into one node.
// 'discard' keeps PAYPAL's own properties (its name never changes, so Data
// Importer's uniqueness constraint is never at risk); the ticker is copied over.
MATCH (keep:Company {name: 'PAYPAL'}), (dup:Company {name: 'PAYPAL HLDGS INC'})
WITH keep, dup, dup.ticker AS ticker
CALL apoc.refactor.mergeNodes([keep, dup], {properties: 'discard', mergeRels: false})
YIELD node
SET node.ticker = coalesce(node.ticker, ticker), node.aliases = ['PAYPAL HLDGS INC']
RETURN node.name AS company, node.ticker AS ticker,
       COUNT { (node)<-[:OWNS]-() } AS holders, COUNT { (node)-[:FACES_RISK]->() } AS risks;


// --- 2a. Point FILED at the documents the pipeline ingested -------------------
// Data Importer created Document nodes keyed on the CSV path. Match them to the
// ingested Document nodes by file name and create FILED to those.
MATCH (c:Company)-[:FILED]->(imported:Document)
WHERE imported.name IS NULL
WITH c, imported, last(split(replace(imported.path, '\\', '/'), '/')) AS fileName
MATCH (doc:Document {name: fileName})
MERGE (c)-[:FILED]->(doc)
RETURN c.name AS company, fileName;


// --- 2b. Remove the imported duplicates of ingested documents -----------------
// Imported Document nodes whose PDF is in the graph are now redundant. Those
// whose PDF was never ingested (Intel, AIG, McDonald's) are kept as filing
// records, as in the reference repo.
MATCH (imported:Document)
WHERE imported.name IS NULL
  AND EXISTS { MATCH (:Document {name: last(split(replace(imported.path, '\\', '/'), '/'))}) }
DETACH DELETE imported;


// --- 3. Drop Data Importer's uniqueness constraint on Company.name ------------
// The PDF pipeline creates Company nodes with CREATE, so with this constraint
// any future `python main.py ingest` of a new PDF would fail. List the
// constraints, then drop the one on (:Company {name}), e.g.:
SHOW CONSTRAINTS YIELD name, labelsOrTypes, properties;
// DROP CONSTRAINT <name of the Company name constraint>;


// --- 4. Check the result ------------------------------------------------------
MATCH (c:Company)
RETURN c.name AS company, c.ticker AS ticker,
       COUNT { (:AssetManager)-[:OWNS]->(c) } AS holders,
       COUNT { (c)-[:FACES_RISK]->() } AS risks,
       [(c)-[:FILED]->(d) | coalesce(d.name, d.path)] AS filed
ORDER BY company;
