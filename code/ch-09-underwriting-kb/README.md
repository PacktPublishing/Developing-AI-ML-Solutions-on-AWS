# The underwriting knowledge base

The local retrieval path runs against OpenSearch, with grounded answers and
citations. The underwriter interface is a FastAPI ask/recommend app (`app/`) that
runs under uvicorn locally and, unchanged, in a container Lambda behind API
Gateway on AWS. The cloud round provisions the OpenSearch Service domain (with
Dashboards) and the app.

The knowledge base the underwriting agent stands on: policy documents, credit
reports, and past dossier memos, embedded with Bedrock and stored for retrieval,
so a question is answered with citations to the source and an agent can assemble
similar past cases into a recommendation the underwriter signs off on.

The memos are **synthetic** — generated from scratch, no real names, PII, or
company data; amounts in USD. They reproduce the two shapes a real corpus has: a
structured 8-section credit memo with an extractable financial-snapshot table,
and a nested email approval thread that is mostly boilerplate around a few lines
of reasoning.

## Run it locally

```
make up                       # OpenSearch, Dashboards, and the local Cognito
make auth                     # underwriter1 in the local user pool
make gen                      # write the synthetic memo corpus (reproducible from --seed)
BEDROCK_LOCAL=1 make seed      # embed the memos and the credit policy via Ollama
BEDROCK_LOCAL=1 make eval      # how often the right memo or policy is in the top 5
BEDROCK_LOCAL=1 make ask  Q="How is DTI assessed for a grocery business?"
BEDROCK_LOCAL=1 make cases DEAL="A logistics firm seeks a 500,000 dollar working-capital loan"
make statements               # the synthetic bank statement PDFs to review
BEDROCK_LOCAL=1 make review CASE=CASE-20260000
BEDROCK_LOCAL=1 make context CASE=CASE-20260000 FILE=path/to/tax-filing.pdf
BEDROCK_LOCAL=1 make app      # the page on http://localhost:8080, sign-in required
make call                     # POST /ask as underwriter1; NO_TOKEN=1 expects a 401
make down                     # tear it down
```

`make ask` retrieves the best memo and policy chunks and answers the question
grounded in them, citing each claim's source loan or policy id; `make cases` gathers the most similar
prior cases into a draft recommendation the underwriter signs off on. Unset
`BEDROCK_LOCAL` to run the embeddings and generation on Amazon Bedrock instead.
`make review` is the underwriter's own loop: it uploads an applicant's bank
statement, totals it, indexes it in OpenSearch beside the archive, and asks the
agent what the numbers allow and whether the bank has lent on similar terms
before. The statement is stored with `source: submission` and the archive search
filters on `source: corpus`, so a document under review is never returned as its
own precedent, and `--keep` aside it is deleted once the review is done.

Totaling the statement is arithmetic, so it is a parser and not a prompt: the
agent reads the income and existing repayments back out of the index rather than
adding up a table it retrieved. That is the same rule the affordability tool
follows, and for the same reason. The parser also checks the running balance,
row by row, and lists any row whose balance does not follow from the one before;
`read_case` returns that list, and the agent reports it before any figure. What
is indexed is masked: the case id stands in for the holder's name, and long
numbers and email addresses are replaced.

Not every credit is income. POL-DTI counts average monthly inflows after
removing transfers between the borrower's own accounts and one-off credits such
as asset sales or loan disbursements, so the parser reports two figures: the
total of the credits, and the income a ratio may be built on. The credits it left
out are listed with the reason for each, and the generator writes statements that
carry them, so the rule is visible in the corpus rather than only in the policy.

An applicant who sends a corrected statement has to correct the figures with it.
Each upload is a numbered version: the chunks carry the version, so a read
selects one upload and reads its figures and its text together, and the versions
before it stay for an underwriter asked what changed. A PDF nothing could be read
from is refused rather than indexed, because zero income, zero repayments and no
balance breaks is also what a reconciled statement from a solvent applicant looks
like. `read_case` reports `reconciled`, `breaks`, or `not_checked`, and
`not_checked` is not a pass.

## Supporting documents

The statement is a table with known columns, so it is parsed. The rest of what an
underwriter is sent is not: a tax filing, an invoice, a supply contract, a page of
management accounts. `make context` sends the file to the document reader instead,
and the reader is a model: on Bedrock the PDF goes to Claude Haiku 5.5 as a
Converse document block, up to 4.5 MB, and the model reads the file itself, so
there is no parser to write per layout. It answers with the document's type, its
issuer and period, the figures it carries, and anything an underwriter should
look at.

With `BEDROCK_LOCAL=1` the file cannot go to Ollama, so the shim turns the PDF
into text first and the local model reads the words. That is the honest limit of
the local path: a scanned page has no words in it, and the reader says so rather
than reporting an empty document.

Two more limits worth knowing before running the local reader, both measured
rather than guessed:

- The reading is asked for as one JSON object, and a small local model does not
  reliably produce one. Running this against `llama3.2:3b` returned a well formed
  answer that still failed to parse, because it wrote a figure as `612,320`, with
  the thousands separator, inside a JSON number. Nothing is repaired: guessing
  which number was meant is the same mistake as reading "about 500" as 500, which
  the statement parser already refuses. The reading is marked `unread`, the raw
  answer is kept with the document, and the pages are still indexed and
  searchable, so the upload is useful even when the reading is not.
- The chapter's default local tag is a thinking model. Ollama returns reasoning
  in its own field and leaves the answer empty when the budget goes first, and
  Bedrock has no such field, so the shim asks for the answer only (`think=False`).
  Without that every local call comes back blank.

What comes back is stored as a reading, not as a fact. Each document is indexed
under the case with `source: context`, beside its own text page by page, so the
agent's `read_context` tool can quote the document and the underwriter can check
the quote. The archive search still filters on `source: corpus`, so a supporting
document is never returned as precedent, and the affordability arithmetic still
comes from the statement: a turnover figure in a tax filing is what the document
claims, and the system prompt says so.

Expect terse answers on a small local model, and note that tool calling needs
Qwen3 4b or larger: at 0.6b the agent replies that the statement is unavailable
instead of calling the tool. Bedrock is the graded path.

**OpenSearch Dashboards** comes up at http://localhost:5601, the same search UI
Amazon OpenSearch Service hosts on the domain, so the browser experience is
identical locally and on AWS. Open Discover on the `memo_chunks` index, or run a
k-NN query in Dev Tools.

Retrieval is hybrid: a keyword match over the chunk text and a `title` field
(loan id and borrower) runs beside the k-NN query, and a search pipeline combines
the two scores. The keyword half finds what an embedding blurs, a loan number or a
borrower's name, and `make eval` scores k-NN alone against hybrid on questions
built from the corpus. The two closest policy passages always reach the model,
so a rule cannot be crowded out by cases that mention the same amounts.

Each memo carries its loan-book fields (sector, exposure, tenor, decision date),
so a question or a deal can be narrowed: `retrieve.py cases --sector Logistics
--max-exposure 2000000`, or the filters on the page. Policy stays in scope
whatever the filters.

The app sits behind a Cognito user pool. On AWS, API Gateway rejects a request
without an underwriter's token before it reaches the Lambda, and the app checks
the token again: signature against the pool's published keys, issuer, audience,
expiry, and that it is an ID token. Locally the pool is `local/cognito`, a
from-source server for the three `cognito-idp` calls the chapter makes and the
pool's JWKS, signing RS256 tokens in Cognito's shape. It reads the password
policy and the client's auth flows from `aws/template.yaml`, so they are the
template's own. The app's check is the only one locally, and it is the same code. Every answer is written as one JSON line, with the underwriter who asked and
the ids it cited, to the `/ch09/underwriter-app` log group on AWS and to the
terminal locally.

## What the agent remembers

A review is rarely one sitting. The underwriter pulls the statement, asks for
the ratio on a narrower income, is interrupted, and comes back to a case whose
working context is gone. Amazon OpenSearch Memory keeps that context: the agent
writes each turn as an event, the service extracts the facts and the session
summary, and the next question searches them.

What it is allowed to remember matters more than that it can. Memories here are
scoped to the underwriter and the session, never to the applicant, because a
memory that carries one applicant's outcome into another's file is an
unrecorded influence on a credit decision. `SearchMemories` enforces the first
half: `actorId` is a top-level parameter, not a query field, and a query that
filters on `system_metadata.actor_id` is refused. The second half is the
space's own retention, `eventExpiryDays` and `memoryExpiryDays`, which are
arguments to `CreateSpace` rather than a cleanup job someone has to remember to
write.

`local/memory/server.py` serves the operations locally. The service speaks AWS
JSON 1.0 on `POST /`, dispatched by `X-Amz-Target`, so the chapter's code
changes nothing but `endpoint_url` between the two:

```python
osm = boto3.client("opensearchmemory", endpoint_url=LOCAL_ENDPOINT)  # or none, on AWS
space = osm.create_space(
    name="ch09-underwriter-review",
    memoryStrategies=[{"type": "SEMANTIC", "name": "case-facts"}],
    memoryExpiryDays=90,
)
```

Spaces, events and memories live in the OpenSearch node already in the stack,
and Ollama does the extraction and the embeddings that Bedrock does on AWS.
`CreateEvent` returns once the event is stored and extracts on its own thread,
which is the service's own timing: a memory is searchable after a strategy has
run, not when the call returns.

The AWS Emulator, which AWS released in November 2026, covers OpenSearch
Service, OpenSearch Serverless and OpenSearch Ingestion, but not OpenSearch
Memory, so the stack serves it from source like the user pool next to it.

## Layout

- `etl/gen_memos.py`: the synthetic-memo generator, two shapes, `--messy` for
  the real-world typos and blank fields an extractor must tolerate
- `etl/embed_memos.py`: chunk each memo and embed it into the index
- `etl/gen_statements.py`: synthetic bank statement PDFs, with a manifest of the
  figures each one encodes so the parser can be checked against them
- `etl/evaluate.py`: retrieval against questions whose right answer is known,
  k-NN alone against hybrid
- `data/policy/`: the synthetic credit policy (DTI, amendments, security and
  approval limits), invented for illustration
- `src/chunking.py`: split text small enough for the embedding model with the
  least room, so a page of statement rows can be indexed at all
- `src/models.py`: the model seam — one Bedrock-shaped interface, Ollama behind it
- `src/stores.py`: the store seam — one function naming the backend
- `src/opensearch_store.py`: the OpenSearch backend — local container, Amazon
  OpenSearch Service on AWS
- `src/retrieve.py`: grounded question answering and case assembly, with citations
- `src/affordability.py`: the DTI arithmetic the agent calls as a tool
- `src/statements.py`: read an uploaded statement PDF, total it, and index it
- `src/documents.py`: the document reader, a supporting document read by the
  model rather than by a parser
- `src/review.py`: upload one statement and print the agent's review of it
- `src/audit.py`: the audit line, and the underwriter read from the token
- `src/agent.py`: the Strands agent, memo search plus the statement, the
  supporting documents, and the affordability tools
- `local/kb-stack.yml`: the compose stack — the OpenSearch node and Dashboards
- `local/memory/server.py`: Amazon OpenSearch Memory from source — the osm
  operations the chapter calls, over the local engine
- `tests/test_opensearch.py`: the score conversion, and a round-trip when a node
  is up
- `tests/test_affordability.py`: the installment, the ratio, and its inverse
- `tests/test_statements.py`: the parser against the generator's own manifest
- `tests/test_statement_figures.py`: the credits that are not income, the signs a
  regex can lose, and the statements that are refused
- `tests/test_submissions.py`: which upload answers after a second one arrives
- `tests/test_documents.py`: what the document reader is sent and what it refuses
- `tests/test_scope.py`: what a search may read, the hybrid query, and the
  underwriter read from a token
- `tests/test_memory_local.py`: the memory operations boto3 sends the local
  service, and what it refuses

## AWS services and local stand-ins

- **AWS services:** Amazon Bedrock (embeddings, Converse), Amazon OpenSearch
  Service, Amazon OpenSearch Memory, AWS Lambda, Amazon API Gateway
- **Local stand-ins:** Ollama (Bedrock), OpenSearch in a container,
  `local/memory` (OpenSearch Memory)

## The underwriter app

`app/main.py` is one FastAPI service: it serves the ask/recommend page with
`app.frontend()` and exposes `/ask` and `/cases`, reusing the retrieval seam.
`make app` runs it under uvicorn on http://localhost:8080 over the selected
store; the same image (with the AWS Lambda Web Adapter, see `Dockerfile`) runs in
a container Lambda behind API Gateway on AWS. See `aws/` for the cloud round.
