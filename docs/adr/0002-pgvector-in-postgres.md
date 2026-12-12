# 2. pgvector in Postgres, not a separate vector database

Status: accepted

## Context
Contract lookup needs similarity search over a few hundred clause chunks (384-dimension
all-MiniLM-L6-v2 embeddings), always restricted to one vendor.

## Decision
Store the embeddings in a `contract_chunks` table with the pgvector extension, in the same
Postgres 16 that holds everything else.

## Consequences
- The vendor filter is an ordinary SQL `WHERE`, so a vendor's invoice can never be judged against
  another vendor's contract. In a separate vector store that filter is a second system to keep in sync.
- One database to run, back up, migrate (Alembic) and test; CI needs a single service container.
- The scale (hundreds of chunks, not millions) does not need a dedicated engine. If it ever does,
  the retrieval function is the only code that would change.
