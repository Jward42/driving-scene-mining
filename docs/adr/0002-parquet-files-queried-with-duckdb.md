# 2. Parquet files queried with DuckDB as the store

Status: accepted

## Context

The pipeline produces tables: the dataset's labels and boxes, embeddings, zero-shot labels
with confidence, review samples. Later steps and one-off questions read several of them
together. Total size is well under a few gigabytes, there is a single writer, and there is no operations budget for running a
database server.

## Decision

Write every table as Parquet with a schema declared once in `dsm.schemas`, validated at
write time. Query with DuckDB, which reads Parquet in place and needs no server.

## Consequences

- Zero infrastructure: the "database" is a directory of files plus a library.
- Columnar storage means a query that needs two columns reads two columns.
- In practice most steps read the files with PyArrow; DuckDB is used where a step is
  easier to write as SQL (the report on the dataset's labels).
- Schemas are enforced by our own writers, not by the storage layer, so a writer that
  bypasses `dsm.schemas.conform` can produce a bad file. Tests cover the writers.
- No concurrent writers and no transactions. If the data grew to many writers or to
  terabytes, a table format with transactions (Iceberg, Delta) on object storage would be
  the next step; the Parquet files would carry over unchanged.
