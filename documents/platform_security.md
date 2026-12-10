# Platform security

## Authentication and role policy

Password hashes use Argon2id with library-managed salts. Access JWTs require signed issuer, audience, expiry, subject, and session claims. Authentication checks the current account and live refresh family in PostgreSQL, so disablement or revocation takes effect before an issued token expires. Refresh credentials rotate once. Reuse revokes the entire family. API keys contain independently generated random bytes and are held in PostgreSQL as digests.

| Role | Allowed operations |
| --- | --- |
| Viewer | Read shared catalog metadata and owned records, and manage personal credentials |
| AI Engineer | Viewer access plus authorized training, evaluation, agent runs, metadata registration, and cancellation |
| Administrator | Workspace-wide read access, user administration, registration policy, auditing, and server-managed RAG indexing |

Public registration creates Viewer accounts when enabled. The initial administrator is created with the local CLI, which accepts the password interactively. Access keys inherit ordinary account permissions. An administrator’s API key uses engineer permissions and owner scoping. Privileged account and administration operations use interactive sessions.

Redis applies atomic fixed-window rate limits. The server denies protected requests when credential checks or Redis limits are unavailable. The API caps request bodies at 128 KiB, limits inputs through schema validation, and restricts CORS to explicitly configured origins. Browser refresh credentials use an HttpOnly, SameSite cookie. Use secure cookies and TLS for non-loopback operation. Take care with shared reverse proxies because source-based login limits depend on the trusted client address.

## Ownership and AI safeguards

The API applies ownership checks to jobs, experiments, agent runs, and user-registered datasets. Existing ownerless historical records remain readable by administrators. Model catalog names and built-in dataset metadata can be shared. Private model versions and their measured outcomes follow experiment ownership.

Agent execution uses the existing role and tool checks in [security.py](../evalarena/agents/security.py). The RAG index endpoint indexes administrator-managed files. It rejects documents outside the configured directory, symbolic links, oversized documents, and oversized collections. The API has no general-purpose file upload or command execution facility. Model output and retrieved text remain untrusted. Tool validation, workspace limits, and human review reduce prompt injection impact.

Audit rows store action names, actor identifiers, targets, and timestamps. Request logs and spans record route templates, status codes, and random correlation IDs. They omit request bodies, prompts, passwords, access tokens, refresh tokens, API key values, and SQL parameters. Raw RAG inputs can reside in authorized job configuration because workers need them to perform the evaluation. Handle PostgreSQL backups as sensitive.

## Dependency alert

The local `pip-audit` run flagged ChromaDB 1.5.9 under `PYSEC-2026-311`, `PYSEC-2026-3813`, `PYSEC-2026-3814`, and `PYSEC-2026-3815`. The scanner listed five rows because one identifier appeared twice. It listed no fixed version. EvalArena uses Chroma through embedded persistence. Keep the vector store accessible only to the application and use trusted snapshots. The CI scan keeps the finding visible and can fail until a patched dependency is verified. [Chroma upstream tracking](https://github.com/chroma-core/chroma/issues/7909)

The follow-up release check still found 1.5.9 as the latest stable PyPI release and no upstream fixed release for the recorded advisories. Both repository call sites use embedded `PersistentClient`. The Compose stack has no Chroma HTTP service. [Chroma on PyPI](https://pypi.org/project/chromadb/)
