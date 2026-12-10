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

## Vector storage remediation

The historical dependency audit flagged ChromaDB 1.5.9 under `PYSEC-2026-311`, `PYSEC-2026-3813`, `PYSEC-2026-3814`, and `PYSEC-2026-3815`. It reported five entries across four advisories and supplied no fixed version. The previous implementation used embedded `PersistentClient`. PostgreSQL and pgvector now serve RAG and durable memory. The legacy export environment still contains the affected library and is reserved for a local, trusted snapshot. [Chroma upstream tracking](https://github.com/chroma-core/chroma/issues/7909)

PostgreSQL queries bind user-supplied values, and vector memory access includes the active owner, session, and agent in the database predicates. The index endpoint remains admin-controlled. Parallel agents inherit the request identity, and the Celery worker uses the initiating job's identity. The non-superuser application role is trusted to enforce these checks. Restrict its credentials and keep PostgreSQL on the internal Docker network. See the [vector migration guide](vector_migration.md).

## Python audit coverage

The installer records the exact CPU wheel downloaded from the official PyTorch index. The audit requires a matching HTTPS source, wheel filename and version, and a SHA-256 in pip's installation report. It records the installed version, such as `2.15.0+cpu`, and queries the corresponding public release, `2.15.0`. Other package versions stay exact. The audit verifies that every installed distribution appears in the strict PyPI result, then checks GitHub's advisory database and PyTorch's published repository advisories. Missing coverage, lookup failures, and applicable findings fail CI. [Official CPU index](https://download.pytorch.org/whl/cpu/torch/) · [PyTorch advisories](https://github.com/pytorch/pytorch/security/advisories)

This comparison covers advisories expressed against public PyTorch releases. The CPU suffix identifies a build variant. CPU-specific libraries with independent advisories may require a separate image or native library scan. The workflow records audit evidence for the Python regression environment and for the built application image. Current results and any release blockers are in the [engineering report](production_engineering_report.md).

The CPU index previously resolved `filelock` 4.2.4 and `setuptools` 78.1.0, which triggered 35 audit entries. The install now obtains only the Torch wheel from that index and resolves dependencies from PyPI. The runtime manifest requires the patched versions `filelock>=4.3.0` and `setuptools>=84.1.0`. [filelock fix](https://github.com/tox-dev/filelock/security/advisories/GHSA-v72p-9mx4-gh3c) · [setuptools fix](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w)
