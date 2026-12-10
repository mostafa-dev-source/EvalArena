# Dashboard user guide

Sign in to see the models, datasets, experiments, and jobs available to your account. Public registration, when enabled by an administrator, creates a Viewer account. An administrator can promote a user to AI Engineer.

- **Overview** shows live job counts and recent experiments. Open a job or experiment from its row.
- **Model registry** shows registered models, visible versions, parameters, and linked experiment history.
- **Datasets** records dataset metadata and checksums. Server-managed workflows currently select Iris for classification and the configured language dataset for fine-tuning. A metadata entry does not add a dataset to the trainer.
- **Training lab** submits classical, neural, or GPT-2 jobs. Use the job details panel to follow progress and inspect loss and metrics. GPT-2 requires the local base checkpoint.
- **Experiments** opens measured results, benchmarks, and training history. Models are ranked together only for a compatible evaluation protocol. Accuracy appears only when the experiment produced that metric.
- **Evaluation lab** measures classification from supplied integer labels, runs RAG answer judging against a supplied reference and evidence, tests retrieval, or compares the supported Iris inference cache. The RAG judge is evidence for review and can make mistakes.
- **AI agent lab** runs the registered Iris engineering plan. Its history shows the reviewer decision, tool attempts, security outcomes, and measured duration.
- **Job center** filters workload and status, exposes attempts and heartbeats, and supports cancellation. Cancellation of a running job takes effect at a safe boundary.
- **Monitoring** shows API, database, broker, worker, and operational measurements.
- **Account** creates and revokes API keys and changes the account password. Save a new key in a password manager when it appears. Changing the password revokes existing sessions and API keys.
- **Administration** grants or revokes access, controls Viewer registration, and lists recent audit events.

A queued job that stays queued may be waiting for capacity or a disconnected broker. Check Monitoring and confirm that the dispatcher and worker are running. Use the job ID and the response request ID when reporting errors.
