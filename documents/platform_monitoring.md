# Monitoring and troubleshooting

| Interface | Signal |
| --- | --- |
| `/health/live` | API is serving requests |
| `/health/ready` | API can reach PostgreSQL, Redis broker, and the Redis authentication store |
| `/api/v1/platform/dashboard-status` | Live connectivity, responding workers, broker messages, HTTP request volume, latency, and server error ratio |
| `/api/v1/platform/metrics-summary` | Visible job outcomes, retries, cancellations, and mean elapsed times |
| `/metrics` | Prometheus API histograms, database aggregates, worker responses, queue depth, and API CPU and memory |

Start the local monitoring profile with the same credentials as the application.

```bash
docker compose --env-file .env.compose --profile monitoring up -d
```

Grafana binds to `http://127.0.0.1:3000`. Its provisioned dashboard reads the internal Prometheus service. Edit [alert-rules.yaml](../deploy/monitoring/alert-rules.yaml) to tune the dependency, worker, and error-rate alerts. Sending alerts beyond the local stack requires a separately configured receiver.

Ubuntu WSL2 verification used the official portable Prometheus 3.8.0, Grafana 12.4.2, and OpenTelemetry Collector 0.166.0 binaries. Prometheus scraped a real background training job and loaded four alert rules. Grafana provisioned the repository dashboard and queried the scraped job through its data source. The collector confirmed that the API submission span was the parent of the worker execution span. The Docker monitoring profile configuration also passed validation. Starting the profile under Docker remains a separate environment check.

Prometheus scrapes the API over the internal network. When scraping a standalone API from another trusted process, scope network access and optionally set `EVALARENA_METRICS_TOKEN`. Configure the same bearer token through the scraper's secret storage. Keep metrics access away from the public application route.

When `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is configured, the API and worker export spans to a trusted OTLP HTTP endpoint. Set `OTEL_SERVICE_NAME` per process and use the collector's authentication configuration where required. Payloads and prompt text are excluded. A submitted job stores the API request ID and trace parent, and worker logs include its job ID and linked records when available.

Compose passes the optional endpoint and exporter headers from `.env.compose` and assigns separate service names to the API and worker. Use an endpoint the containers can reach, including the `/v1/traces` path. Keep collector credentials in the ignored environment file.

- A growing broker depth with low worker response count points to an unavailable or busy worker. Check worker logs, job heartbeats, and PostgreSQL status together.
- A queued job with a healthy broker can still be waiting for the dispatcher, a delivery retry deadline, or a worker slot.
- A stale heartbeat triggers recovery. Attempts with a linked persistent output finish without replay. Look up the associated experiment before reconciling a checkpoint.
- A readiness failure points to a dependency check. Compare PostgreSQL and Redis metrics before restarting components.
- HTTP histograms represent the API process since its last start. Duration gauges summarize persisted measurements. Job elapsed time spans from the first claim through completion and can include retry backoff.
