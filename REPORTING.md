# Annotation reporting

Reporting on annotation activity and media coverage, implemented as the
`report_activity` Django management command
(`cvat/apps/engine/reporting.py`). It answers:

1. **How many users are annotating? When?** — users who stored
   annotations in a date range, their daily activity, object counts
   (created/updated/deleted) and working time.
2. **How much footage is annotated?** — the % of task/project frames
   containing at least one annotation, plus job-state breakdown.

Full documentation:
`site/content/en/docs/qa-analytics/annotation-reporting.md`
(published under **QA & Analytics → Annotation reporting**).

## Build and run the local Docker deployment

Prerequisites: Docker with the compose plugin.

```bash
# from this repository root
make build            # docker compose build + pull
make start            # docker compose up -d (server + workers + DB + ClickHouse/Vector)
make health           # manage.py health_check
make setup            # create the admin superuser (interactive)
```

`make start` also layers `components/serverless/docker-compose.serverless.yml`
(serverless automatic annotation); if you don't need nuclio, use plain
`docker compose up -d` as in the installation guide.
To browse over the network instead of localhost: `export CVAT_HOST=<host>`
before starting. Bring everything down with `make stop` (containers) or
`docker compose down`.

The UI is at `http://localhost:8080`.

## Running a report

```bash
# last 30 days, human-readable tables
make report

# a specific date range, as CSV on the host (report.csv)
make report-csv ARGS="--since 2026-11-01 --until 2026-11-30"

# one project, JSON
make report ARGS="--project 42 --format json"

# directly, without make
docker exec -t cvat_server python manage.py report_activity --help
```

Options: `--since`/`--until` (YYYY-MM-DD, UTC; default last 30 days),
`--project`/`--task` (repeatable), `--organization`, `--format text|csv|json`.

Sections: users annotating + daily activity + working time on completed
jobs (ClickHouse), task/project coverage and the user directory with
last-login/last-activity dates (PostgreSQL).

## Running the tests

```bash
make test                                     # full backend unit suite + coverage report
make test TESTS=cvat.apps.engine.tests.test_reporting   # one module
```

`make test` builds the CI test container (SQLite + fakeredis, same as the
`unit_testing` CI job), runs the tests under `coverage`, and prints the
coverage report as the last step.

## Why the two halves behave differently

- **Activity over time** comes from the ClickHouse `events` table
  (server events `create/update/delete:shapes|tracks|tags` and
  `send:working_time`), populated by the Vector + ClickHouse services in
  the default `docker-compose.yml`. Annotation rows in PostgreSQL have
  **no timestamps**, so `--since/--until` only filters this half.
- **Coverage %** is computed from PostgreSQL annotation tables as a
  snapshot of the current state: distinct annotated frames ÷ distinct
  frames addressed by the task's segments (minus deleted frames, minus
  ground-truth jobs). It cannot be re-computed for a past date.

If the ClickHouse/Vector services are not running, activity sections are
skipped with a warning and only the coverage report is produced.
