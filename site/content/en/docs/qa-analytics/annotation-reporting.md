---
title: 'Annotation reporting'
linkTitle: 'Annotation reporting'
weight: 7
description: 'Report how many users are annotating, when they work, and what share of the media is annotated.'
---

CVAT can answer two classes of reporting questions:

1. **Who is annotating and when** — the number of users that stored
   annotations per day, how many objects they created/updated/deleted,
   and how long they spent working on jobs.
2. **How much of the media is annotated** — the share of task/project
   frames that contain at least one annotation (coverage), with a
   breakdown of jobs by state.

The `report_activity` management command combines both into one report.
Run it inside the `cvat_server` container (see
{{< ilink "/docs/administration/community/basics/installation" "the installation guide">}}
for building and starting the local Docker deployment):

```bash
docker exec -t cvat_server python manage.py report_activity
```

If you use the repository `Makefile`, the `report` and `report-csv`
targets wrap this command:

```bash
make report ARGS="--since 2026-11-01 --until 2026-11-30"
make report-csv ARGS="--project 42"   # writes report.csv in the current directory
```

## Command options

| Option | Description |
| --- | --- |
| `--since YYYY-MM-DD` | Start of the activity date range (UTC). Default: 30 days ago. |
| `--until YYYY-MM-DD` | End of the activity date range, inclusive (UTC). Default: today. |
| `--project ID` | Limit the report to a project. Repeatable. |
| `--task ID` | Limit the report to a task. Repeatable. |
| `--organization ID` | Limit activity events to an organization. |
| `--format text\|csv\|json` | Output format. Default: `text`. |

Example output (`--format text`):

```text
USERS ANNOTATING (2026-11-01 .. 2026-11-30)
  user       active days  created  updated  deleted  working time  last active
  alice      18           412      130      22       41h05m        2026-11-30T17:02:11
  bob        12           260      55       3        19h48m        2026-11-27T09:14:40

DAILY ACTIVITY (2026-11-01 .. 2026-11-30)
  date        annotating users  created  updated  deleted
  2026-11-02  3                 88       19       4
  ...

TASK COVERAGE (current snapshot)
  task            project  media  frames  annotated  coverage  jobs
  road-0412 (#12)  driving  video  5000    3410       68.2%    completed=2, in progress=3, new=1
```

## What the numbers are based on

The report reads from two stores, and the difference matters when you
interpret a **date range**:

| Section | Store | Date range applies? |
| --- | --- | --- |
| Users / daily activity, working time on completed jobs | ClickHouse `events` table (populated by the Vector + ClickHouse services from the default `docker-compose.yml`) | Yes |
| Task / project coverage | PostgreSQL, current annotation tables | No — snapshot of the present state |
| Users directory (last login / last activity) | PostgreSQL `auth_user` + `engine_profile` | No — current values |

**Activity** is derived from server-side events recorded whenever
annotations are actually stored (`create/update/delete` of `shapes`,
`tracks`, `tags`) and from client-reported working time
(`send:working_time`). A user appears in the report only if they stored
at least one annotation or opened a job within the range.

**Working time on completed jobs** sums the recorded working time of the
range over jobs whose current state is **completed**, per user and total.

**Coverage** per task:

- Denominator: the distinct frames addressed by the task's segments
  (accounts for segment overlap, `frame_filter` step and
  specific-frame segments), minus deleted frames.
- Numerator: the frames that contain at least one visible annotation:
  a shape, an image tag, or a non-`outside` interpolated track point.
- Ground truth jobs are **excluded** from both (they cover only a QA
  subset of frames).

## Limitations

- Annotation rows in PostgreSQL carry no timestamps. A date-range
  coverage figure ("what % was annotated in November") is only
  reconstructible from ClickHouse `create:*` events, and only for data
  created while the events stack was running. If ClickHouse/Vector are
  not deployed, the activity sections of the report are skipped and a
  warning is printed.
- Coverage counts a frame as annotated if it has any annotation; there
  is no notion of "annotated to completion" per frame — use the job
  state breakdown (or job **completed** states) for that.
- Audio interval annotations (`LabeledInterval`) are not counted.

## Running the tests

The repository `Makefile` runs the backend unit tests under coverage and
prints the coverage report at the end:

```bash
make test                                    # the whole cvat.apps suite
make test TESTS=cvat.apps.engine.tests.test_reporting   # a single module
```

The report functionality is covered by
`cvat/apps/engine/tests/test_reporting.py`, the working-time computation
by `cvat/apps/events/tests/test_working_time.py`, and the scheduled-job
drainer by `cvat/apps/redis_handler/tests/test_scheduling.py`.

## Related

- {{< ilink "/docs/qa-analytics/analytics" "Analytics (CVAT Online/Enterprise)">}} —
  richer per-resource analytics dashboards.
- {{< ilink "/docs/api_sdk/api" "Events API">}} — raw event export
  (`POST /api/events/.../export`) for custom analysis.
