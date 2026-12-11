# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""
Aggregation queries for annotation activity and media coverage reports.

This module backs the ``report_activity`` management command. Two data
sources are combined:

- Coverage (how much of the media is annotated) is computed from
  PostgreSQL, from the annotation tables. Annotation rows carry no
  timestamps, so coverage is always a snapshot of the current state;
  a date range cannot be applied to it.
- Activity (who annotated and when) is computed from the ClickHouse
  ``events`` table — the same store that the events CSV export reads.
  Annotation write events (``create/update/delete:shapes|tracks|tags``)
  and working-time events (``send:working_time``) are recorded by
  cvat/apps/events. If ClickHouse is not deployed, activity data does
  not exist anywhere and the activity part of the report is unavailable.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Iterable, Sequence

import clickhouse_connect
from django.conf import settings
from django.db.models import Count

from cvat.apps.iam.models import User

from .models import (
    Job,
    JobType,
    LabeledImage,
    LabeledShape,
    Profile,
    Segment,
    StateChoice,
    Task,
    TrackedShape,
)

# Server-side events recorded when annotations are actually stored
# (see cvat/apps/events/handlers.py:handle_annotations_change).
ANNOTATION_CREATION_SCOPES = ("create:shapes", "create:tracks", "create:tags")
ANNOTATION_UPDATE_SCOPES = ("update:shapes", "update:tracks", "update:tags")
ANNOTATION_DELETION_SCOPES = ("delete:shapes", "delete:tracks", "delete:tags")
ACTIVITY_SCOPES = (
    ANNOTATION_CREATION_SCOPES + ANNOTATION_UPDATE_SCOPES + ANNOTATION_DELETION_SCOPES
)

# Working time on jobs, recorded by handle_client_events_push();
# the value is stored in the "duration" column, in milliseconds.
WORKING_TIME_SCOPE = "send:working_time"

# Ground truth jobs annotate only a QA subset of frames, so they are
# excluded from coverage (both numerator and job breakdown).
COVERAGE_JOB_TYPES = (JobType.ANNOTATION, JobType.REPLICA)


class ClickHouseUnavailableError(RuntimeError):
    """Raised when the events store (ClickHouse) cannot be reached."""


@dataclass
class TaskCoverage:
    task_id: int
    task_name: str
    project_id: int | None
    project_name: str
    media_type: str
    total_frames: int
    annotated_frames: int
    jobs_by_state: dict[str, int] = field(default_factory=dict)

    @property
    def coverage_pct(self) -> float:
        return 100 * self.annotated_frames / self.total_frames if self.total_frames else 0.0


@dataclass
class ProjectCoverage:
    project_id: int
    project_name: str
    tasks_count: int
    total_frames: int
    annotated_frames: int
    jobs_by_state: dict[str, int] = field(default_factory=dict)

    @property
    def coverage_pct(self) -> float:
        return 100 * self.annotated_frames / self.total_frames if self.total_frames else 0.0


@dataclass
class DailyActivity:
    day: str
    active_users: int
    created: int
    updated: int
    deleted: int


@dataclass
class UserActivity:
    user_id: int
    user_name: str
    active_days: int
    created: int
    updated: int
    deleted: int
    working_time_seconds: float
    last_active: str


@dataclass
class UserDirectoryRow:
    user_id: int
    username: str
    email: str
    is_active: bool
    date_joined: str
    last_login: str
    last_activity_date: str


@dataclass
class CompletedJobTimeRow:
    user_id: int
    user_name: str
    working_time_seconds: float


def get_coverage_stats(
    *,
    project_ids: Sequence[int] | None = None,
    task_ids: Sequence[int] | None = None,
) -> tuple[list[TaskCoverage], list[ProjectCoverage]]:
    """
    Compute per-task and per-project media coverage from PostgreSQL.

    The denominator for a task is the union of frames covered by its
    segments (this accounts for segment overlap, frame steps and
    SPECIFIC_FRAMES segments), minus deleted frames. The numerator is
    the number of those frames that contain at least one annotation
    from a non-ground-truth job.
    """
    tasks = Task.objects.select_related("data", "project").order_by("id")
    if task_ids is not None:
        tasks = tasks.filter(id__in=task_ids)
    if project_ids is not None:
        tasks = tasks.filter(project_id__in=project_ids)
    tasks = list(tasks)
    found_task_ids = [task.id for task in tasks]
    if not found_task_ids:
        return [], []

    # Denominator: distinct frames addressed by the task segments
    total_frames: dict[int, set[int]] = defaultdict(set)
    for segment in (
        Segment.objects.filter(task_id__in=found_task_ids)
        .select_related("task__data")
        .only("task_id", "type", "start_frame", "stop_frame", "frames")
    ):
        total_frames[segment.task_id].update(segment.frame_set)
    for task in tasks:
        total_frames[task.id] -= set(task.data.deleted_frames or [])

    # Numerator: distinct frames that contain at least one visible
    # annotation. TrackedShape frames are counted only when the shape is
    # visible (outside=False); a track contributes the frames of its
    # visible shapes, not its first keyframe per se.
    annotated_frames: dict[int, set[int]] = defaultdict(set)
    for frame_source in (LabeledImage, LabeledShape):
        rows = (
            frame_source.objects.filter(
                job__type__in=COVERAGE_JOB_TYPES,
                job__segment__task_id__in=found_task_ids,
            )
            .values_list("job__segment__task_id", "frame")
            .distinct()
        )
        for task_id, frame in rows:
            annotated_frames[task_id].add(frame)
    rows = (
        TrackedShape.objects.filter(
            track__job__type__in=COVERAGE_JOB_TYPES,
            track__job__segment__task_id__in=found_task_ids,
            outside=False,
        )
        .values_list("track__job__segment__task_id", "frame")
        .distinct()
    )
    for task_id, frame in rows:
        annotated_frames[task_id].add(frame)

    jobs_by_state: dict[int, dict[str, int]] = defaultdict(dict)
    for row in (
        Job.objects.filter(
            segment__task_id__in=found_task_ids, type__in=COVERAGE_JOB_TYPES
        )
        .values("segment__task_id", "state")
        .annotate(jobs_count=Count("id"))
    ):
        jobs_by_state[row["segment__task_id"]][row["state"]] = row["jobs_count"]

    task_rows = []
    for task in tasks:
        task_total = total_frames.get(task.id, set())
        task_annotated = annotated_frames.get(task.id, set()) & task_total
        task_rows.append(
            TaskCoverage(
                task_id=task.id,
                task_name=task.name,
                project_id=task.project_id,
                project_name=task.project.name if task.project_id else "",
                media_type=task.media_type,
                total_frames=len(task_total),
                annotated_frames=len(task_annotated),
                jobs_by_state=jobs_by_state.get(task.id, {}),
            )
        )

    project_rows = []
    by_project: dict[int, list[TaskCoverage]] = defaultdict(list)
    for row in task_rows:
        if row.project_id is not None:
            by_project[row.project_id].append(row)
    for project_id, rows in sorted(by_project.items()):
        merged_jobs: dict[str, int] = defaultdict(int)
        for row in rows:
            for state, count in row.jobs_by_state.items():
                merged_jobs[state] += count
        project_rows.append(
            ProjectCoverage(
                project_id=project_id,
                project_name=rows[0].project_name,
                tasks_count=len(rows),
                total_frames=sum(row.total_frames for row in rows),
                annotated_frames=sum(row.annotated_frames for row in rows),
                jobs_by_state=dict(merged_jobs),
            )
        )

    return task_rows, project_rows


def _get_clickhouse_client():
    clickhouse_settings = settings.CLICKHOUSE["events"]
    try:
        return clickhouse_connect.get_client(
            host=clickhouse_settings["HOST"],
            database=clickhouse_settings["NAME"],
            port=clickhouse_settings["PORT"],
            username=clickhouse_settings["USER"],
            password=clickhouse_settings["PASSWORD"],
            tz_mode="schema",
        )
    except Exception as ex:
        raise ClickHouseUnavailableError(
            f"Cannot connect to ClickHouse at {clickhouse_settings['HOST']}:"
            f"{clickhouse_settings['PORT']} ({ex}). Activity data is only recorded "
            "when the events stack (Vector + ClickHouse) is deployed."
        ) from ex


def _build_common_query_parts(
    since: datetime,
    until: datetime,
    project_ids: Sequence[int] | None,
    task_ids: Sequence[int] | None,
    organization_id: int | None,
) -> tuple[str, dict]:
    conditions = [
        "timestamp >= {from:DateTime64}",
        "timestamp <= {to:DateTime64}",
        "user_id != 0",
    ]
    params: dict = {"from": since, "to": until}
    for column, value in (
        ("project_id", project_ids),
        ("task_id", task_ids),
        ("org_id", [organization_id] if organization_id is not None else None),
    ):
        if value:
            conditions.append(f"{column} IN {{{column}:Array(UInt64)}}")
            params[column] = list(value)
    return " AND ".join(conditions), params


def get_daily_activity(
    *,
    since: datetime,
    until: datetime,
    project_ids: Sequence[int] | None = None,
    task_ids: Sequence[int] | None = None,
    organization_id: int | None = None,
) -> list[DailyActivity]:
    where, params = _build_common_query_parts(
        since, until, project_ids, task_ids, organization_id
    )
    params["scopes"] = list(ACTIVITY_SCOPES)
    params["creation"] = list(ANNOTATION_CREATION_SCOPES)
    params["updates"] = list(ANNOTATION_UPDATE_SCOPES)
    params["deletions"] = list(ANNOTATION_DELETION_SCOPES)
    query = f"""\
SELECT
    toDate(timestamp) AS day,
    uniqExact(user_id) AS active_users,
    ifNull(sumIf("count", scope IN {{creation:Array(String)}}), 0) AS created,
    ifNull(sumIf("count", scope IN {{updates:Array(String)}}), 0) AS updated,
    ifNull(sumIf("count", scope IN {{deletions:Array(String)}}), 0) AS deleted
FROM events
WHERE {where} AND scope IN {{scopes:Array(String)}}
GROUP BY day
ORDER BY day ASC
"""
    with _get_clickhouse_client() as client:
        result = client.query(query, parameters=params)
    return [
        DailyActivity(
            day=day.isoformat() if hasattr(day, "isoformat") else str(day),
            active_users=active_users,
            created=created,
            updated=updated,
            deleted=deleted,
        )
        for day, active_users, created, updated, deleted in result.result_rows
    ]


def get_user_activity(
    *,
    since: datetime,
    until: datetime,
    project_ids: Sequence[int] | None = None,
    task_ids: Sequence[int] | None = None,
    organization_id: int | None = None,
) -> list[UserActivity]:
    where, params = _build_common_query_parts(
        since, until, project_ids, task_ids, organization_id
    )
    params["scopes"] = list(ACTIVITY_SCOPES) + [WORKING_TIME_SCOPE]
    params["creation"] = list(ANNOTATION_CREATION_SCOPES)
    params["updates"] = list(ANNOTATION_UPDATE_SCOPES)
    params["deletions"] = list(ANNOTATION_DELETION_SCOPES)
    params["working_time_scope"] = WORKING_TIME_SCOPE
    query = f"""\
SELECT
    user_id,
    any(user_name) AS user_name,
    uniqExact(toDate(timestamp)) AS active_days,
    ifNull(sumIf("count", scope IN {{creation:Array(String)}}), 0) AS created,
    ifNull(sumIf("count", scope IN {{updates:Array(String)}}), 0) AS updated,
    ifNull(sumIf("count", scope IN {{deletions:Array(String)}}), 0) AS deleted,
    ifNull(sumIf(duration, scope = {{working_time_scope:String}}), 0) / 1000 AS working_time_seconds,
    max(timestamp) AS last_active
FROM events
WHERE {where} AND scope IN {{scopes:Array(String)}}
GROUP BY user_id
ORDER BY created + updated + deleted DESC, working_time_seconds DESC
"""
    with _get_clickhouse_client() as client:
        result = client.query(query, parameters=params)
    return [
        UserActivity(
            user_id=user_id,
            user_name=user_name or "",
            active_days=active_days,
            created=created,
            updated=updated,
            deleted=deleted,
            working_time_seconds=float(working_time_seconds or 0),
            last_active=(
                last_active.isoformat() if hasattr(last_active, "isoformat") else str(last_active)
            ),
        )
        for (
            user_id,
            user_name,
            active_days,
            created,
            updated,
            deleted,
            working_time_seconds,
            last_active,
        ) in result.result_rows
    ]


def get_user_directory() -> list[UserDirectoryRow]:
    """List all users with their sign-in and activity timestamps (PostgreSQL)."""
    rows = []
    for user in User.objects.select_related("profile").order_by("username"):
        profile = getattr(user, "profile", None)
        rows.append(
            UserDirectoryRow(
                user_id=user.id,
                username=user.username,
                email=user.email or "",
                is_active=user.is_active,
                date_joined=_iso(user.date_joined),
                last_login=_iso(user.last_login),
                last_activity_date=_iso(profile.last_activity_date if profile else None),
            )
        )
    return rows


def _iso(value) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def get_completed_jobs_time(
    *,
    since: datetime,
    until: datetime,
    project_ids: Sequence[int] | None = None,
    task_ids: Sequence[int] | None = None,
    organization_id: int | None = None,
) -> tuple[list[CompletedJobTimeRow], float, int]:
    """
    Total working time (seconds) recorded on jobs that are currently completed.

    Working time comes from ClickHouse "send:working_time" events restricted
    to the completed job ids; the job set comes from PostgreSQL. Returns
    (per-user rows, total seconds, completed jobs count).
    """
    jobs = Job.objects.filter(
        state=StateChoice.COMPLETED, type__in=COVERAGE_JOB_TYPES
    )
    if task_ids is not None:
        jobs = jobs.filter(segment__task_id__in=task_ids)
    if project_ids is not None:
        jobs = jobs.filter(segment__task__project_id__in=project_ids)
    completed_job_ids = sorted(jobs.values_list("id", flat=True))
    if not completed_job_ids:
        return [], 0.0, 0

    where, params = _build_common_query_parts(
        since, until, None, None, organization_id
    )
    params["scope"] = WORKING_TIME_SCOPE

    per_user: dict[int, dict] = {}
    # Chunk to keep the Array(UInt64) parameter bounded
    chunk_size = 1000
    for i in range(0, len(completed_job_ids), chunk_size):
        params["job_ids"] = completed_job_ids[i : i + chunk_size]
        query = f"""\
SELECT
    user_id,
    any(user_name) AS user_name,
    ifNull(sum(duration), 0) / 1000 AS working_time_seconds
FROM events
WHERE {where} AND scope = {{scope:String}} AND job_id IN {{job_ids:Array(UInt64)}}
GROUP BY user_id
"""
        with _get_clickhouse_client() as client:
            result = client.query(query, parameters=params)
        for user_id, user_name, working_time_seconds in result.result_rows:
            entry = per_user.setdefault(
                user_id, {"user_name": user_name or "", "seconds": 0.0}
            )
            entry["seconds"] += float(working_time_seconds or 0)

    rows = [
        CompletedJobTimeRow(
            user_id=user_id,
            user_name=entry["user_name"],
            working_time_seconds=round(entry["seconds"], 3),
        )
        for user_id, entry in per_user.items()
    ]
    rows.sort(key=lambda r: r.working_time_seconds, reverse=True)
    total = sum(r.working_time_seconds for r in rows)
    return rows, total, len(completed_job_ids)


def report_as_json(
    daily: Iterable[DailyActivity] | None,
    users: Iterable[UserActivity] | None,
    task_rows: Iterable[TaskCoverage] | None,
    project_rows: Iterable[ProjectCoverage] | None,
    directory: Iterable[UserDirectoryRow] | None = None,
    completed_time: tuple[list[CompletedJobTimeRow], float, int] | None = None,
) -> dict:
    def _rows(rows):
        if rows is None:
            return None
        out = []
        for row in rows:
            data = asdict(row)
            data["coverage_pct"] = round(row.coverage_pct, 2) if hasattr(row, "coverage_pct") else None
            out.append(data)
        return out

    return {
        "daily_activity": _rows(daily),
        "user_activity": _rows(users),
        "task_coverage": _rows(task_rows),
        "project_coverage": _rows(project_rows),
        "user_directory": _rows(directory),
        "completed_jobs_time": (
            None
            if completed_time is None
            else {
                "jobs_count": completed_time[2],
                "total_working_time_seconds": round(completed_time[1], 3),
                "per_user": [asdict(row) for row in completed_time[0]],
            }
        ),
    }
