# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import io
import json
from datetime import datetime, timezone
from unittest import mock

from django.core.management import call_command
from django.test import TestCase

from cvat.apps.engine import reporting
from cvat.apps.engine.models import (
    Data,
    Job,
    JobType,
    Label,
    LabeledImage,
    LabeledShape,
    LabeledTrack,
    Profile,
    Project,
    Segment,
    SegmentType,
    StageChoice,
    StateChoice,
    Task,
    TrackedShape,
)
from cvat.apps.iam.models import User


def make_task(name: str, frame_count: int, *, project: Project | None = None) -> tuple[Task, Label]:
    data = Data.objects.create(size=frame_count, start_frame=0, stop_frame=frame_count - 1)
    task = Task.objects.create(name=name, data=data, project=project)
    label = Label.objects.create(name="obj-" + name, task=task, type="any")
    return task, label


def make_segment(task: Task, start: int, stop: int, *, frames: str = "") -> Segment:
    return Segment.objects.create(
        task=task,
        start_frame=start,
        stop_frame=stop,
        type=SegmentType.SPECIFIC_FRAMES if frames else SegmentType.RANGE,
        frames=frames,
    )


def make_job(segment: Segment, **kwargs) -> Job:
    return Job.objects.create(segment=segment, **kwargs)


def add_shape(job: Job, label: Label, frame: int) -> LabeledShape:
    return LabeledShape.objects.create(
        job=job, label=label, frame=frame, type="rectangle", points=[0, 0, 1, 1]
    )


def add_tracked_shape(track: LabeledTrack, frame: int, *, outside: bool = False) -> TrackedShape:
    return TrackedShape.objects.create(
        track=track, frame=frame, type="rectangle", points=[0, 0, 1, 1], outside=outside
    )


class CoverageStatsTest(TestCase):
    def _single_job_task(self, name: str, frame_count: int) -> tuple[Task, Label, Job]:
        task, label = make_task(name, frame_count)
        segment = make_segment(task, 0, frame_count - 1)
        job = make_job(segment)
        return task, label, job

    def test_coverage_counts_distinct_annotated_frames(self):
        task, label, job = self._single_job_task("cov1", 4)
        add_shape(job, label, 0)
        track = LabeledTrack.objects.create(job=job, label=label, frame=0)
        add_tracked_shape(track, 0)
        add_tracked_shape(track, 1)
        LabeledImage.objects.create(job=job, label=label, frame=2)

        task_rows, _ = reporting.get_coverage_stats(task_ids=[task.id])
        self.assertEqual(len(task_rows), 1)
        row = task_rows[0]
        self.assertEqual(row.total_frames, 4)
        self.assertEqual(row.annotated_frames, 3)
        self.assertAlmostEqual(row.coverage_pct, 75.0)

    def test_deleted_frames_excluded_from_denominator(self):
        task, label, job = self._single_job_task("cov2", 4)
        add_shape(job, label, 0)
        task.data.deleted_frames = [1, 2, 3]
        task.data.save()

        task_rows, _ = reporting.get_coverage_stats(task_ids=[task.id])
        self.assertEqual(task_rows[0].total_frames, 1)
        self.assertEqual(task_rows[0].annotated_frames, 1)
        self.assertAlmostEqual(task_rows[0].coverage_pct, 100.0)

    def test_invisible_tracked_shapes_not_counted(self):
        task, label, job = self._single_job_task("cov3", 4)
        track = LabeledTrack.objects.create(job=job, label=label, frame=3)
        add_tracked_shape(track, 3, outside=True)

        task_rows, _ = reporting.get_coverage_stats(task_ids=[task.id])
        self.assertEqual(task_rows[0].total_frames, 4)
        self.assertEqual(task_rows[0].annotated_frames, 0)

    def test_ground_truth_annotations_excluded(self):
        task, label = make_task("cov4", 4)
        segment = make_segment(task, 0, 3)
        make_job(segment)
        gt_job = make_job(segment, type=JobType.GROUND_TRUTH)
        add_shape(gt_job, label, 3)

        task_rows, _ = reporting.get_coverage_stats(task_ids=[task.id])
        self.assertEqual(task_rows[0].annotated_frames, 0)

    def test_specific_frames_segment_denominator(self):
        task, label = make_task("cov5", 4)
        segment = make_segment(task, 0, 2, frames="0,2")
        job = make_job(segment)
        add_shape(job, label, 0)

        task_rows, _ = reporting.get_coverage_stats(task_ids=[task.id])
        self.assertEqual(task_rows[0].total_frames, 2)
        self.assertEqual(task_rows[0].annotated_frames, 1)
        self.assertAlmostEqual(task_rows[0].coverage_pct, 50.0)

    def test_overlapping_segments_counted_once(self):
        task, label = make_task("cov6", 4)
        # segments [0..2] and [2..3] share frame 2
        make_segment(task, 0, 2)
        make_segment(task, 2, 3)
        job = make_job(Segment.objects.filter(task=task).first())
        add_shape(job, label, 2)

        task_rows, _ = reporting.get_coverage_stats(task_ids=[task.id])
        self.assertEqual(task_rows[0].total_frames, 4)
        self.assertEqual(task_rows[0].annotated_frames, 1)

    def test_job_state_breakdown_and_project_rollup(self):
        project = Project.objects.create(name="rollup")
        task1, label1 = make_task("cov7a", 2, project=project)
        task2, label2 = make_task("cov7b", 2, project=project)
        job1 = make_job(make_segment(task1, 0, 1), state=StateChoice.COMPLETED, stage=StageChoice.ACCEPTANCE)
        job2 = make_job(make_segment(task2, 0, 1), state=StateChoice.IN_PROGRESS)
        add_shape(job1, label1, 0)
        add_shape(job2, label2, 0)

        task_rows, project_rows = reporting.get_coverage_stats(project_ids=[project.id])
        self.assertEqual(len(task_rows), 2)
        by_state = {row.task_id: row.jobs_by_state for row in task_rows}
        self.assertEqual(by_state[task1.id], {StateChoice.COMPLETED.value: 1})
        self.assertEqual(by_state[task2.id], {StateChoice.IN_PROGRESS.value: 1})

        self.assertEqual(len(project_rows), 1)
        rollup = project_rows[0]
        self.assertEqual(rollup.project_name, "rollup")
        self.assertEqual(rollup.tasks_count, 2)
        self.assertEqual(rollup.total_frames, 4)
        self.assertEqual(rollup.annotated_frames, 2)
        self.assertEqual(
            rollup.jobs_by_state, {StateChoice.COMPLETED.value: 1, StateChoice.IN_PROGRESS.value: 1}
        )


class UserDirectoryTest(TestCase):
    def test_directory_lists_login_and_activity_dates(self):
        user = User.objects.create(username="alice", email="a@example.com")
        joined = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        logged_in = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
        active = datetime(2026, 3, 5, tzinfo=timezone.utc)
        user.date_joined = joined
        user.last_login = logged_in
        user.save()
        # A Profile is created automatically for every user; update it.
        Profile.objects.update_or_create(user=user, defaults={"last_activity_date": active})
        User.objects.create(username="bob")  # no profile

        rows = {row.username: row for row in reporting.get_user_directory()}
        self.assertEqual(set(rows), {"alice", "bob"})
        alice = rows["alice"]
        self.assertEqual(alice.email, "a@example.com")
        self.assertTrue(alice.is_active)
        self.assertEqual(alice.date_joined, joined.isoformat())
        self.assertEqual(alice.last_login, logged_in.isoformat())
        self.assertEqual(alice.last_activity_date, active.isoformat())
        self.assertEqual(rows["bob"].last_login, "")
        self.assertEqual(rows["bob"].last_activity_date, "")


class _FakeResult:
    def __init__(self, rows):
        self.result_rows = rows


class _FakeClient:
    def __init__(self, rows):
        self.rows = rows
        self.executed: list[tuple[str, dict]] = []

    def query(self, query, parameters=None):
        self.executed.append((query, parameters))
        return _FakeResult(self.rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ClickHouseQueriesTest(TestCase):
    _SINCE = datetime(2026, 1, 1, tzinfo=timezone.utc)
    _UNTIL = datetime(2026, 2, 1, tzinfo=timezone.utc)

    def test_daily_activity_maps_rows_and_parameters(self):
        client = _FakeClient([(datetime(2026, 1, 15).date(), 3, 10, 2, 1)])
        with mock.patch.object(reporting, "_get_clickhouse_client", return_value=client):
            rows = reporting.get_daily_activity(
                since=self._SINCE, until=self._UNTIL, project_ids=[7], task_ids=[8]
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].day, "2026-01-15")
        self.assertEqual(rows[0].active_users, 3)
        self.assertEqual((rows[0].created, rows[0].updated, rows[0].deleted), (10, 2, 1))
        query, params = client.executed[0]
        self.assertIn("project_id IN {project_id:Array(UInt64)}", query)
        self.assertIn("task_id IN {task_id:Array(UInt64)}", query)
        self.assertEqual(params["project_id"], [7])
        self.assertEqual(params["task_id"], [8])

    def test_user_activity_maps_rows(self):
        client = _FakeClient([(42, "alice", 5, 100, 20, 3, 125.5, datetime(2026, 1, 20, tzinfo=timezone.utc))])
        with mock.patch.object(reporting, "_get_clickhouse_client", return_value=client):
            rows = reporting.get_user_activity(since=self._SINCE, until=self._UNTIL)
        self.assertEqual(len(rows), 1)
        user = rows[0]
        self.assertEqual(user.user_id, 42)
        self.assertEqual(user.user_name, "alice")
        self.assertEqual(user.active_days, 5)
        self.assertEqual(user.working_time_seconds, 125.5)

    def test_completed_jobs_time_restricted_to_completed_jobs(self):
        task, label = make_task("cj1", 4)
        segment = make_segment(task, 0, 3)
        completed = make_job(
            segment, state=StateChoice.COMPLETED, stage=StageChoice.ACCEPTANCE
        )
        make_job(segment, state=StateChoice.NEW)
        make_job(segment, state=StateChoice.COMPLETED, type=JobType.GROUND_TRUTH)

        client = _FakeClient([(42, 'alice', 3600.0)])
        with mock.patch.object(reporting, "_get_clickhouse_client", return_value=client):
            rows, total, jobs_count = reporting.get_completed_jobs_time(
                since=self._SINCE, until=self._UNTIL
            )
        self.assertEqual(jobs_count, 1)
        self.assertEqual(total, 3600.0)
        self.assertEqual(rows[0].user_name, "alice")
        _, params = client.executed[0]
        self.assertEqual(params["job_ids"], [completed.id])

    def test_completed_jobs_time_without_completed_jobs_skips_clickhouse(self):
        task, _ = make_task("cj2", 4)
        make_job(make_segment(task, 0, 3), state=StateChoice.NEW)
        with mock.patch.object(reporting, "_get_clickhouse_client") as get_client:
            rows, total, jobs_count = reporting.get_completed_jobs_time(
                since=self._SINCE, until=self._UNTIL
            )
        self.assertEqual((rows, total, jobs_count), ([], 0.0, 0))
        get_client.assert_not_called()

    def test_clickhouse_unavailable_is_wrapped(self):
        with mock.patch(
            "cvat.apps.engine.reporting.clickhouse_connect.get_client",
            side_effect=ConnectionError("boom"),
        ):
            with self.assertRaises(reporting.ClickHouseUnavailableError):
                reporting.get_daily_activity(since=self._SINCE, until=self._UNTIL)


class ReportCommandTest(TestCase):
    def _seed(self) -> Task:
        project = Project.objects.create(name="cmd-proj")
        task, label = make_task("cmd1", 4, project=project)
        job = make_job(make_segment(task, 0, 3))
        add_shape(job, label, 0)
        User.objects.create(username="carol")
        return task

    def _run(self, task: Task, fmt: str) -> tuple[str, str]:
        # The test environment has no ClickHouse; activity sections must be
        # skipped gracefully while the Postgres sections are produced.
        with mock.patch(
            "cvat.apps.engine.reporting.clickhouse_connect.get_client",
            side_effect=ConnectionError("nope"),
        ):
            out, err = io.StringIO(), io.StringIO()
            call_command(
                "report_activity", "--task", str(task.id), "--format", fmt, stdout=out, stderr=err
            )
        return out.getvalue(), err.getvalue()

    def test_json_output_contains_all_sections(self):
        task = self._seed()
        out, err = self._run(task, "json")
        self.assertIn("Activity report skipped", err)
        report = json.loads(out)
        self.assertIsNone(report["daily_activity"])
        self.assertIsNone(report["user_activity"])
        self.assertEqual(len(report["task_coverage"]), 1)
        self.assertEqual(report["task_coverage"][0]["coverage_pct"], 25.0)
        self.assertEqual(report["user_directory"][0]["username"], "carol")
        self.assertIsNone(report["completed_jobs_time"])

    def test_text_output_renders_postgres_sections(self):
        task = self._seed()
        text, err = self._run(task, "text")
        self.assertIn("Activity report skipped", err)
        self.assertIn("TASK COVERAGE (current snapshot)", text)
        self.assertIn(f"cmd1 (#{task.id})", text)
        self.assertIn("25.0%", text)
        self.assertIn("USERS (directory)", text)
        self.assertIn("carol", text)

    def test_csv_output_has_all_postgres_sections(self):
        task = self._seed()
        csv_text, _err = self._run(task, "csv")
        for marker in ("# task_coverage", "# project_coverage", "# user_directory"):
            self.assertIn(marker, csv_text)
        self.assertIn("cmd1", csv_text)
        self.assertIn(",25.00,", csv_text)
        # ClickHouse sections are absent when the store is unavailable
        self.assertNotIn("# daily_activity", csv_text)
