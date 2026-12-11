# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import datetime

from django.test import SimpleTestCase

from cvat.apps.events.const import MAX_EVENT_DURATION
from cvat.apps.events.utils import compute_working_time_per_ids


def _event(
    timestamp: datetime.datetime,
    *,
    scope: str = "change:frame",
    duration: int = 0,
    job_id: int | None = None,
    task_id: int | None = None,
    project_id: int | None = None,
) -> dict:
    return {
        "scope": scope,
        "timestamp": timestamp,
        "duration": duration,
        "job_id": job_id,
        "task_id": task_id,
        "project_id": project_id,
    }


class ComputeWorkingTimeTest(SimpleTestCase):
    BASE = datetime.datetime(2026, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    IDS = (10, 20, 30)  # job_id, task_id, project_id

    def _compute(self, *events):
        return compute_working_time_per_ids({"events": list(events), "previous_event": None})

    def test_gap_between_events_is_counted(self):
        result = self._compute(
            _event(self.BASE, **dict(zip(("job_id", "task_id", "project_id"), self.IDS))),
            _event(self.BASE + datetime.timedelta(seconds=45), **dict(zip(("job_id", "task_id", "project_id"), self.IDS))),
        )
        self.assertEqual(result[self.IDS]["value"], datetime.timedelta(seconds=45))

    def test_duration_extends_compressed_scope_event(self):
        # change:frame is a compressed scope: its duration extends the event end
        result = self._compute(
            _event(self.BASE, duration=5000, **dict(zip(("job_id", "task_id", "project_id"), self.IDS))),
        )
        self.assertEqual(result[self.IDS]["value"], datetime.timedelta(seconds=5))

    def test_duration_ignored_for_non_compressed_scope(self):
        result = self._compute(
            _event(self.BASE, scope="user:activity", duration=5000, **dict(zip(("job_id", "task_id", "project_id"), self.IDS))),
        )
        self.assertEqual(result[self.IDS]["value"], datetime.timedelta())

    def test_gap_beyond_max_duration_is_dropped(self):
        result = self._compute(
            _event(self.BASE, **dict(zip(("job_id", "task_id", "project_id"), self.IDS))),
            _event(
                self.BASE + MAX_EVENT_DURATION + datetime.timedelta(seconds=1),
                **dict(zip(("job_id", "task_id", "project_id"), self.IDS)),
            ),
        )
        self.assertEqual(result[self.IDS]["value"], datetime.timedelta())

    def test_time_is_split_per_ids(self):
        result = self._compute(
            _event(self.BASE, job_id=1, task_id=10, project_id=100),
            _event(self.BASE + datetime.timedelta(seconds=10), job_id=1, task_id=10, project_id=100),
            _event(self.BASE + datetime.timedelta(seconds=15), job_id=2, task_id=10, project_id=100),
            _event(self.BASE + datetime.timedelta(seconds=30), job_id=2, task_id=10, project_id=100),
        )
        # gaps are attributed to the ids current at the "previous end" moment:
        # 10s within job 1 + 5s before switching to job 2 are attributed to job 1
        self.assertEqual(result[(1, 10, 100)]["value"], datetime.timedelta(seconds=15))
        self.assertEqual(result[(2, 10, 100)]["value"], datetime.timedelta(seconds=15))

    def test_previous_event_extends_counting(self):
        previous = _event(self.BASE, **dict(zip(("job_id", "task_id", "project_id"), self.IDS)))
        event = _event(self.BASE + datetime.timedelta(seconds=20), **dict(zip(("job_id", "task_id", "project_id"), self.IDS)))
        result = compute_working_time_per_ids({"events": [event], "previous_event": previous})
        self.assertEqual(result[self.IDS]["value"], datetime.timedelta(seconds=20))
