# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import time

from django.test import TestCase
from rq.job import Job

from cvat.apps.redis_handler.scheduling import drain_scheduled_registries

QUEUE_NAME = "import"


def _queue():
    import django_rq

    return django_rq.get_queue(QUEUE_NAME)


def _make_scheduled_job(job_id: str, score: float) -> None:
    queue = _queue()
    job = Job.create(
        func=time.sleep,
        args=(0,),
        id=job_id,
        origin=QUEUE_NAME,
        connection=queue.connection,
    )
    job.save()
    # Use zadd directly: ScheduledJobRegistry.add() takes a ttl, not a score.
    queue.connection.zadd(queue.scheduled_job_registry.key, {job.id: score})


class DrainScheduledRegistriesTest(TestCase):
    def test_due_jobs_are_requeued(self):
        _make_scheduled_job("drain-due", score=time.time() - 1)

        moved = drain_scheduled_registries()

        self.assertIn("drain-due", moved)
        self.assertIn("drain-due", _queue().get_job_ids())
        self.assertEqual(
            Job.fetch("drain-due", connection=_queue().connection).get_status(),
            "queued",
        )

    def test_future_jobs_are_left_scheduled(self):
        _make_scheduled_job("drain-future", score=time.time() + 3600)

        moved = drain_scheduled_registries()

        self.assertNotIn("drain-future", moved)
        self.assertNotIn("drain-future", _queue().get_job_ids())
