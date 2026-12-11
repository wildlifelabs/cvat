# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""
Support for draining the per-queue scheduled job registries maintained by RQ
itself (Queue.enqueue_at() and failed jobs with retry=).

The bundled rq_scheduler only reads its own legacy zset
(rq:scheduler:scheduled_jobs), so jobs in the per-queue registries
(rq:scheduled:<queue>) would never be executed without this.
"""

import logging

logger = logging.getLogger("cvat.rqscheduler")


def drain_scheduled_registries() -> list[str]:
    """
    Requeue jobs whose scheduled time has come in every configured queue's
    scheduled job registry. Returns the ids of the requeued jobs.
    """
    import django_rq
    from django.conf import settings

    moved = []
    for queue_name in settings.RQ_QUEUES:
        try:
            registry = django_rq.get_queue(queue_name).scheduled_job_registry
            job_ids = registry.get_jobs_to_schedule()
        except Exception:
            logger.exception("Failed to inspect the scheduled registry of queue %r", queue_name)
            continue

        for job_id in job_ids:
            try:
                # Raises InvalidJobOperation if another process requeued it first
                registry.requeue(job_id)
            except Exception:
                logger.exception("Failed to requeue scheduled job %s from queue %r", job_id, queue_name)
            else:
                logger.info("Requeued scheduled job %s from queue %r", job_id, queue_name)
                moved.append(job_id)

    return moved
