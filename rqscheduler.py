#!/usr/bin/env python

# This script adds access to the Django env and settings in the default rqscheduler
# implementation. This is required for correct work with CVAT queue settings and
# their access options such as login and password.
#
# It also drains the per-queue scheduled job registries used by RQ itself
# (Queue.enqueue_at() and job retries), which the bundled rq_scheduler ignores.

import argparse
import threading

from rq_scheduler.scripts import rqscheduler

# Required to initialize Django settings correctly
from cvat.asgi import application  # pylint: disable=unused-import
from cvat.apps.redis_handler.scheduling import drain_scheduled_registries


def _drain_loop(interval: float, stop: threading.Event) -> None:
    while not stop.wait(interval):
        drain_scheduled_registries()


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs the CVAT rq scheduler")
    parser.add_argument(
        "-i",
        "--interval",
        default=60.0,
        type=float,
        help="How often to check for jobs to run, in seconds",
    )
    args, _ = parser.parse_known_args()

    stop = threading.Event()
    threading.Thread(target=_drain_loop, args=(args.interval, stop), daemon=True).start()

    try:
        rqscheduler.main()
    finally:
        stop.set()


if __name__ == "__main__":
    main()
