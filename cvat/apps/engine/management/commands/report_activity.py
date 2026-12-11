# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import csv
import io
import json
from datetime import datetime, time, timedelta, timezone

from django.core.management.base import BaseCommand, CommandError

from cvat.apps.engine import reporting


def _parse_date(value: str, *, end_of_day: bool = False) -> datetime:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise CommandError(f"Cannot parse {value!r}: expected a date in YYYY-MM-DD format")
    if end_of_day:
        return datetime.combine(parsed.date(), time.max, tzinfo=timezone.utc)
    return parsed.replace(tzinfo=timezone.utc)


def _format_working_time(seconds: float) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


class Command(BaseCommand):
    help = (
        "Report annotation activity (ClickHouse events) and media coverage "
        "(PostgreSQL snapshot) for projects and tasks."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--since",
            type=str,
            default=None,
            help="Start of the activity date range, YYYY-MM-DD (UTC, default: 30 days ago)",
        )
        parser.add_argument(
            "--until",
            type=str,
            default=None,
            help="End of the activity date range, YYYY-MM-DD inclusive (UTC, default: today)",
        )
        parser.add_argument(
            "--project",
            type=int,
            action="append",
            dest="project_ids",
            metavar="ID",
            help="Limit the report to a project (repeatable)",
        )
        parser.add_argument(
            "--task",
            type=int,
            action="append",
            dest="task_ids",
            metavar="ID",
            help="Limit the report to a task (repeatable)",
        )
        parser.add_argument(
            "--organization",
            type=int,
            dest="organization_id",
            metavar="ID",
            help="Limit activity events to an organization",
        )
        parser.add_argument(
            "--format",
            choices=("text", "csv", "json"),
            default="text",
            help="Output format (default: text)",
        )

    def handle(self, *args, **options):
        since = (
            _parse_date(options["since"])
            if options["since"]
            else datetime.now(timezone.utc) - timedelta(days=30)
        )
        until = _parse_date(options["until"], end_of_day=True) if options["until"] else datetime.now(timezone.utc)
        if since > until:
            raise CommandError("'--since' must not be after '--until'")

        filters = {
            "project_ids": options["project_ids"],
            "task_ids": options["task_ids"],
            "organization_id": options["organization_id"],
        }

        daily = users = completed_time = None
        try:
            daily = reporting.get_daily_activity(since=since, until=until, **filters)
            users = reporting.get_user_activity(since=since, until=until, **filters)
            completed_time = reporting.get_completed_jobs_time(since=since, until=until, **filters)
        except reporting.ClickHouseUnavailableError as ex:
            self.stderr.write(self.style.WARNING(f"Activity report skipped: {ex}"))

        directory = reporting.get_user_directory()

        task_rows, project_rows = reporting.get_coverage_stats(
            project_ids=options["project_ids"], task_ids=options["task_ids"]
        )

        if daily is None and not task_rows and not project_rows and not directory:
            raise CommandError(
                "Nothing to report: ClickHouse is unavailable and no tasks match the filters."
            )

        if options["format"] == "json":
            self.stdout.write(
                json.dumps(
                    reporting.report_as_json(
                        daily, users, task_rows, project_rows, directory, completed_time
                    ),
                    indent=2,
                    default=str,
                )
            )
        elif options["format"] == "csv":
            self._write_csv(daily, users, task_rows, project_rows, directory, completed_time)
        else:
            self._write_text(
                daily, users, task_rows, project_rows, directory, completed_time, since, until
            )

    def _write_text(self, daily, users, task_rows, project_rows, directory, completed_time, since, until) -> None:
        period = f"{since:%Y-%m-%d} .. {until:%Y-%m-%d}"
        if users is not None:
            self.stdout.write(self.style.MIGRATE_HEADING(f"\nUSERS ANNOTATING ({period})"))
            if not users:
                self.stdout.write("  no annotation activity recorded")
            else:
                self._print_table(
                    ("user", "active days", "created", "updated", "deleted", "working time", "last active"),
                    [
                        (
                            u.user_name or f"user#{u.user_id}",
                            str(u.active_days),
                            str(u.created),
                            str(u.updated),
                            str(u.deleted),
                            _format_working_time(u.working_time_seconds),
                            u.last_active[:19],
                        )
                        for u in users
                    ],
                )

        if daily is not None:
            self.stdout.write(self.style.MIGRATE_HEADING(f"\nDAILY ACTIVITY ({period})"))
            if not daily:
                self.stdout.write("  no annotation activity recorded")
            else:
                self._print_table(
                    ("date", "annotating users", "created", "updated", "deleted"),
                    [(d.day, str(d.active_users), str(d.created), str(d.updated), str(d.deleted)) for d in daily],
                )

        self.stdout.write(self.style.MIGRATE_HEADING("\nTASK COVERAGE (current snapshot)"))
        if not task_rows:
            self.stdout.write("  no tasks match the filters")
        else:
            self._print_table(
                ("task", "project", "media", "frames", "annotated", "coverage", "jobs"),
                [
                    (
                        f"{row.task_name} (#{row.task_id})",
                        row.project_name or "-",
                        row.media_type,
                        str(row.total_frames),
                        str(row.annotated_frames),
                        f"{row.coverage_pct:.1f}%",
                        ", ".join(f"{state}={n}" for state, n in sorted(row.jobs_by_state.items())) or "-",
                    )
                    for row in task_rows
                ],
            )

        if project_rows:
            self.stdout.write(self.style.MIGRATE_HEADING("\nPROJECT COVERAGE (current snapshot)"))
            self._print_table(
                ("project", "tasks", "frames", "annotated", "coverage", "jobs"),
                [
                    (
                        f"{row.project_name} (#{row.project_id})",
                        str(row.tasks_count),
                        str(row.total_frames),
                        str(row.annotated_frames),
                        f"{row.coverage_pct:.1f}%",
                        ", ".join(f"{state}={n}" for state, n in sorted(row.jobs_by_state.items())) or "-",
                    )
                    for row in project_rows
                ],
            )

        if completed_time is not None:
            rows, total, jobs_count = completed_time
            self.stdout.write(self.style.MIGRATE_HEADING(f"\nWORKING TIME ON COMPLETED JOBS ({period})"))
            self.stdout.write(
                f"  {jobs_count} completed job(s), total {_format_working_time(total)}"
            )
            if rows:
                self._print_table(
                    ("user", "working time"),
                    [(r.user_name or f"user#{r.user_id}", _format_working_time(r.working_time_seconds)) for r in rows],
                )

        self.stdout.write(self.style.MIGRATE_HEADING("\nUSERS (directory)"))
        if not directory:
            self.stdout.write("  no users")
        else:
            self._print_table(
                ("user", "active", "joined", "last login", "last activity"),
                [
                    (
                        row.username,
                        "yes" if row.is_active else "no",
                        row.date_joined[:10] or "-",
                        row.last_login[:19] or "-",
                        row.last_activity_date[:19] or "-",
                    )
                    for row in directory
                ],
            )

    def _write_csv(self, daily, users, task_rows, project_rows, directory, completed_time) -> None:
        output = io.StringIO()
        writer = csv.writer(output)
        if users is not None:
            writer.writerow(["# user_activity"])
            writer.writerow(
                ["user_id", "user_name", "active_days", "created", "updated", "deleted", "working_time_seconds", "last_active"]
            )
            for u in users:
                writer.writerow(
                    [u.user_id, u.user_name, u.active_days, u.created, u.updated, u.deleted, u.working_time_seconds, u.last_active]
                )
        if daily is not None:
            writer.writerow([])
            writer.writerow(["# daily_activity"])
            writer.writerow(["day", "active_users", "created", "updated", "deleted"])
            for d in daily:
                writer.writerow([d.day, d.active_users, d.created, d.updated, d.deleted])
        if task_rows:
            writer.writerow([])
            writer.writerow(["# task_coverage"])
            writer.writerow(
                ["task_id", "task_name", "project_id", "project_name", "media_type", "total_frames", "annotated_frames", "coverage_pct", "jobs"]
            )
            for row in task_rows:
                writer.writerow(
                    [
                        row.task_id,
                        row.task_name,
                        row.project_id,
                        row.project_name,
                        row.media_type,
                        row.total_frames,
                        row.annotated_frames,
                        f"{row.coverage_pct:.2f}",
                        ";".join(f"{state}={n}" for state, n in sorted(row.jobs_by_state.items())),
                    ]
                )
        if project_rows:
            writer.writerow([])
            writer.writerow(["# project_coverage"])
            writer.writerow(
                ["project_id", "project_name", "tasks", "total_frames", "annotated_frames", "coverage_pct", "jobs"]
            )
            for row in project_rows:
                writer.writerow(
                    [
                        row.project_id,
                        row.project_name,
                        row.tasks_count,
                        row.total_frames,
                        row.annotated_frames,
                        f"{row.coverage_pct:.2f}",
                        ";".join(f"{state}={n}" for state, n in sorted(row.jobs_by_state.items())),
                    ]
                )
        if completed_time is not None:
            rows, total, jobs_count = completed_time
            writer.writerow([])
            writer.writerow(["# completed_jobs_time"])
            writer.writerow(["jobs_count", "total_working_time_seconds"])
            writer.writerow([jobs_count, f"{total:.3f}"])
            writer.writerow(["user_id", "user_name", "working_time_seconds"])
            for row in rows:
                writer.writerow([row.user_id, row.user_name, row.working_time_seconds])
        if directory is not None:
            writer.writerow([])
            writer.writerow(["# user_directory"])
            writer.writerow(
                ["user_id", "username", "email", "is_active", "date_joined", "last_login", "last_activity_date"]
            )
            for row in directory:
                writer.writerow(
                    [
                        row.user_id,
                        row.username,
                        row.email,
                        row.is_active,
                        row.date_joined,
                        row.last_login,
                        row.last_activity_date,
                    ]
                )
        self.stdout.write(output.getvalue())

    def _print_table(self, headers, rows) -> None:
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))
        self.stdout.write(
            "  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
        )
        for row in rows:
            self.stdout.write(
                "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
            )
