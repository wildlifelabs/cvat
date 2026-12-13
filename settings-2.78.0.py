# Copyright (C) 2018-2022 Intel Corporation
#
# SPDX-License-Identifier: MIT

# This file is bind-mounted into cvat_server as BOTH
# cvat/settings/development.py and cvat/settings/production.py
# (see docker-compose.yml). It serves the public
# https://anno.pixolut.com deployment behind the Cloudflare tunnel.

# Inherit parent config
from .base import *  # pylint: disable=wildcard-import

import os

from django.core.exceptions import ImproperlyConfigured

# SECURITY WARNING: never serve the Django debug page on the public
# deployment (it leaks tracebacks, settings and SQL).
DEBUG = False

# Host header validation. The Cloudflare tunnel forwards the original Host
# header (CVAT_HOST, e.g. anno.pixolut.com); the localhost entries keep
# in-container and port-forwarded checks (docker exec, 127.0.0.1) working.
ALLOWED_HOSTS = [h for h in (os.getenv("CVAT_HOST", ""), "localhost", "127.0.0.1", "cvat-server") if h]

# Django-sendfile:
# https://github.com/moggers87/django-sendfile2
# SENDFILE_BACKEND = "django_sendfile.backends.development"

# Cross-Origin Resource Sharing settings for CVAT UI
UI_SCHEME = os.environ.get("CVAT_UI_SCHEME", "http")
UI_HOST = os.environ.get("CVAT_UI_HOST", "localhost")
UI_PORT = os.environ.get("CVAT_UI_PORT", 3000)
CORS_ALLOW_CREDENTIALS = True
UI_URL = "{}://{}".format(UI_SCHEME, UI_HOST)

if UI_PORT and UI_PORT != "80":
    UI_URL += ":{}".format(UI_PORT)

# set UI url to redirect to after successful e-mail confirmation
ACCOUNT_EMAIL_CONFIRMATION_ANONYMOUS_REDIRECT_URL = "{}/auth/email-confirmation".format(UI_URL)
ACCOUNT_EMAIL_VERIFICATION_SENT_REDIRECT_URL = "{}/auth/email-verification-sent".format(UI_URL)
INCORRECT_EMAIL_CONFIRMATION_URL = "{}/auth/incorrect-email-confirmation".format(UI_URL)
# IAM_OPA_URL = "http://localhost:8181"
# IAM_OPA_DATA_URL = f"{IAM_OPA_URL}/v1/data"

NUCLIO["HOST"] = os.getenv("CVAT_NUCLIO_HOST", "nuclio")

SENDFILE_BACKEND = "django_sendfile.backends.nginx"
SENDFILE_URL = "/"

# Unrelated to ClamAV: SMOKESCREEN_ENABLED routes OUTBOUND requests (webhooks,
# cloud storage) through an SSRF-blocking proxy at localhost:4750, which is
# not deployed here -- enabling it would break every outbound integration.
# Uploaded datasets/backups are scanned with ClamAV separately: build the
# image with CLAM_AV=yes and set CLAM_AV=yes in the service environment
# (see av_scan_paths in cvat/apps/engine/utils.py and the
# docker-compose.local-cloudflare.yml build args).
SMOKESCREEN_ENABLED = False

# Outgoing e-mail (ProtonMail SMTP, values from .env via compose).
# Fail at startup rather than silently using placeholder credentials when
# SMTP is not configured.
for _required in ("EMAIL_HOST", "EMAIL_HOST_USER", "EMAIL_HOST_PASSWORD"):
    if not os.getenv(_required):
        raise ImproperlyConfigured(
            f"{_required} must be set in the environment (.env) for this deployment"
        )

# NOTE: "backends" is plural -- the previous "backend.smtp" value made every
# e-mail send (signup confirmation etc.) fail at import time of the module.
EMAIL_BACKEND = "django.core.mail.backends.smtp.EmailBackend"
EMAIL_HOST = os.environ["EMAIL_HOST"]
EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587"))
# Case-insensitive, so EMAIL_USE_TLS=true/True/1/yes all enable STARTTLS.
EMAIL_USE_TLS = os.getenv("EMAIL_USE_TLS", "").lower() in ("1", "true", "yes", "on")
EMAIL_HOST_USER = os.environ["EMAIL_HOST_USER"]
EMAIL_HOST_PASSWORD = os.environ["EMAIL_HOST_PASSWORD"]
# Proton requires the From/SERVER_EMAIL address to match the authenticated
# account, otherwise messages are rejected or dropped.
DEFAULT_FROM_EMAIL = EMAIL_HOST_USER
SERVER_EMAIL = EMAIL_HOST_USER

CSRF_TRUSTED_ORIGINS = ["https://anno.pixolut.com"]
CSRF_USE_SESSIONS = False
CSRF_COOKIE_SECURE = True
CSRF_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_SECURE = True
CORS_REPLACE_HTTPS_REFERER = False
CORS_ORIGIN_WHITELIST = ["https://anno.pixolut.com"]
