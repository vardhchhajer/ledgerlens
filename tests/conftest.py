"""Keep API regression tests independent from a developer's local email configuration."""

import os


os.environ["LEDGERLENS_AUTH_REQUIRED"] = "false"
