"""Settings for every test: the API's background ERP retry must not start in tests (it would open
the developer's real database). The retry itself is tested by calling it directly."""

import os

os.environ.setdefault("ERP_AUTO_RETRY_ENABLED", "false")
