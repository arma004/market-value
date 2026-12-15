"""A small, polite HTTP client shared by the downloaders: identifies itself, retries and throttles."""

import threading
import time

import requests

USER_AGENT = "market-value-research/0.1 (personal non-commercial project)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class Client:
    """HTTP client with a fixed user agent, a minimum interval between requests and retries.

    Parameters
    ----------
    min_interval : float
        Minimum number of seconds between two requests across all threads.
    retries : int
        Attempts per request for connection errors and retryable status codes.
    """

    def __init__(self, min_interval: float = 0.05, retries: int = 8) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.min_interval = min_interval
        self.retries = retries
        self._lock = threading.Lock()
        self._next = 0.0

    def _wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.min_interval
        if delay:
            time.sleep(delay)

    def get(self, url: str, **kwargs) -> requests.Response:
        """GET ``url``; returns the response for 2xx and 404, raises after the last failed attempt."""
        for attempt in range(self.retries):
            self._wait()
            try:
                response = self.session.get(url, timeout=60, **kwargs)
            except requests.RequestException:
                if attempt == self.retries - 1:
                    raise
            else:
                if response.status_code not in RETRY_STATUS:
                    if response.status_code != 404:
                        response.raise_for_status()
                    return response
                if attempt == self.retries - 1:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    time.sleep(int(retry_after))
                    continue
            time.sleep(2**attempt)
        raise RuntimeError("unreachable")
