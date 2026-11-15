import hashlib
import requests
from pathlib import Path
from urllib.parse import urlparse
import time
import re


NSE_BASE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


# --------------------------------------------------------------------------- #
# 1. FETCH
# --------------------------------------------------------------------------- #

def _safe_filename(url: str) -> str:
    name = Path(urlparse(url).path).name or hashlib.sha1(url.encode()).hexdigest()
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)



class NSEClient:

    def __init__(self, cache_dir: Path, timeout: int = 30, delay: float = 1.0):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.timeout = timeout
        self.delay = delay
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._warmed = False

    def _warm_up(self, force: bool = False) -> None:
        # NSE APIs reject requests that lack the cookies set by the homepage.
        if force or not self._warmed:
            self.session.get(NSE_BASE, timeout=self.timeout)
            self._warmed = True

    def get_json(self, path: str, params: dict):
        self._warm_up()
        for attempt in range(3):
            resp = self.session.get(f"{NSE_BASE}{path}", params=params, timeout=self.timeout)
            if resp.status_code == 200:
                time.sleep(self.delay)
                return resp.json()
            if attempt == 2:
                resp.raise_for_status()
                raise requests.HTTPError(f"Unexpected status {resp.status_code} for {path}")
            if resp.status_code in (401, 403):
                self._warm_up(force=True)
            time.sleep(2**attempt)
        raise requests.HTTPError(f"NSE request failed after retries: {path}")

    def download(self, url: str) -> bytes:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        if parsed.scheme != "https" or not (host == "nseindia.com" or host.endswith(".nseindia.com")):
            raise ValueError(f"Refusing to download from untrusted URL: {url}")
        cached = self.cache_dir / _safe_filename(url)
        if cached.exists():
            return cached.read_bytes()
        self._warm_up()
        resp = self.session.get(url, timeout=self.timeout * 5)
        resp.raise_for_status()
        cached.write_bytes(resp.content)
        time.sleep(self.delay)
        return resp.content

    def annual_reports(self, symbol: str) -> list[dict]:
        data = self.get_json("/api/annual-reports", {"index": "equities", "symbol": symbol})
        return data.get("data", []) if isinstance(data, dict) else data

    def financial_results(self, symbol: str, period: str = "Quarterly") -> list[dict]:
        data = self.get_json(
            "/api/corporates-financial-results",
            {"index": "equities", "symbol": symbol, "period": period},
        )
        return data.get("data", []) if isinstance(data, dict) else data
