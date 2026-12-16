# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Download WPC coded surface bulletins from the Iowa Environmental Mesonet text archive, one file per month.

Usage:
    uv run scripts/spline_head/fetch_csb.py --out data/csb_raw --start 2013-01 --end 2022-12
"""

import argparse
import datetime
import pathlib
import time
import urllib.parse
import urllib.request

ARCHIVE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"


def month_starts(start: str, end: str) -> list[datetime.date]:
    """Return the first day of each month from ``start`` to ``end`` (both "YYYY-MM", inclusive)."""
    first = datetime.date.fromisoformat(f"{start}-01")
    last = datetime.date.fromisoformat(f"{end}-01")
    months = []
    while first <= last:
        months.append(first)
        first = (first + datetime.timedelta(days=32)).replace(day=1)
    return months


def month_url(month: datetime.date) -> str:
    """Return the archive URL for every ``CODSUS`` bulletin issued in a month."""
    after = (month + datetime.timedelta(days=32)).replace(day=1)
    query = {"pil": "CODSUS", "sdate": f"{month}T00:00Z", "edate": f"{after}T00:00Z", "fmt": "text", "limit": "9999"}
    return f"{ARCHIVE_URL}?{urllib.parse.urlencode(query)}"


def fetch(url: str, tries: int = 5) -> str:
    """Download a URL as text. The archive drops a connection now and then, so a failed try is repeated."""
    request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read().decode("ascii", errors="replace")
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(10.0)
    raise AssertionError("unreachable")


def main() -> None:
    """Download each month that is not on disk yet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--start", required=True, help="First month, YYYY-MM")
    parser.add_argument("--end", required=True, help="Last month, YYYY-MM")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for month in month_starts(args.start, args.end):
        path = args.out / f"{month:%Y-%m}.txt"
        if path.exists():
            continue
        text = fetch(month_url(month))
        path.write_text(text)
        print(f"{month:%Y-%m}: {text.count('ASUS02 KWBC')} high-resolution bulletins", flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
