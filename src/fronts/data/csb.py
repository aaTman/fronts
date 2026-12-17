"""Parse WPC coded surface bulletins into front polylines.

The Weather Prediction Center sends the fronts of each North American surface analysis as text (AWIPS
product ``CODSUS``). The high-resolution bulletin (WMO header ``ASUS02 KWBC``) gives each point as 7 digits:
latitude then west longitude, both in tenths of a degree. The points of a front are kept in the order the
bulletin lists them, because that order carries which side the front symbols go on.

Format notes: https://www.wpc.ncep.noaa.gov/basicwx/read_coded_bull.shtml
"""

import dataclasses
import datetime
import itertools
import re

import numpy as np

FRONT_KEYWORDS: dict[str, str] = {"COLD": "CF", "WARM": "WF", "STNRY": "SF", "OCFNT": "OF", "TROF": "TROF"}

_HEADER_RE = re.compile(r"^ASUS0[12] KWBC", re.MULTILINE)
_VALID_RE = re.compile(r"^VALID (\d{2})(\d{2})(\d{2})Z", re.MULTILINE)
_ISSUED_RE = re.compile(r"^\d{3,4} [AP]M \w+ \w+ (\w{3}) \d{1,2} (\d{4})\s*$", re.MULTILINE)

PressureCenter = tuple[float, float, float]


@dataclasses.dataclass
class FrontLine:
    """One front from a bulletin.

    Attributes:
        front_type: Front type key: "CF", "WF", "SF", "OF" or "TROF".
        lon: Longitudes of the points in bulletin order, degrees east in [-180, 180).
        lat: Latitudes of the points in bulletin order, degrees north.
    """

    front_type: str
    lon: np.ndarray
    lat: np.ndarray


@dataclasses.dataclass
class Bulletin:
    """One coded surface bulletin.

    Attributes:
        valid_time: Time the analysis is valid for (UTC).
        fronts: Fronts and troughs in bulletin order.
        lows: Low centers as (pressure in hPa, longitude, latitude).
        highs: High centers as (pressure in hPa, longitude, latitude).
    """

    valid_time: np.datetime64
    fronts: list[FrontLine]
    lows: list[PressureCenter]
    highs: list[PressureCenter]


def split_products(text: str) -> list[str]:
    """Cut an archive download into bulletins and keep the high-resolution ones.

    Args:
        text: One or more bulletins, each starting with its WMO header line.

    Returns:
        The text of each ``ASUS02 KWBC`` bulletin, from its header to the next header.
    """
    starts = [m.start() for m in _HEADER_RE.finditer(text)] + [len(text)]
    products = [text[a:b] for a, b in itertools.pairwise(starts)]
    return [p for p in products if p.startswith("ASUS02")]


def parse_token(token: str) -> tuple[float, float]:
    """Turn a 7-digit point into (longitude, latitude).

    Args:
        token: Three digits of latitude then four of west longitude, in tenths of a degree.

    Returns:
        Longitude in degrees east in [-180, 180) and latitude in degrees north.

    Raises:
        ValueError: If the token is not 7 digits (the low-resolution bulletin uses 4 or 5).
    """
    if len(token) != 7 or not token.isdigit():
        raise ValueError(f"Point {token!r} is not 7 digits. Only high-resolution bulletins are read.")
    lon = (180.0 - int(token[3:]) / 10) % 360.0 - 180.0
    return round(lon, 1), int(token[:3]) / 10


def valid_time(text: str) -> np.datetime64:
    """Read a bulletin's valid time.

    The ``VALID`` line has no year, so the year comes from the issue line. A bulletin issued in January for
    a December analysis, or the reverse, gets the year before or after.

    Args:
        text: One bulletin.

    Returns:
        The valid time (UTC), to the minute.

    Raises:
        ValueError: If the bulletin has no ``VALID`` line or no issue line.
    """
    valid, issued = _VALID_RE.search(text), _ISSUED_RE.search(text)
    if valid is None or issued is None:
        raise ValueError("Bulletin has no VALID line or no issue line")
    month, day, hour = (int(g) for g in valid.groups())
    issued_month = datetime.datetime.strptime(issued[1], "%b").month
    year = int(issued[2]) + (month == 1 and issued_month == 12) - (month == 12 and issued_month == 1)
    return np.datetime64(datetime.datetime(year, month, day, hour), "m")


def parse_centers(numbers: list[str]) -> list[PressureCenter]:
    """Read the pressure centers of a ``HIGHS`` or ``LOWS`` record.

    Args:
        numbers: The record's numbers. A pressure (3 or 4 digits) comes before its 7-digit point. Some
            bulletins leave a pressure out.

    Returns:
        (pressure in hPa, longitude, latitude) for each point. The pressure is NaN where it is left out.
    """
    centers, pressure = [], np.nan
    for number in numbers:
        if len(number) == 7:
            centers.append((pressure, *parse_token(number)))
            pressure = np.nan
        else:
            pressure = float(number)
    return centers


def parse_bulletin(text: str) -> Bulletin:
    """Parse one high-resolution coded surface bulletin.

    A record starts with a keyword (``HIGHS``, ``LOWS``, ``COLD``, ...) and may run on to lines that start
    with a digit. Words inside a front record that are not points, such as strength, are skipped. Records
    with other keywords are ignored.

    Args:
        text: One bulletin.

    Returns:
        The valid time, fronts and pressure centers.

    Raises:
        ValueError: If a point is not 7 digits, or the valid time is missing.
    """
    bulletin = Bulletin(valid_time(text), [], [], [])
    records: list[list[str]] = []
    for line in text.partition("VALID ")[2].splitlines()[1:]:
        words = line.split()
        if not words or words[0] == "$$":
            continue
        if words[0][0].isdigit() and records:
            records[-1].extend(words)
        else:
            records.append(words)
    for keyword, *words in records:
        numbers = [w for w in words if w.isdigit()]
        if keyword in FRONT_KEYWORDS and numbers:
            lon, lat = zip(*(parse_token(w) for w in numbers), strict=True)
            bulletin.fronts.append(FrontLine(FRONT_KEYWORDS[keyword], np.array(lon), np.array(lat)))
        elif keyword == "HIGHS":
            bulletin.highs.extend(parse_centers(numbers))
        elif keyword == "LOWS":
            bulletin.lows.extend(parse_centers(numbers))
    return bulletin
