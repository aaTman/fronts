"""Read front lines from NOAA PGEN XML analyses, keeping what a line head needs.

Each front is a ``<Line pgenCategory="Front">`` with ``<Point Lat Lon>`` children. The reader keeps the point
order (the analysis tool draws the front symbols on the left of it), the stage (forming or dissipating), and
the ``flipSide`` flag when the file has one (true means the symbols are on the right).
"""

import dataclasses
import pathlib
import re
import xml.etree.ElementTree as ET

import numpy as np

from fronts.data.csb import FrontLine

PGEN_FRONT_TYPES = {
    "COLD_FRONT": "CF",
    "WARM_FRONT": "WF",
    "STATIONARY_FRONT": "SF",
    "OCCLUDED_FRONT": "OF",
    "TROF": "TROF",
}
STAGES = ("FORM", "DISS")
NAME_PATTERNS = (
    re.compile(r"pres_pmsl_(?P<day>\d{8})(?P<hour>\d{2})f000"),
    re.compile(r"^(?P<day>\d{8})_\d{4}_(?P<hour>\d{2})_"),
)


@dataclasses.dataclass
class PgenFront:
    """One front of a PGEN analysis.

    Attributes:
        front: Type and points in file order.
        stage: "FORM" for a forming front, "DISS" for a dissipating one, "" otherwise.
        flip_side: The ``flipSide`` flag, or None when the file has no flag for this front.
    """

    front: FrontLine
    stage: str
    flip_side: bool | None


def valid_time(name: str) -> np.datetime64:
    """Read the valid time out of a PGEN XML file name.

    Args:
        name: File name, like ``pres_pmsl_2019010112f000.xml`` or
            ``20250101_2145_18_MPC_final-anal_OPC_SFC_ANAL.xml`` (date, issue time, valid hour).

    Returns:
        Valid time (UTC) to the hour.

    Raises:
        ValueError: If the name matches neither pattern.
    """
    for pattern in NAME_PATTERNS:
        match = pattern.search(name)
        if match:
            day = match["day"]
            return np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}T{match['hour']}")
    raise ValueError(f"No valid time in file name {name!r}")


def read_fronts(path: pathlib.Path) -> list[PgenFront]:
    """Read the fronts of one PGEN XML file.

    Args:
        path: XML file.

    Returns:
        Fronts of the types in ``PGEN_FRONT_TYPES`` with at least two points, in file order.
    """
    fronts = []
    for line in ET.parse(path).getroot().iter("Line"):
        if line.get("pgenCategory") != "Front":
            continue
        name = line.get("pgenType", "")
        stage = next((s for s in STAGES if name.endswith(f"_{s}")), "")
        front_type = PGEN_FRONT_TYPES.get(name.removesuffix(f"_{stage}"))
        points = line.findall("Point")
        if front_type is None or len(points) < 2:
            continue
        lon = np.array([float(p.get("Lon", "nan")) for p in points])
        lat = np.array([float(p.get("Lat", "nan")) for p in points])
        flip = line.get("flipSide")
        fronts.append(PgenFront(FrontLine(front_type, lon, lat), stage, None if flip is None else flip == "true"))
    return fronts
