"""Reproducible multi-city OSM & procedural SUMO network builders, unregulated compilers, and OD/ped routing.

Builds:
1. Procedural multi-intersection city grids (``grid3x3``, ``grid4x4``) with sidewalks, pedestrian
   crosswalks, 45m dedicated left-turn pockets, dual embedded TLS programs (``programID="0"``
   actuated and ``programID="fixed"`` static cycle), AND 100% signal-free ``unregulated`` variants.
2. Four real-world OpenStreetMap urban networks with 3D building ``.poly.xml`` footprints, sidewalks,
   crosswalks, and both ``regulated`` and 100% signal-free ``unregulated`` (zero traffic lights,
   zero stop signs) topologies:
   - Downtown Palo Alto / University Ave (``palo_alto_clean`` / ``palo_alto_unregulated``)
   - San Francisco Financial District / Market St (``sf_fidi`` / ``sf_fidi_unregulated``)
   - Cambridge Harvard Square (``cambridge_harvard`` / ``cambridge_harvard_unregulated``)
   - Manhattan Greenwich Village (``manhattan_village`` / ``manhattan_village_unregulated``)
3. Deterministic per-``(scenario_id, seed)`` exogenous multi-OD vehicle trips (capacity-weighted
   exponential gravity model + asymmetric rush waves), priority emergency dispatches, and grounded
   SUMO ``<person>``/``<walk>`` crosswalk + jaywalking pedestrian flows.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import gzip
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import sumolib

from ..config import (
    CurbDeliverySpec,
    DEFAULT_VEHICLE_TYPES,
    EmergencyVehicleSpec,
    IncidentSpec,
    ObservationConfig,
    ScenarioConfig,
    WeatherSpec,
    WirelessDropoutBurstSpec,
    build_regime_vehicle_types,
    load_scenario_config,
    save_config_json,
)
from ..contracts import RoadTopology
from ..logging_utils import (
    BackendUnavailableError,
    ConfigValidationError,
    RoutingIntegrityError,
    TopologyIntegrityError,
    get_logger,
)
from .corridors import connection_allows_passenger

PALO_ALTO_BBOX: tuple[float, float, float, float] = (-122.1660, 37.4415, -122.1550, 37.4490)
PALO_ALTO_OSM_API_URL: str = (
    f"https://api.openstreetmap.org/api/0.6/map?"
    f"bbox={PALO_ALTO_BBOX[0]},{PALO_ALTO_BBOX[1]},{PALO_ALTO_BBOX[2]},{PALO_ALTO_BBOX[3]}"
)


@dataclass(frozen=True)
class OsmCitySpec:
    """Bounding box and output stem specification for a real OpenStreetMap urban network."""

    city_id: str
    display_name: str
    bbox: tuple[float, float, float, float]
    net_stem: str
    unregulated_net_stem: str
    poly_stem: str


OSM_CITY_SPECS: dict[str, OsmCitySpec] = {
    "palo_alto": OsmCitySpec(
        city_id="palo_alto",
        display_name="Downtown Palo Alto / University Ave",
        bbox=PALO_ALTO_BBOX,
        net_stem="palo_alto_clean",
        unregulated_net_stem="palo_alto_unregulated",
        poly_stem="palo_alto_buildings",
    ),
    "sf_fidi": OsmCitySpec(
        city_id="sf_fidi",
        display_name="San Francisco Financial District / Market St",
        bbox=(-122.4060, 37.7868, -122.3975, 37.7928),
        net_stem="sf_fidi",
        unregulated_net_stem="sf_fidi_unregulated",
        poly_stem="sf_fidi_buildings",
    ),
    "cambridge_harvard": OsmCitySpec(
        city_id="cambridge_harvard",
        display_name="Cambridge Harvard Square",
        bbox=(-71.1240, 42.3705, -71.1135, 42.3768),
        net_stem="cambridge_harvard",
        unregulated_net_stem="cambridge_harvard_unregulated",
        poly_stem="cambridge_harvard_buildings",
    ),
    "manhattan_village": OsmCitySpec(
        city_id="manhattan_village",
        display_name="Manhattan Greenwich Village",
        bbox=(-74.0060, 40.7300, -73.9975, 40.7360),
        net_stem="manhattan_village",
        unregulated_net_stem="manhattan_village_unregulated",
        poly_stem="manhattan_village_buildings",
    ),
}


def resolve_sumo_bin_dir() -> Path:
    """Locate the native SUMO binary directory from ``eclipse-sumo`` or ``SUMO_HOME`` (fail-loud)."""
    if importlib.util.find_spec("sumo") is not None:
        import sumo  # type: ignore[import-untyped]

        sumo_home = Path(sumo.SUMO_HOME)
        os.environ.setdefault("SUMO_HOME", str(sumo_home))
        bin_dir = sumo_home / "bin"
        if (bin_dir / "sumo").is_file():
            return bin_dir

    env_home = os.environ.get("SUMO_HOME")
    if env_home:
        bin_dir = Path(env_home) / "bin"
        if (bin_dir / "sumo").is_file():
            return bin_dir

    raise BackendUnavailableError(
        "Unable to locate SUMO binaries ('sumo', 'netgenerate', 'netconvert', 'duarouter'); "
        "install eclipse-sumo==1.28.0 or set SUMO_HOME.",
        context={"SUMO_HOME": env_home},
    )


def _run_sumo_cli(cmd: list[str], tool_name: str) -> None:
    """Execute a SUMO CLI tool and raise :class:`TopologyIntegrityError` or :class:`RoutingIntegrityError`."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_cls = RoutingIntegrityError if tool_name == "duarouter" else TopologyIntegrityError
        raise err_cls(
            f"SUMO {tool_name} failed with exit code {proc.returncode}: {proc.stderr.strip()}",
            context={
                "tool": tool_name,
                "returncode": proc.returncode,
                "cmd": cmd,
                "stderr": proc.stderr[-1500:],
                "stdout": proc.stdout[-500:],
            },
        )


def inject_static_fixed_tls_programs(net_xml_path: Path) -> None:
    """Ensure every actuated ``<tlLogic>`` in ``net_xml_path`` has a companion ``programID='fixed'`` static plan."""
    if not net_xml_path.is_file():
        raise TopologyIntegrityError(
            f"Cannot inject static TLS program into missing network XML: {net_xml_path}",
            context={"net_xml_path": str(net_xml_path)},
        )

    tree = ET.parse(net_xml_path)
    root = tree.getroot()

    existing_programs: set[tuple[str, str]] = set()
    for tl in root.findall("tlLogic"):
        existing_programs.add((tl.attrib.get("id", ""), tl.attrib.get("programID", "0")))

    insert_positions: list[tuple[int, ET.Element]] = []
    children = list(root)
    for idx, elem in enumerate(children):
        if elem.tag != "tlLogic":
            continue
        tls_id = elem.attrib.get("id", "")
        prog_id = elem.attrib.get("programID", "0")
        if prog_id != "0" or (tls_id, "fixed") in existing_programs:
            continue

        fixed_elem = copy.deepcopy(elem)
        fixed_elem.attrib["type"] = "static"
        fixed_elem.attrib["programID"] = "fixed"
        for param in list(fixed_elem.findall("param")):
            fixed_elem.remove(param)
        for phase in fixed_elem.findall("phase"):
            phase.attrib.pop("minDur", None)
            phase.attrib.pop("maxDur", None)
            phase.attrib.pop("next", None)
        insert_positions.append((idx + 1, fixed_elem))
        existing_programs.add((tls_id, "fixed"))

    for offset, (pos, fixed_elem) in enumerate(insert_positions):
        root.insert(pos + offset, fixed_elem)

    if insert_positions:
        tmp_path = net_xml_path.parent / f".{net_xml_path.name}.pid{os.getpid()}.tmp"
        tree.write(tmp_path, encoding="utf-8", xml_declaration=True)
        os.replace(tmp_path, net_xml_path)


def compile_unregulated_network(
    regulated_net_xml: Path | str,
    output_unregulated_net_xml: Path | str,
) -> Path:
    """Compile a 100% signal-free & stop-sign-free ``unregulated`` ``.net.xml`` from ``regulated_net_xml``.

    Preserves 1:1 lane geometry, widths, sidewalks, pedestrian crossings, turn radii, and internal
    ``:J`` connection splines while converting every non-dead-end junction to ``type="unregulated"``
    with zero ``<tlLogic>`` and zero stop signs.
    """
    src_path = Path(regulated_net_xml)
    if not src_path.is_file():
        raise TopologyIntegrityError(
            f"Regulated source network XML does not exist: {src_path}",
            context={"regulated_net_xml": str(src_path)},
        )

    bin_dir = resolve_sumo_bin_dir()
    out_path = Path(output_unregulated_net_xml)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sumo_unreg_") as td:
        prefix = Path(td) / "plain"
        _run_sumo_cli(
            [
                str(bin_dir / "netconvert"),
                "-s",
                str(src_path),
                "--plain-output-prefix",
                str(prefix),
                "--no-warnings",
                "true",
            ],
            "netconvert",
        )

        nod_path = Path(f"{prefix}.nod.xml")
        edg_path = Path(f"{prefix}.edg.xml")
        con_path = Path(f"{prefix}.con.xml")
        typ_path = Path(f"{prefix}.typ.xml")

        nod_tree = ET.parse(nod_path)
        for node_el in nod_tree.getroot().findall("node"):
            ntype = node_el.attrib.get("type", "")
            if ntype not in ("dead_end",):
                node_el.attrib["type"] = "unregulated"
            for attr in ("tl", "tlType", "tlLayout", "rightOfWay"):
                node_el.attrib.pop(attr, None)
        nod_tree.write(nod_path, encoding="utf-8", xml_declaration=True)

        con_tree = ET.parse(con_path)
        for conn_el in con_tree.getroot().findall("connection"):
            for attr in ("tl", "linkIndex", "linkIndex2", "pass", "uncontrolled"):
                conn_el.attrib.pop(attr, None)
        con_tree.write(con_path, encoding="utf-8", xml_declaration=True)

        rebuild_cmd = [
            str(bin_dir / "netconvert"),
            "-n",
            str(nod_path),
            "-e",
            str(edg_path),
            "-x",
            str(con_path),
        ]
        if typ_path.is_file():
            rebuild_cmd.extend(["-t", str(typ_path)])
        rebuild_cmd.extend(
            [
                "-o",
                str(out_path),
                "--output.street-names",
                "true",
                "--default.junctions.keep-clear",
                "true",
                "--no-turnarounds",
                "true",
                "--no-warnings",
                "true",
            ]
        )
        _run_sumo_cli(rebuild_cmd, "netconvert")

    # Verify zero traffic lights and zero stop signs in compiled XML
    verify_root = ET.parse(out_path).getroot()
    tl_count = len(verify_root.findall("tlLogic"))
    forbidden_types = {"traffic_light", "traffic_light_unregulated", "traffic_light_right_on_red", "allway_stop", "priority_stop"}
    bad_juncs = [
        j.attrib.get("id", "")
        for j in verify_root.findall("junction")
        if j.attrib.get("type", "") in forbidden_types
    ]
    if tl_count != 0 or bad_juncs:
        raise TopologyIntegrityError(
            f"Unregulated network {out_path} still contains tlLogic={tl_count} or regulated junctions={bad_juncs}.",
            context={"out_path": str(out_path), "tl_count": tl_count, "bad_juncs": bad_juncs},
        )
    return out_path


def build_procedural_grid_network(
    output_net_xml: Path | str,
    *,
    grid_number: int,
    block_length_m: float = 150.0,
    attach_length_m: float = 120.0,
    lanes: int = 2,
    turn_lanes: int = 1,
    turn_lane_length_m: float = 45.0,
    speed_limit_mps: float = 13.89,
    include_pedestrian_infrastructure: bool = True,
    output_unregulated_net_xml: Path | str | None = None,
) -> Path:
    """Build a multi-intersection urban grid with sidewalks, crossings, and dual TLS programs."""
    if grid_number < 2:
        raise ConfigValidationError(
            f"grid_number must be >= 2, got {grid_number}.",
            context={"grid_number": grid_number},
        )
    bin_dir = resolve_sumo_bin_dir()
    out_path = Path(output_net_xml)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sumo_grid_") as td:
        raw_path = Path(td) / "raw_grid.net.xml" if include_pedestrian_infrastructure else out_path
        cmd = [
            str(bin_dir / "netgenerate"),
            "--grid",
            "--grid.number",
            str(grid_number),
            "--grid.length",
            f"{block_length_m:.2f}",
            "--grid.attach-length",
            f"{attach_length_m:.2f}",
            "--default.lanenumber",
            str(lanes),
            "--turn-lanes",
            str(turn_lanes),
            "--turn-lanes.length",
            f"{turn_lane_length_m:.2f}",
            "--default.speed",
            f"{speed_limit_mps:.2f}",
            "--default.junctions.keep-clear",
            "true",
            "-j",
            "traffic_light",
            "--tls.discard-simple",
            "true",
            "--tls.ungroup-signals",
            "true",
            "--tls.default-type",
            "actuated",
            "--tls.min-dur",
            "5",
            "--tls.max-dur",
            "35",
            "--tls.yellow.time",
            "3",
            "--tls.left-green.time",
            "8",
            "--no-turnarounds",
            "true",
            "--output-file",
            str(raw_path),
            "--no-warnings",
            "true",
        ]
        _run_sumo_cli(cmd, "netgenerate")

        if include_pedestrian_infrastructure:
            nc_cmd = [
                str(bin_dir / "netconvert"),
                "-s",
                str(raw_path),
                "-o",
                str(out_path),
                "--sidewalks.guess",
                "true",
                "--sidewalks.guess.min-speed",
                "5.0",
                "--crossings.guess",
                "true",
                "--tls.guess-signals",
                "true",
                "--tls.discard-simple",
                "true",
                "--tls.ungroup-signals",
                "true",
                "--tls.default-type",
                "actuated",
                "--tls.min-dur",
                "5",
                "--tls.max-dur",
                "35",
                "--tls.yellow.time",
                "3",
                "--tls.left-green.time",
                "8",
                "--default.junctions.keep-clear",
                "true",
                "--no-turnarounds",
                "true",
                "--no-warnings",
                "true",
            ]
            _run_sumo_cli(nc_cmd, "netconvert")

    inject_static_fixed_tls_programs(out_path)
    if output_unregulated_net_xml is not None:
        compile_unregulated_network(out_path, output_unregulated_net_xml)
    return out_path


def _download_osm_bbox_bytes(bbox: tuple[float, float, float, float]) -> bytes:
    """Download raw OpenStreetMap XML via OSM v0.6 API with Overpass mirror fallbacks."""
    west, south, east, north = bbox
    osm_api_url = f"https://api.openstreetmap.org/api/0.6/map?bbox={west},{south},{east},{north}"
    overpass_query = f"[out:xml][timeout:60];(node({south},{west},{north},{east});<;>;);out meta;"
    endpoints = [
        (osm_api_url, None),
        ("https://overpass.kumi.systems/api/interpreter", overpass_query),
        ("https://overpass-api.de/api/interpreter", overpass_query),
    ]
    last_exc: Exception | None = None
    for idx, (url, query) in enumerate(endpoints):
        try:
            if query is None:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Stanford-CS238-BN-Vehicle-Swarm/3.0"},
                )
            else:
                body = urllib.parse.urlencode({"data": query}).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"User-Agent": "Stanford-CS238-BN-Vehicle-Swarm/3.0"},
                )
            with urllib.request.urlopen(req, timeout=35) as resp:
                payload = resp.read()
            if len(payload) >= 10_000 and b"<osm" in payload[:1024]:
                return payload
        except (OSError, urllib.error.URLError) as exc:
            last_exc = exc
            _LOGGER.debug("OSM download attempt failed on %s: %s", url, exc)
            if idx == len(endpoints) - 1:
                raise TopologyIntegrityError(
                    f"Failed to download OpenStreetMap extract for bbox={bbox}: {exc}",
                    context={"bbox": list(bbox), "error": str(exc)},
                ) from exc

    raise TopologyIntegrityError(
        f"Failed to download OpenStreetMap extract for bbox={bbox}: {last_exc}",
        context={"bbox": list(bbox), "error": str(last_exc)},
    )


def fetch_or_reuse_osm_extract(
    city_id: str,
    *,
    cache_dir: Path | str | None = None,
    osm_source_path: Path | str | None = None,
    allow_download: bool = True,
) -> bytes:
    """Load raw OpenStreetMap XML bytes from local `.osm.xml` / `.osm.xml.gz` cache or download."""
    if city_id not in OSM_CITY_SPECS:
        raise ConfigValidationError(
            f"Unknown OSM city_id {city_id!r}; expected one of {sorted(OSM_CITY_SPECS)}.",
            context={"city_id": city_id},
        )
    spec = OSM_CITY_SPECS[city_id]

    candidate_paths: list[Path] = []
    if osm_source_path is not None:
        p_exp = Path(osm_source_path)
        candidate_paths.append(p_exp)
        if not str(p_exp).endswith(".gz"):
            candidate_paths.append(Path(f"{p_exp}.gz"))

    resolved_cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(__file__).resolve().parents[2] / "configs" / "networks" / "osm_cache"
    )
    gz_cache = resolved_cache_dir / f"{city_id}.osm.xml.gz"
    xml_cache = resolved_cache_dir / f"{city_id}.osm.xml"
    candidate_paths.extend([gz_cache, xml_cache])
    if city_id == "palo_alto":
        candidate_paths.append(Path("/tmp/sumo_scout_probe/osm_palo_alto/palo_alto_downtown.osm.xml"))

    for cand in candidate_paths:
        if cand.is_file() and cand.stat().st_size > 2_000:
            raw = cand.read_bytes()
            if cand.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
                data = gzip.decompress(raw)
            else:
                data = raw
            if len(data) >= 10_000:
                return data

    if not allow_download:
        raise ConfigValidationError(
            f"Cached OSM extract for {city_id!r} not found at {gz_cache} and allow_download=False.",
            context={"city_id": city_id, "cache_path": str(gz_cache)},
        )

    get_logger("env.network_builder").info(
        "Downloading OpenStreetMap extract for %s (%s)", city_id, spec.display_name
    )
    data = _download_osm_bbox_bytes(spec.bbox)
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_gz = resolved_cache_dir / f".{city_id}.osm.xml.gz.pid{os.getpid()}.tmp"
    tmp_gz.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    os.replace(tmp_gz, gz_cache)
    return data


def fetch_or_reuse_palo_alto_osm(
    osm_cache_path: Path | str,
    *,
    allow_download: bool = True,
) -> Path:
    """Backward-compatible helper writing uncompressed Palo Alto OSM XML to ``osm_cache_path``."""
    target = Path(osm_cache_path)
    if target.is_file() and target.stat().st_size > 10_000:
        return target
    data = fetch_or_reuse_osm_extract(
        "palo_alto",
        osm_source_path=target,
        allow_download=allow_download,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.pid{os.getpid()}.tmp"
    tmp_path.write_bytes(data)
    os.replace(tmp_path, target)
    return target


def _find_border_dead_passenger_stubs(net_xml_path: Path) -> list[str]:
    """Identify bbox-clipped passenger edges that enter an interior junction with zero legal outgoing turns."""
    net = sumolib.net.readNet(str(net_xml_path), withInternal=True)
    pax_edges = {
        e.getID(): e
        for e in net.getEdges()
        if not e.isSpecial() and any(ln.allows("passenger") for ln in e.getLanes())
    }
    bad: list[str] = []
    for eid, edge in sorted(pax_edges.items()):
        out_conns = [
            c
            for tgt, clist in edge.getOutgoing().items()
            if not tgt.isSpecial() and tgt.getID() in pax_edges
            for c in clist
            if c.getDirection() not in ("t", "T") and connection_allows_passenger(c)
        ]
        if out_conns:
            continue
        from_nid = edge.getFromNode().getID()
        to_node = edge.getToNode()
        non_ret_out = [
            oe
            for oe in to_node.getOutgoing()
            if not oe.isSpecial()
            and oe.getID() in pax_edges
            and oe.getToNode().getID() != from_nid
        ]
        if non_ret_out:
            bad.append(eid)
    return bad


def build_osm_city_network(
    city_id: str,
    output_net_xml: Path | str,
    output_poly_xml: Path | str,
    *,
    output_unregulated_net_xml: Path | str | None = None,
    osm_source_xml: Path | str | None = None,
    cache_dir: Path | str | None = None,
    allow_download: bool = True,
) -> tuple[Path, Path]:
    """Compile a real OpenStreetMap city into regulated (+ optional unregulated) ``.net.xml`` & 3D ``.poly.xml``."""
    bin_dir = resolve_sumo_bin_dir()
    net_out = Path(output_net_xml)
    poly_out = Path(output_poly_xml)
    net_out.parent.mkdir(parents=True, exist_ok=True)
    poly_out.parent.mkdir(parents=True, exist_ok=True)

    osm_bytes = fetch_or_reuse_osm_extract(
        city_id,
        cache_dir=cache_dir,
        osm_source_path=osm_source_xml,
        allow_download=allow_download,
    )

    with tempfile.TemporaryDirectory(prefix=f"sumo_osm_{city_id}_") as td:
        osm_file = Path(td) / f"{city_id}.osm.xml"
        osm_file.write_bytes(osm_bytes)

        removed_edges: list[str] = []
        for _ in range(5):
            netconvert_cmd = [
                str(bin_dir / "netconvert"),
                "--osm-files",
                str(osm_file),
                "--output-file",
                str(net_out),
                "--output.street-names",
                "true",
                "--keep-edges.by-type",
                "highway.primary,highway.primary_link,highway.secondary,highway.secondary_link,"
                "highway.tertiary,highway.tertiary_link,highway.residential",
                "--keep-edges.by-vclass",
                "passenger",
                "--keep-edges.components",
                "1",
                "--geometry.remove",
                "true",
                "--roundabouts.guess",
                "true",
                "--ramps.guess",
                "true",
                "--junctions.join",
                "true",
                "--junctions.join-dist",
                "15",
                "--sidewalks.guess",
                "true",
                "--sidewalks.guess.min-speed",
                "5.0",
                "--crossings.guess",
                "true",
                "--tls.guess-signals",
                "true",
                "--tls.discard-simple",
                "true",
                "--tls.ungroup-signals",
                "true",
                "--tls.join",
                "true",
                "--tls.default-type",
                "actuated",
                "--tls.min-dur",
                "5",
                "--tls.max-dur",
                "35",
                "--tls.yellow.time",
                "3",
                "--default.junctions.keep-clear",
                "true",
                "--no-turnarounds",
                "true",
                "--no-warnings",
                "true",
            ]
            if removed_edges:
                netconvert_cmd.extend(["--remove-edges.explicit", ",".join(sorted(set(removed_edges)))])
            _run_sumo_cli(netconvert_cmd, "netconvert")

            new_stubs = _find_border_dead_passenger_stubs(net_out)
            if not new_stubs:
                break
            removed_edges.extend(new_stubs)

        inject_static_fixed_tls_programs(net_out)

        polyconvert_cmd = [
            str(bin_dir / "polyconvert"),
            "--net-file",
            str(net_out),
            "--osm-files",
            str(osm_file),
            "--output-file",
            str(poly_out),
            "--no-warnings",
            "true",
        ]
        _run_sumo_cli(polyconvert_cmd, "polyconvert")

    if output_unregulated_net_xml is not None:
        compile_unregulated_network(net_out, output_unregulated_net_xml)

    return net_out, poly_out


def build_palo_alto_osm_network(
    output_net_xml: Path | str,
    output_poly_xml: Path | str,
    *,
    osm_source_xml: Path | str | None = None,
    allow_download: bool = True,
) -> tuple[Path, Path]:
    """Convert Downtown Palo Alto OSM into ``palo_alto_clean.net.xml`` + 3D building ``.poly.xml``."""
    return build_osm_city_network(
        "palo_alto",
        output_net_xml,
        output_poly_xml,
        osm_source_xml=osm_source_xml,
        allow_download=allow_download,
    )


def _deterministic_scenario_salt(scenario_id: str, network_id: str) -> int:
    digest = hashlib.sha256(f"{scenario_id}:{network_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _edge_capacity_weight(edge: sumolib.net.edge.Edge) -> float:
    pax_lanes = sum(1 for ln in edge.getLanes() if ln.allows("passenger"))
    return max(1.0, float(pax_lanes) * float(edge.getSpeed()))


def _build_vtype_attrib(vt: object, step_length_s: float) -> dict[str, str]:
    from ..config import VehicleTypeSpec

    assert isinstance(vt, VehicleTypeSpec)
    act_step = max(step_length_s, round(vt.action_step_length_s / step_length_s) * step_length_s)
    attrs: dict[str, str] = {
        "id": vt.vtype_id,
        "carFollowModel": vt.car_follow_model,
        "laneChangeModel": vt.lane_change_model,
        "length": f"{vt.length_m:.2f}",
        "width": f"{vt.width_m:.2f}",
        "minGap": f"{vt.min_gap_m:.2f}",
        "tau": f"{vt.tau_s:.2f}",
        "accel": f"{vt.accel_mps2:.2f}",
        "decel": f"{vt.decel_mps2:.2f}",
        "emergencyDecel": f"{vt.emergency_decel_mps2:.2f}",
        "maxSpeed": f"{vt.max_speed_mps:.2f}",
        "speedFactor": f"{vt.speed_factor:.3f}",
        "speedDev": f"{vt.speed_dev:.3f}",
        "actionStepLength": f"{act_step:.4f}",
        "lcCooperative": f"{vt.lc_cooperative:.3f}",
        "mass": f"{vt.mass_kg:.1f}",
    }
    if vt.car_follow_model != "IDM" or vt.imperfection_sigma > 0.0:
        attrs["sigma"] = f"{vt.imperfection_sigma:.3f}"
    if vt.is_emergency:
        attrs["vClass"] = "emergency"
        attrs["guiShape"] = "emergency"
        attrs["jmDriveAfterRedTime"] = "300.0"
    elif "bus" in vt.vtype_id:
        attrs["vClass"] = "bus"
        attrs["guiShape"] = "bus"
    elif "van" in vt.vtype_id or "delivery" in vt.vtype_id:
        attrs["guiShape"] = "delivery"
    return attrs


def generate_episode_routes(
    scenario: ScenarioConfig,
    seed: int,
    output_dir: Path | str,
    *,
    topology: RoadTopology | None = None,
    repo_root: Path | str | None = None,
) -> tuple[Path, dict[str, float]]:
    """Generate deterministic multi-OD ``.rou.xml`` (vehicles + emergency + peds) and ``scheduled_departs``.

    Vehicles and pedestrians are injected across ``[0.0, scenario.cohort_end_s)``, followed by
    ``drain_duration_s`` with zero new injections. RNG streams depend strictly on ``(scenario, seed)``
    so all policies evaluated on the same ``seed`` face bit-identical exogenous arrivals.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigValidationError(
            f"Episode seed must be a non-negative integer, got {seed!r}.",
            context={"seed": repr(seed)},
        )

    net_path, _ = scenario.resolve_paths(repo_root=repo_root, must_exist=True)
    bin_dir = resolve_sumo_bin_dir()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net = sumolib.net.readNet(str(net_path))
    normal_edges = [e for e in net.getEdges() if not e.isSpecial() and e.allows("passenger")]
    if not normal_edges:
        raise TopologyIntegrityError(
            f"Network {net_path} has zero passenger-drivable edges.",
            context={"net_xml_path": str(net_path)},
        )
    edge_map = {e.getID(): e for e in normal_edges}

    if topology is not None:
        entry_corridors = [c for c in topology.corridors.values() if c.is_entry_fringe]
        exit_corridors = [c for c in topology.corridors.values() if c.is_exit_fringe]
        entry_edges = [edge_map[c.edges[0]] for c in entry_corridors if c.edges[0] in edge_map]
        exit_edges = [edge_map[c.edges[-1]] for c in exit_corridors if c.edges[-1] in edge_map]
    else:
        entry_edges = [
            e
            for e in normal_edges
            if len([ie for ie in e.getFromNode().getIncoming() if not ie.isSpecial()]) == 0
        ]
        exit_edges = [
            e
            for e in normal_edges
            if len([oe for oe in e.getToNode().getOutgoing() if not oe.isSpecial()]) == 0
        ]

    long_edges = [e for e in normal_edges if e.getLength() >= 35.0]
    if len(entry_edges) < 8:
        entry_edges = long_edges if len(long_edges) >= 4 else normal_edges
    if len(exit_edges) < 8:
        exit_edges = long_edges if len(long_edges) >= 4 else normal_edges

    xs = [n.getCoord()[0] for n in net.getNodes()]
    ys = [n.getCoord()[1] for n in net.getNodes()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    mean_net_speed = max(5.0, float(np.mean([e.getSpeed() for e in normal_edges])))

    sw_origins = [
        e
        for e in entry_edges
        if (e.getFromNode().getCoord()[0] - min_x) / span_x <= 0.42
        or (e.getFromNode().getCoord()[1] - min_y) / span_y <= 0.42
    ]
    ne_destinations = [
        e
        for e in exit_edges
        if (e.getToNode().getCoord()[0] - min_x) / span_x >= 0.58
        or (e.getToNode().getCoord()[1] - min_y) / span_y >= 0.58
    ]
    if not sw_origins:
        sw_origins = entry_edges
    if not ne_destinations:
        ne_destinations = exit_edges

    salt = _deterministic_scenario_salt(scenario.scenario_id, scenario.network_id)
    rng = np.random.default_rng(np.random.SeedSequence([seed, salt, 701]))
    ped_rng = np.random.default_rng(np.random.SeedSequence([seed, salt, 709]))

    vtypes = list(scenario.vehicle_types)
    vtype_by_id = {vt.vtype_id: vt for vt in vtypes}
    shares = np.array([vt.share for vt in vtypes], dtype=np.float64)
    shares /= shares.sum()

    # Pre-register all canonical AV, human, and emergency vTypes so live God-Mode mix mutations succeed instantaneously
    from ..config import HUMAN_DRIVER_VEHICLE_TYPES, PURE_AV_VEHICLE_TYPES

    for canon_vt in (*PURE_AV_VEHICLE_TYPES, *HUMAN_DRIVER_VEHICLE_TYPES):
        if canon_vt.vtype_id not in vtype_by_id:
            vtype_by_id[canon_vt.vtype_id] = canon_vt
    for em_spec in scenario.emergency_vehicles:
        if em_spec.vtype_id not in vtype_by_id:
            em_default = next(vt for vt in PURE_AV_VEHICLE_TYPES if vt.is_emergency)
            vtype_by_id[em_spec.vtype_id] = copy.replace(
                em_default, vtype_id=em_spec.vtype_id, max_speed_mps=em_spec.max_speed_mps
            )

    vtype_attribs_map: dict[str, dict[str, str]] = {
        vid_t: _build_vtype_attrib(vt_obj, scenario.step_length_s)
        for vid_t, vt_obj in vtype_by_id.items()
    }
    van_ref = vtype_by_id.get("av_delivery_van", vtypes[0])
    curb_van_attrs = _build_vtype_attrib(van_ref, scenario.step_length_s)
    curb_van_attrs["id"] = "curb_parked_van"
    curb_van_attrs["vClass"] = "delivery"
    curb_van_attrs["guiShape"] = "delivery"
    vtype_attribs_map["curb_parked_van"] = curb_van_attrs

    ped_cfg = scenario.pedestrian
    has_peds = scenario.pedestrian_rate_per_min > 0.0
    vtype_attribs_map["ped_compliant"] = {
        "id": "ped_compliant",
        "vClass": "pedestrian",
        "length": f"{ped_cfg.length_m:.2f}",
        "width": f"{ped_cfg.width_m:.2f}",
        "minGap": f"{ped_cfg.min_gap_m:.2f}",
        "desiredMaxSpeed": f"{ped_cfg.walk_speed_mean_mps:.2f}",
        "maxSpeed": f"{ped_cfg.walk_speed_max_mps:.2f}",
    }
    jw_mean = ped_cfg.walk_speed_mean_mps * ped_cfg.jaywalk_speed_multiplier
    jw_max = ped_cfg.walk_speed_max_mps * ped_cfg.jaywalk_speed_multiplier
    vtype_attribs_map["ped_jaywalk"] = {
        "id": "ped_jaywalk",
        "vClass": "pedestrian",
        "length": f"{ped_cfg.length_m:.2f}",
        "width": f"{ped_cfg.width_m:.2f}",
        "minGap": f"{ped_cfg.min_gap_m:.2f}",
        "desiredMaxSpeed": f"{jw_mean:.2f}",
        "maxSpeed": f"{jw_max:.2f}",
        "jmDriveAfterRedTime": "1000.0",
        "jmIgnoreFoeProb": "0.85",
        "jmIgnoreFoeSpeed": "12.0",
    }

    routes_root = ET.Element("routes")
    for vt_attrs in vtype_attribs_map.values():
        ET.SubElement(routes_root, "vType", **vt_attrs)

    horizon_s = scenario.cohort_end_s
    rate = scenario.demand_rate_veh_per_s
    min_dist = scenario.min_od_euclidean_dist_m
    grav_beta = scenario.od_gravity_beta_per_s

    origin_weights_entry = np.array([_edge_capacity_weight(e) for e in entry_edges], dtype=np.float64)
    origin_weights_entry /= origin_weights_entry.sum()
    origin_weights_sw = np.array([_edge_capacity_weight(e) for e in sw_origins], dtype=np.float64)
    origin_weights_sw /= origin_weights_sw.sum()

    depart_elements: list[tuple[float, str, ET.Element]] = []
    t_now = 0.0
    trip_counter = 0

    while t_now < horizon_s:
        t_now += float(rng.exponential(1.0 / rate))
        if t_now >= horizon_s:
            break

        use_wave = scenario.asymmetric_rush_wave and (float(rng.random()) < scenario.asymmetric_wave_fraction)
        origin_pool = sw_origins if use_wave else entry_edges
        o_probs = origin_weights_sw if use_wave else origin_weights_entry
        dest_pool = ne_destinations if use_wave else exit_edges

        if grav_beta > 0.0:
            src_edge = origin_pool[int(rng.choice(len(origin_pool), p=o_probs))]
        else:
            src_edge = origin_pool[int(rng.integers(len(origin_pool)))]
        sx, sy = src_edge.getFromNode().getCoord()

        valid_dsts = [
            e
            for e in dest_pool
            if e.getID() != src_edge.getID()
            and e.getToNode().getID() != src_edge.getFromNode().getID()
            and math.hypot(e.getToNode().getCoord()[0] - sx, e.getToNode().getCoord()[1] - sy) >= min_dist
        ]
        if not valid_dsts:
            valid_dsts = [
                e
                for e in exit_edges
                if e.getID() != src_edge.getID() and e.getToNode().getID() != src_edge.getFromNode().getID()
            ]
        if not valid_dsts:
            raise RoutingIntegrityError(
                f"No valid destination edge reachable from origin {src_edge.getID()!r} in {scenario.scenario_id!r}.",
                context={"origin_edge": src_edge.getID(), "scenario_id": scenario.scenario_id},
            )

        if grav_beta > 0.0 and len(valid_dsts) > 1:
            d_weights = np.array(
                [
                    _edge_capacity_weight(de)
                    * math.exp(
                        -grav_beta
                        * (
                            1.25
                            * math.hypot(de.getToNode().getCoord()[0] - sx, de.getToNode().getCoord()[1] - sy)
                            / mean_net_speed
                        )
                    )
                    for de in valid_dsts
                ],
                dtype=np.float64,
            )
            w_sum = float(d_weights.sum())
            if w_sum > 1e-12:
                dst_edge = valid_dsts[int(rng.choice(len(valid_dsts), p=d_weights / w_sum))]
            else:
                dst_edge = valid_dsts[int(rng.integers(len(valid_dsts)))]
        else:
            dst_edge = valid_dsts[int(rng.integers(len(valid_dsts)))]

        vt_spec = vtypes[int(rng.choice(len(vtypes), p=shares))]
        veh_id = f"veh_{trip_counter:04d}"
        depart_t = round(t_now, 2)

        trip_el = ET.Element(
            "trip",
            id=veh_id,
            type=vt_spec.vtype_id,
            depart=f"{depart_t:.2f}",
            departLane="best",
            departSpeed="max",
        )
        trip_el.set("from", src_edge.getID())
        trip_el.set("to", dst_edge.getID())
        depart_elements.append((depart_t, veh_id, trip_el))
        trip_counter += 1

    # Inject scheduled priority emergency vehicles
    for em_idx, em_spec in enumerate(scenario.emergency_vehicles):
        em_id = f"emerg_{em_idx:04d}"
        em_dep = round(float(em_spec.depart_time_s), 2)
        src_e = edge_map.get(em_spec.from_edge_id) if em_spec.from_edge_id else sw_origins[em_idx % len(sw_origins)]
        if src_e is None:
            raise TopologyIntegrityError(
                f"EmergencyVehicleSpec[{em_idx}] from_edge_id={em_spec.from_edge_id!r} missing from network.",
                context={"scenario_id": scenario.scenario_id, "from_edge_id": em_spec.from_edge_id},
            )
        dst_e = edge_map.get(em_spec.to_edge_id) if em_spec.to_edge_id else None
        if dst_e is None or dst_e.getID() == src_e.getID():
            sx_e, sy_e = src_e.getFromNode().getCoord()
            far_cands = sorted(
                [e for e in ne_destinations if e.getID() != src_e.getID()],
                key=lambda e: math.hypot(e.getToNode().getCoord()[0] - sx_e, e.getToNode().getCoord()[1] - sy_e),
                reverse=True,
            )
            dst_e = far_cands[0] if far_cands else exit_edges[0]

        em_el = ET.Element(
            "trip",
            id=em_id,
            type=em_spec.vtype_id,
            depart=f"{em_dep:.2f}",
            departLane="best",
            departSpeed="max",
        )
        em_el.set("from", src_e.getID())
        em_el.set("to", dst_e.getID())
        depart_elements.append((em_dep, em_id, em_el))

    # Inject empirically grounded SUMO <person><walk/></person> crosswalk & jaywalking flows
    ped_walk_speeds: dict[str, float] = {}
    if has_peds:
        ped_edges = [
            e
            for e in net.getEdges()
            if not e.isSpecial() and e.allows("pedestrian") and e.getLength() >= 20.0
        ]
        if len(ped_edges) >= 2:
            ped_rate_s = scenario.pedestrian_rate_per_min / 60.0
            t_ped = 0.0
            ped_counter = 0
            while t_ped < horizon_s:
                t_ped += float(ped_rng.exponential(1.0 / ped_rate_s))
                if t_ped >= horizon_s:
                    break
                p_src = ped_edges[int(ped_rng.integers(len(ped_edges)))]
                px, py = p_src.getToNode().getCoord()
                # Pick nearby block across 1-3 intersections (60m - 280m walk) so pedestrians actively use crosswalks
                near_ped_dsts = [
                    e
                    for e in ped_edges
                    if e.getID() != p_src.getID()
                    and 55.0
                    <= math.hypot(e.getFromNode().getCoord()[0] - px, e.getFromNode().getCoord()[1] - py)
                    <= 280.0
                ]
                if not near_ped_dsts:
                    near_ped_dsts = [e for e in ped_edges if e.getID() != p_src.getID()]
                p_dst = near_ped_dsts[int(ped_rng.integers(len(near_ped_dsts)))]

                is_jw = float(ped_rng.random()) < scenario.jaywalk_prob
                base_v = float(
                    np.clip(
                        ped_rng.normal(ped_cfg.walk_speed_mean_mps, ped_cfg.walk_speed_std_mps),
                        ped_cfg.walk_speed_min_mps,
                        ped_cfg.walk_speed_max_mps,
                    )
                )
                walk_v = base_v * (ped_cfg.jaywalk_speed_multiplier if is_jw else 1.0)
                ped_id = f"ped_jw_{ped_counter:04d}" if is_jw else f"ped_{ped_counter:04d}"
                p_dep = round(t_ped, 2)
                ped_walk_speeds[ped_id] = walk_v

                p_el = ET.Element(
                    "person",
                    id=ped_id,
                    type="ped_jaywalk" if is_jw else "ped_compliant",
                    depart=f"{p_dep:.2f}",
                )
                w_el = ET.SubElement(p_el, "walk")
                w_el.set("from", p_src.getID())
                w_el.set("to", p_dst.getID())
                depart_elements.append((p_dep, ped_id, p_el))
                ped_counter += 1

    # SUMO strictly requires trips/persons sorted monotonically by departure timestamp
    depart_elements.sort(key=lambda item: (item[0], item[1]))
    for _, _, el in depart_elements:
        routes_root.append(el)

    trips_path = out_dir / f"{scenario.scenario_id}_seed{seed}.trips.xml"
    rou_path = out_dir / f"{scenario.scenario_id}_seed{seed}.rou.xml"
    ET.ElementTree(routes_root).write(trips_path, encoding="utf-8", xml_declaration=True)

    duarouter_seed = int((seed + (zlib.crc32(scenario.scenario_id.encode("utf-8")) & 0xFFFF)) & 0x7FFFFFFF)
    duarouter_cmd = [
        str(bin_dir / "duarouter"),
        "--net-file",
        str(net_path),
        "--route-files",
        str(trips_path),
        "--output-file",
        str(rou_path),
        "--remove-loops",
        "true",
        "--ignore-errors",
        "true",
        "--seed",
        str(duarouter_seed),
        "--no-warnings",
        "true",
    ]
    _run_sumo_cli(duarouter_cmd, "duarouter")

    if not rou_path.is_file():
        raise RoutingIntegrityError(
            f"duarouter did not produce output route file {rou_path}.",
            context={"rou_path": str(rou_path)},
        )

    routed_tree = ET.parse(rou_path)
    routed_root = routed_tree.getroot()

    # Hoist all vType definitions to the top of <routes> (duarouter scatters vTypes inline before first use,
    # and overwrites pedestrian maxSpeed=10.44 while stripping junction-model attrs).
    preserved_extra_vtypes: list[dict[str, str]] = []
    for vt_el in list(routed_root.findall("vType")):
        vid_t = vt_el.attrib.get("id", "")
        if vid_t and vid_t not in vtype_attribs_map:
            preserved_extra_vtypes.append(dict(vt_el.attrib))
        routed_root.remove(vt_el)
    for extra_attrs in reversed(preserved_extra_vtypes):
        routed_root.insert(0, ET.Element("vType", **extra_attrs))
    for vt_attrs in reversed(list(vtype_attribs_map.values())):
        routed_root.insert(0, ET.Element("vType", **vt_attrs))

    for pr_el in routed_root.findall("person"):
        pid = pr_el.attrib.get("id", "")
        if pid in ped_walk_speeds:
            for wk_el in pr_el.findall("walk"):
                wk_el.attrib["speed"] = f"{ped_walk_speeds[pid]:.3f}"

    routed_tree.write(rou_path, encoding="utf-8", xml_declaration=True)

    scheduled_departs: dict[str, float] = {}
    for veh_elem in routed_root.findall("vehicle"):
        vid = veh_elem.attrib["id"]
        scheduled_departs[vid] = float(veh_elem.attrib["depart"])

    if len(scheduled_departs) == 0:
        raise RoutingIntegrityError(
            f"Zero valid connected vehicle routes generated for scenario={scenario.scenario_id!r}, seed={seed}.",
            context={"scenario_id": scenario.scenario_id, "seed": seed, "attempted_trips": trip_counter},
        )

    return rou_path, scheduled_departs


def default_scenario_configs() -> dict[str, ScenarioConfig]:
    """Return canonical + multi-city OSM + regulated/unregulated + 3-regime :class:`ScenarioConfig` specs."""
    return {
        # --- 5 Original Canonical Scenarios (100% Backward Compatible) ---
        "grid3x3_nominal": ScenarioConfig(
            scenario_id="grid3x3_nominal",
            network_id="grid3x3",
            net_xml_path="configs/networks/grid3x3.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="regulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=180.0,
            demand_rate_veh_per_s=1.25,
            asymmetric_rush_wave=False,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            incidents=(),
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "grid3x3_rush_asymmetric": ScenarioConfig(
            scenario_id="grid3x3_rush_asymmetric",
            network_id="grid3x3",
            net_xml_path="configs/networks/grid3x3.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="regulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=210.0,
            demand_rate_veh_per_s=2.10,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.60,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            incidents=(),
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "grid3x3_noisy_dropout": ScenarioConfig(
            scenario_id="grid3x3_noisy_dropout",
            network_id="grid3x3",
            net_xml_path="configs/networks/grid3x3.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="regulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=210.0,
            demand_rate_veh_per_s=1.95,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            incidents=(),
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(
                radar_range_m=85.0,
                pos_noise_std_m=3.0,
                speed_noise_std_mps=1.125,
                sensor_dropout_prob=0.35,
                turn_sensor_accuracy=0.68,
                v2x_pos_noise_std_m=0.50,
                v2x_speed_noise_std_mps=0.20,
                v2x_turn_accuracy=0.94,
                v2x_dropout_prob=0.40,
                v2x_max_delay_steps=3,
                v2x_budget_per_step=6,
                v2x_poll_cooldown_s=1.0,
                kalman_process_pos_var=0.80,
                kalman_process_vel_var=1.40,
                intent_forgetting_rate=0.05,
                v2x_ge_enabled=True,
            ),
        ),
        "grid4x4_incident": ScenarioConfig(
            scenario_id="grid4x4_incident",
            network_id="grid4x4",
            net_xml_path="configs/networks/grid4x4.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="regulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=2.85,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.60,
            min_od_euclidean_dist_m=280.0,
            is_ood_regime=True,
            incidents=(
                IncidentSpec(
                    edge_ids=("B1C1", "B2C2"),
                    start_time_s=120.0,
                    end_time_s=260.0,
                    closed_lane_indices=(0,),
                    reduced_speed_mps=4.5,
                ),
            ),
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "osm_palo_alto_rush": ScenarioConfig(
            scenario_id="osm_palo_alto_rush",
            network_id="palo_alto_clean",
            net_xml_path="configs/networks/palo_alto_clean.net.xml",
            poly_xml_path="configs/networks/palo_alto_buildings.poly.xml",
            city_name="palo_alto",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="regulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.55,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=280.0,
            is_ood_regime=True,
            incidents=(),
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        # --- Signal-Free Unregulated & Multi-City 3-Regime Scenarios ---
        "grid3x3_unregulated_weave": ScenarioConfig(
            scenario_id="grid3x3_unregulated_weave",
            network_id="grid3x3_unregulated",
            net_xml_path="configs/networks/grid3x3_unregulated.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="unregulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=180.0,
            demand_rate_veh_per_s=1.80,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.58,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "grid3x3_unregulated_peds": ScenarioConfig(
            scenario_id="grid3x3_unregulated_peds",
            network_id="grid3x3_unregulated",
            net_xml_path="configs/networks/grid3x3_unregulated.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="pure_av_with_peds",
            junction_control_mode="unregulated",
            av_share=1.0,
            pedestrian_rate_per_min=32.0,
            jaywalk_prob=0.10,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=180.0,
            demand_rate_veh_per_s=1.65,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.58,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "grid3x3_mixed_events": ScenarioConfig(
            scenario_id="grid3x3_mixed_events",
            network_id="grid3x3",
            net_xml_path="configs/networks/grid3x3.net.xml",
            poly_xml_path=None,
            city_name="grid",
            sumo_backend="libsumo",
            traffic_regime="mixed_human_av_peds",
            junction_control_mode="regulated",
            av_share=0.50,
            pedestrian_rate_per_min=36.0,
            jaywalk_prob=0.12,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=210.0,
            demand_rate_veh_per_s=1.70,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.58,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            curb_deliveries=(
                CurbDeliverySpec(edge_id="A1B1", start_time_s=95.0, duration_s=55.0, lane_index=0),
            ),
            emergency_vehicles=(
                EmergencyVehicleSpec(depart_time_s=130.0, from_edge_id="A0B0"),
            ),
            weather=WeatherSpec(condition="wet", grip_mu=0.55, sensor_range_scale=0.90),
            vehicle_types=build_regime_vehicle_types("mixed_human_av_peds", av_share=0.50),
            observation=ObservationConfig(v2x_ge_enabled=True),
        ),
        "palo_alto_unregulated_weave": ScenarioConfig(
            scenario_id="palo_alto_unregulated_weave",
            network_id="palo_alto_unregulated",
            net_xml_path="configs/networks/palo_alto_unregulated.net.xml",
            poly_xml_path="configs/networks/palo_alto_buildings.poly.xml",
            city_name="palo_alto",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="unregulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.55,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=280.0,
            is_ood_regime=True,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "palo_alto_pure_av_peds": ScenarioConfig(
            scenario_id="palo_alto_pure_av_peds",
            network_id="palo_alto_clean",
            net_xml_path="configs/networks/palo_alto_clean.net.xml",
            poly_xml_path="configs/networks/palo_alto_buildings.poly.xml",
            city_name="palo_alto",
            sumo_backend="libsumo",
            traffic_regime="pure_av_with_peds",
            junction_control_mode="regulated",
            av_share=1.0,
            pedestrian_rate_per_min=36.0,
            jaywalk_prob=0.12,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.45,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=260.0,
            is_ood_regime=True,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "palo_alto_mixed_events": ScenarioConfig(
            scenario_id="palo_alto_mixed_events",
            network_id="palo_alto_clean",
            net_xml_path="configs/networks/palo_alto_clean.net.xml",
            poly_xml_path="configs/networks/palo_alto_buildings.poly.xml",
            city_name="palo_alto",
            sumo_backend="libsumo",
            traffic_regime="mixed_human_av_peds",
            junction_control_mode="regulated",
            av_share=0.55,
            pedestrian_rate_per_min=42.0,
            jaywalk_prob=0.15,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.45,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=260.0,
            is_ood_regime=True,
            curb_deliveries=(
                CurbDeliverySpec(edge_id="596088313", start_time_s=95.0, duration_s=60.0, lane_index=0),
            ),
            emergency_vehicles=(
                EmergencyVehicleSpec(depart_time_s=130.0, from_edge_id="256750256"),
            ),
            weather=WeatherSpec(condition="wet", grip_mu=0.55, sensor_range_scale=0.90),
            vehicle_types=build_regime_vehicle_types("mixed_human_av_peds", av_share=0.55),
            observation=ObservationConfig(),
        ),
        "sf_fidi_unregulated_weave": ScenarioConfig(
            scenario_id="sf_fidi_unregulated_weave",
            network_id="sf_fidi_unregulated",
            net_xml_path="configs/networks/sf_fidi_unregulated.net.xml",
            poly_xml_path="configs/networks/sf_fidi_buildings.poly.xml",
            city_name="sf_fidi",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="unregulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.60,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.60,
            min_od_euclidean_dist_m=240.0,
            is_ood_regime=True,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "sf_fidi_mixed_canyon_events": ScenarioConfig(
            scenario_id="sf_fidi_mixed_canyon_events",
            network_id="sf_fidi",
            net_xml_path="configs/networks/sf_fidi.net.xml",
            poly_xml_path="configs/networks/sf_fidi_buildings.poly.xml",
            city_name="sf_fidi",
            sumo_backend="libsumo",
            traffic_regime="mixed_human_av_peds",
            junction_control_mode="regulated",
            av_share=0.50,
            pedestrian_rate_per_min=54.0,
            jaywalk_prob=0.18,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.50,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.58,
            min_od_euclidean_dist_m=240.0,
            is_ood_regime=True,
            incidents=(
                IncidentSpec(
                    edge_ids=("620169771#0",),
                    start_time_s=110.0,
                    end_time_s=230.0,
                    closed_lane_indices=(0,),
                    reduced_speed_mps=5.0,
                ),
            ),
            curb_deliveries=(
                CurbDeliverySpec(edge_id="224316520#0", start_time_s=85.0, duration_s=55.0, lane_index=0),
            ),
            emergency_vehicles=(
                EmergencyVehicleSpec(depart_time_s=140.0, from_edge_id="224316520#0"),
            ),
            wireless_bursts=(
                WirelessDropoutBurstSpec(
                    start_time_s=120.0,
                    end_time_s=185.0,
                    v2x_dropout_prob=0.65,
                    sensor_dropout_prob=0.32,
                ),
            ),
            weather=WeatherSpec(condition="wet", grip_mu=0.55, sensor_range_scale=0.90),
            vehicle_types=build_regime_vehicle_types("mixed_human_av_peds", av_share=0.50),
            observation=ObservationConfig(v2x_ge_enabled=True),
        ),
        "cambridge_harvard_unregulated_peds": ScenarioConfig(
            scenario_id="cambridge_harvard_unregulated_peds",
            network_id="cambridge_harvard_unregulated",
            net_xml_path="configs/networks/cambridge_harvard_unregulated.net.xml",
            poly_xml_path="configs/networks/cambridge_harvard_buildings.poly.xml",
            city_name="cambridge_harvard",
            sumo_backend="libsumo",
            traffic_regime="pure_av_with_peds",
            junction_control_mode="unregulated",
            av_share=1.0,
            pedestrian_rate_per_min=48.0,
            jaywalk_prob=0.16,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.40,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=230.0,
            is_ood_regime=False,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "cambridge_harvard_mixed_rain": ScenarioConfig(
            scenario_id="cambridge_harvard_mixed_rain",
            network_id="cambridge_harvard",
            net_xml_path="configs/networks/cambridge_harvard.net.xml",
            poly_xml_path="configs/networks/cambridge_harvard_buildings.poly.xml",
            city_name="cambridge_harvard",
            sumo_backend="libsumo",
            traffic_regime="mixed_human_av_peds",
            junction_control_mode="regulated",
            av_share=0.60,
            pedestrian_rate_per_min=45.0,
            jaywalk_prob=0.15,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.40,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.55,
            min_od_euclidean_dist_m=230.0,
            is_ood_regime=False,
            curb_deliveries=(
                CurbDeliverySpec(edge_id="426673192", start_time_s=90.0, duration_s=52.0, lane_index=0),
            ),
            emergency_vehicles=(
                EmergencyVehicleSpec(depart_time_s=150.0, from_edge_id="50446845"),
            ),
            weather=WeatherSpec(condition="heavy_rain", grip_mu=0.40, sensor_range_scale=0.78),
            vehicle_types=build_regime_vehicle_types("mixed_human_av_peds", av_share=0.60),
            observation=ObservationConfig(),
        ),
        "manhattan_village_unregulated_weave": ScenarioConfig(
            scenario_id="manhattan_village_unregulated_weave",
            network_id="manhattan_village_unregulated",
            net_xml_path="configs/networks/manhattan_village_unregulated.net.xml",
            poly_xml_path="configs/networks/manhattan_village_buildings.poly.xml",
            city_name="manhattan_village",
            sumo_backend="libsumo",
            traffic_regime="pure_av_no_peds",
            junction_control_mode="unregulated",
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.55,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.58,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            vehicle_types=DEFAULT_VEHICLE_TYPES,
            observation=ObservationConfig(),
        ),
        "manhattan_village_mixed_rush": ScenarioConfig(
            scenario_id="manhattan_village_mixed_rush",
            network_id="manhattan_village",
            net_xml_path="configs/networks/manhattan_village.net.xml",
            poly_xml_path="configs/networks/manhattan_village_buildings.poly.xml",
            city_name="manhattan_village",
            sumo_backend="libsumo",
            traffic_regime="mixed_human_av_peds",
            junction_control_mode="regulated",
            av_share=0.50,
            pedestrian_rate_per_min=60.0,
            jaywalk_prob=0.20,
            step_length_s=0.5,
            warmup_duration_s=60.0,
            cohort_duration_s=240.0,
            drain_duration_s=240.0,
            demand_rate_veh_per_s=1.50,
            asymmetric_rush_wave=True,
            asymmetric_wave_fraction=0.60,
            min_od_euclidean_dist_m=220.0,
            is_ood_regime=False,
            curb_deliveries=(
                CurbDeliverySpec(edge_id="954826394#0", start_time_s=80.0, duration_s=55.0, lane_index=0),
            ),
            emergency_vehicles=(
                EmergencyVehicleSpec(depart_time_s=135.0, from_edge_id="1529550977#0"),
            ),
            wireless_bursts=(
                WirelessDropoutBurstSpec(
                    start_time_s=130.0,
                    end_time_s=190.0,
                    v2x_dropout_prob=0.60,
                    sensor_dropout_prob=0.30,
                ),
            ),
            vehicle_types=build_regime_vehicle_types("mixed_human_av_peds", av_share=0.50),
            observation=ObservationConfig(v2x_ge_enabled=True),
        ),
    }


def build_all_networks_and_scenarios(
    repo_root: Path | str | None = None,
    *,
    allow_osm_download: bool = True,
    write_scenarios: bool = True,
) -> dict[str, Path]:
    """Build procedural + 4 real OSM multi-city regulated & unregulated networks + scenario JSONs."""
    base = Path(repo_root).resolve() if repo_root is not None else Path.cwd().resolve()
    nets_dir = base / "configs" / "networks"
    scen_dir = base / "configs" / "scenarios"
    cache_dir = nets_dir / "osm_cache"
    nets_dir.mkdir(parents=True, exist_ok=True)

    g3_unreg = nets_dir / "grid3x3_unregulated.net.xml"
    g4_unreg = nets_dir / "grid4x4_unregulated.net.xml"
    g3_path = build_procedural_grid_network(
        nets_dir / "grid3x3.net.xml",
        grid_number=3,
        output_unregulated_net_xml=g3_unreg,
    )
    g4_path = build_procedural_grid_network(
        nets_dir / "grid4x4.net.xml",
        grid_number=4,
        output_unregulated_net_xml=g4_unreg,
    )

    outputs: dict[str, Path] = {
        "grid3x3": g3_path,
        "grid3x3_unregulated": g3_unreg,
        "grid4x4": g4_path,
        "grid4x4_unregulated": g4_unreg,
    }

    for city_id, spec in OSM_CITY_SPECS.items():
        reg_path = nets_dir / f"{spec.net_stem}.net.xml"
        unreg_path = nets_dir / f"{spec.unregulated_net_stem}.net.xml"
        poly_path = nets_dir / f"{spec.poly_stem}.poly.xml"
        build_osm_city_network(
            city_id,
            reg_path,
            poly_path,
            output_unregulated_net_xml=unreg_path,
            cache_dir=cache_dir,
            allow_download=allow_osm_download,
        )
        outputs[spec.net_stem] = reg_path
        outputs[spec.unregulated_net_stem] = unreg_path
        outputs[spec.poly_stem] = poly_path

    if write_scenarios:
        scen_dir.mkdir(parents=True, exist_ok=True)
        net_cache: dict[str, sumolib.net.Net] = {}
        for scen_id, cfg in default_scenario_configs().items():
            json_path = scen_dir / f"{scen_id}.json"
            save_config_json(cfg, json_path)
            loaded = load_scenario_config(json_path, must_exist_network_files=True, repo_root=base)

            if loaded.incidents or loaded.curb_deliveries or loaded.emergency_vehicles:
                net_key = str((base / loaded.net_xml_path).resolve())
                if net_key not in net_cache:
                    net_cache[net_key] = sumolib.net.readNet(net_key)
                net = net_cache[net_key]
                known_edges = {
                    e.getID(): e for e in net.getEdges() if not e.isSpecial() and e.allows("passenger")
                }
                for inc in loaded.incidents:
                    for eid in inc.edge_ids:
                        if eid not in known_edges:
                            raise TopologyIntegrityError(
                                f"Incident edge {eid!r} missing from {loaded.net_xml_path}.",
                                context={"scenario_id": scen_id, "edge_id": eid},
                            )
                        n_pax = sum(1 for ln in known_edges[eid].getLanes() if ln.allows("passenger"))
                        for lidx in inc.closed_lane_indices:
                            if lidx >= len(known_edges[eid].getLanes()) or n_pax < 1:
                                raise TopologyIntegrityError(
                                    f"Incident lane index {lidx} out of range on edge {eid!r}.",
                                    context={"edge_id": eid, "lane_index": lidx},
                                )
                for cd in loaded.curb_deliveries:
                    if cd.edge_id not in known_edges:
                        raise TopologyIntegrityError(
                            f"CurbDelivery edge {cd.edge_id!r} missing from {loaded.net_xml_path}.",
                            context={"scenario_id": scen_id, "edge_id": cd.edge_id},
                        )
                for ev in loaded.emergency_vehicles:
                    if ev.from_edge_id is not None and ev.from_edge_id not in known_edges:
                        raise TopologyIntegrityError(
                            f"EmergencyVehicle from_edge_id {ev.from_edge_id!r} missing from {loaded.net_xml_path}.",
                            context={"scenario_id": scen_id, "edge_id": ev.from_edge_id},
                        )
            outputs[f"scenario:{scen_id}"] = json_path

    return outputs


__all__ = [
    "OSM_CITY_SPECS",
    "OsmCitySpec",
    "PALO_ALTO_BBOX",
    "PALO_ALTO_OSM_API_URL",
    "build_all_networks_and_scenarios",
    "build_osm_city_network",
    "build_palo_alto_osm_network",
    "build_procedural_grid_network",
    "compile_unregulated_network",
    "default_scenario_configs",
    "fetch_or_reuse_osm_extract",
    "fetch_or_reuse_palo_alto_osm",
    "generate_episode_routes",
    "inject_static_fixed_tls_programs",
    "resolve_sumo_bin_dir",
]
