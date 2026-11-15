"""SUMO multi-city urban topology, 2D conflict cells, partial-observability sensing, and belief tracking."""

from __future__ import annotations

from .belief import CityBeliefTracker
from .corridors import (
    InternalEdgeMapping,
    build_internal_edge_lookup,
    compute_turn_angle_rad,
    load_or_build_topology,
)
from .network_builder import (
    OSM_CITY_SPECS,
    OsmCitySpec,
    PALO_ALTO_BBOX,
    PALO_ALTO_OSM_API_URL,
    build_all_networks_and_scenarios,
    build_osm_city_network,
    build_palo_alto_osm_network,
    build_procedural_grid_network,
    compile_unregulated_network,
    default_scenario_configs,
    fetch_or_reuse_osm_extract,
    fetch_or_reuse_palo_alto_osm,
    generate_episode_routes,
    inject_static_fixed_tls_programs,
    resolve_sumo_bin_dir,
)
from .observations import (
    ObservableSourceCrosswalk,
    ObservableSourceVehicle,
    ObservationChannel,
)
from .sumo_adapter import SumoSimulationAdapter

__all__ = [
    "CityBeliefTracker",
    "InternalEdgeMapping",
    "OSM_CITY_SPECS",
    "ObservableSourceCrosswalk",
    "ObservableSourceVehicle",
    "ObservationChannel",
    "OsmCitySpec",
    "PALO_ALTO_BBOX",
    "PALO_ALTO_OSM_API_URL",
    "SumoSimulationAdapter",
    "build_all_networks_and_scenarios",
    "build_internal_edge_lookup",
    "build_osm_city_network",
    "build_palo_alto_osm_network",
    "build_procedural_grid_network",
    "compile_unregulated_network",
    "compute_turn_angle_rad",
    "default_scenario_configs",
    "fetch_or_reuse_osm_extract",
    "fetch_or_reuse_palo_alto_osm",
    "generate_episode_routes",
    "inject_static_fixed_tls_programs",
    "load_or_build_topology",
    "resolve_sumo_bin_dir",
]
