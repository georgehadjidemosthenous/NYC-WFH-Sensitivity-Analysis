from __future__ import annotations

import argparse
import csv
import heapq
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent
FEEDS = ("subway", "manhattan_bus", "brooklyn_bus")
WALK_MPS = 1.32
WALK_TRANSFER_RADIUS_M = 250
LOCAL_CRS = "EPSG:2263"  # feet; convert distances to metres
FT_TO_M = 0.3048


def read_gtfs_table(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    try:
        raw = zf.read(name + ".txt")
    except KeyError:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)


def gtfs_seconds(value: str) -> int:
    bits = value.split(":")
    return int(bits[0]) * 3600 + int(bits[1]) * 60 + int(bits[2])


def active_services(calendar: pd.DataFrame, exceptions: pd.DataFrame, day: date) -> set[str]:
    stamp = day.strftime("%Y%m%d")
    weekday = day.strftime("%A").lower()
    active = set()
    if not calendar.empty:
        for row in calendar.itertuples(index=False):
            d = row._asdict()
            if d.get(weekday) == "1" and d.get("start_date", "") <= stamp <= d.get("end_date", ""):
                active.add(d["service_id"])
    if not exceptions.empty:
        for row in exceptions.itertuples(index=False):
            d = row._asdict()
            if d.get("date") == stamp:
                if d.get("exception_type") == "1":
                    active.add(d["service_id"])
                elif d.get("exception_type") == "2":
                    active.discard(d["service_id"])
    return active


@dataclass
class ScheduledEdge:
    target: str
    departures: list[int]
    arrivals: list[int]
    labels: list[str]
    suffix_best: list[int]

    def next_event(self, at: int):
        # The earliest arriving scheduled vehicle after the passenger reaches
        # this stop is the optimal transition for this FIFO edge.
        import bisect
        i = bisect.bisect_left(self.departures, at)
        if i == len(self.departures):
            return None
        i = self.suffix_best[i]
        return self.departures[i], self.arrivals[i], self.labels[i]


@dataclass
class WalkEdge:
    target: str
    seconds: int


def load_transit(day: date, feed_dir: Path):
    stop_info: dict[str, tuple[str, float, float]] = {}
    events: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    footpaths: dict[str, list[WalkEdge]] = defaultdict(list)
    max_speed_mps = WALK_MPS

    for feed in FEEDS:
        path = feed_dir / (feed + ".zip")
        if not path.exists():
            raise FileNotFoundError(f"Missing required MTA feed: {path}")
        prefix = "subway:" if feed == "subway" else "bus:"
        with zipfile.ZipFile(path) as zf:
            stops = read_gtfs_table(zf, "stops")
            for r in stops.itertuples(index=False):
                d = r._asdict()
                if not d.get("stop_id") or not d.get("stop_lat") or not d.get("stop_lon"):
                    continue
                node = prefix + d["stop_id"]
                stop_info.setdefault(node, (d.get("stop_name", d["stop_id"]), float(d["stop_lon"]), float(d["stop_lat"])))

            routes = read_gtfs_table(zf, "routes")
            route_names = {}
            if not routes.empty:
                for r in routes.itertuples(index=False):
                    d = r._asdict()
                    route_names[d.get("route_id", "")] = d.get("route_short_name") or d.get("route_long_name") or d.get("route_id", "")
            trips = read_gtfs_table(zf, "trips")
            cal, exc = read_gtfs_table(zf, "calendar"), read_gtfs_table(zf, "calendar_dates")
            services = active_services(cal, exc, day)
            if trips.empty:
                continue
            trips = trips[trips.service_id.isin(services)].copy()
            trip_labels = {r.trip_id: route_names.get(r.route_id, r.route_id) for r in trips.itertuples(index=False)}
            if not trip_labels:
                continue
            times = read_gtfs_table(zf, "stop_times")
            times = times[times.trip_id.isin(trip_labels)].copy()
            if times.empty:
                continue
            times["seq"] = pd.to_numeric(times.stop_sequence, errors="coerce")
            times.sort_values(["trip_id", "seq"], inplace=True)
            times["next_stop"] = times.groupby("trip_id").stop_id.shift(-1)
            times["next_arrival"] = times.groupby("trip_id").arrival_time.shift(-1)
            times = times[times.next_stop.notna() & times.next_arrival.notna()]
            for r in times.itertuples(index=False):
                if not r.departure_time or not r.arrival_time or not r.next_arrival:
                    continue
                source, target = prefix + r.stop_id, prefix + r.next_stop
                dep, arr = gtfs_seconds(r.departure_time), gtfs_seconds(r.next_arrival)
                if arr < dep:
                    continue
                events[(source, target)].append((dep, arr, trip_labels[r.trip_id]))
                a, b = stop_info.get(source), stop_info.get(target)
                if a and b and arr > dep:
                    # Projected straight-line speed gives an admissible A* bound.
                    dx = (a[1] - b[1]) * 111000 * math.cos(math.radians((a[2] + b[2]) / 2))
                    dy = (a[2] - b[2]) * 111000
                    max_speed_mps = max(max_speed_mps, math.hypot(dx, dy) / (arr - dep))

            if feed == "subway":
                transfers = read_gtfs_table(zf, "transfers")
                if not transfers.empty:
                    for r in transfers.itertuples(index=False):
                        d = r._asdict()
                        a, b = prefix + d.get("from_stop_id", ""), prefix + d.get("to_stop_id", "")
                        if a in stop_info and b in stop_info:
                            sec = int(float(d.get("min_transfer_time") or 0))
                            footpaths[a].append(WalkEdge(b, sec))

    edges: dict[str, list[ScheduledEdge | WalkEdge]] = defaultdict(list)
    for (source, target), records in events.items():
        records.sort()
        suffix_best = [0] * len(records)
        best_idx = len(records) - 1
        for i in range(len(records) - 1, -1, -1):
            if records[i][1] < records[best_idx][1]:
                best_idx = i
            suffix_best[i] = best_idx
        edges[source].append(ScheduledEdge(target, [x[0] for x in records], [x[1] for x in records], [x[2] for x in records], suffix_best))
    for source, outs in footpaths.items():
        edges[source].extend(outs)

    # Allow a walk transfer between physically close GTFS nodes (including
    # bus-to-subway and duplicate platforms) at the specified walking speed.
    nodes = list(stop_info)
    xy = gpd.GeoSeries(gpd.points_from_xy([stop_info[n][1] for n in nodes], [stop_info[n][2] for n in nodes]), crs="EPSG:4326").to_crs(LOCAL_CRS)
    xy_m = [(p.x * FT_TO_M, p.y * FT_TO_M) for p in xy]
    tree = cKDTree(xy_m)
    for i, j in tree.query_pairs(WALK_TRANSFER_RADIUS_M):
        dist = math.dist(xy_m[i], xy_m[j])
        seconds = max(1, math.ceil(dist / WALK_MPS))
        edges[nodes[i]].append(WalkEdge(nodes[j], seconds))
        edges[nodes[j]].append(WalkEdge(nodes[i], seconds))
    return stop_info, edges, max_speed_mps


def tract_stop_access(tract_file: Path, stop_info):
    tracts = gpd.read_file(tract_file)
    tracts["GEOID"] = tracts.GEOID.astype(str).str.strip().str.zfill(11)
    tracts = tracts.to_crs(LOCAL_CRS)
    centers = tracts[["GEOID", "geometry"]].copy()
    centers.geometry = centers.geometry.centroid
    nodes = list(stop_info)
    stop_gdf = gpd.GeoDataFrame({"node": nodes}, geometry=gpd.points_from_xy([stop_info[n][1] for n in nodes], [stop_info[n][2] for n in nodes]), crs="EPSG:4326").to_crs(LOCAL_CRS)
    joined = gpd.sjoin_nearest(centers, stop_gdf, how="left", distance_col="feet")
    result = {}
    for r in joined.itertuples(index=False):
        d = r._asdict()
        geo = str(d["GEOID"])
        access_seconds = int(math.ceil((d["feet"] * FT_TO_M) / WALK_MPS))
        result[geo] = (d["node"], access_seconds)
    return result


def haversine_m(a, b):
    lon1, lat1 = a
    lon2, lat2 = b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    return 6371000 * 2 * math.asin(math.sqrt(math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(lon2-lon1)/2)**2))


def astar_many_targets(source: str, start_time: int, target_nodes: set[str], target_walk: dict[str, int], stop_info, edges, max_speed: float):
    """Incremental A*: settle exact earliest-arrival labels while serving targets.

    After each target is reached, the remaining frontier is re-keyed using the
    next target's admissible straight-line/max-observed-speed heuristic. Settled
    labels remain exact (FIFO time-dependent edges plus a consistent heuristic).
    """
    targets = set(target_nodes)
    best = {source: start_time}
    parent = {}
    settled = set()
    found = {}
    frontier = [(0, start_time, source)]
    target = None

    def heuristic(node, goal):
        if not goal or node not in stop_info or goal not in stop_info:
            return 0
        a, b = stop_info[node], stop_info[goal]
        return int(haversine_m((a[1], a[2]), (b[1], b[2])) / max(max_speed, 1e-6))

    while targets:
        goal = min(targets, key=lambda n: haversine_m((stop_info[source][1], stop_info[source][2]), (stop_info[n][1], stop_info[n][2])))
        if goal in settled:
            route_parent = {}
            cursor = goal
            while cursor != source:
                route_parent[cursor] = parent[cursor]
                cursor = parent[cursor][0]
            found[goal] = (best[goal], route_parent)
            targets.remove(goal)
            continue
        if not frontier:
            break
        frontier = [(t + heuristic(n, goal), t, n) for _, t, n in frontier if n not in settled]
        heapq.heapify(frontier)
        while frontier:
            _, at, node = heapq.heappop(frontier)
            if node in settled or at != best.get(node):
                continue
            settled.add(node)
            if node in targets:
                route_parent = {}
                cursor = node
                while cursor != source:
                    route_parent[cursor] = parent[cursor]
                    cursor = parent[cursor][0]
                found[node] = (at, route_parent)
                targets.remove(node)
                break
            for edge in edges.get(node, ()):
                if isinstance(edge, WalkEdge):
                    arrival, label, departure, mode = at + edge.seconds, "walk", at, "walk"
                else:
                    event = edge.next_event(at)
                    if event is None:
                        continue
                    departure, arrival, label = event
                    mode = "transit"
                if arrival < best.get(edge.target, 10**18):
                    best[edge.target] = arrival
                    parent[edge.target] = (node, mode, label, departure, arrival)
                    heapq.heappush(frontier, (arrival + heuristic(edge.target, goal), arrival, edge.target))
        else:
            break
    return found


def format_path(goal: str, source: str, parent: dict, stop_info, start_time: int, origin_walk: int, destination_walk: int):
    chain, node = [], goal
    while node != source:
        if node not in parent:
            return "", ""
        prev, mode, label, dep, arr = parent[node]
        chain.append((prev, node, mode, label, dep, arr))
        node = prev
    chain.reverse()
    parts = [f"Walk {origin_walk}s to {stop_info[source][0]}"]
    legs = []
    active_mode = active_label = None
    leg_start = leg_end = None
    leg_dep = leg_arr = None
    for prev, nxt, mode, label, dep, arr in chain:
        name = stop_info[nxt][0]
        if mode != active_mode or (mode == "transit" and label != active_label):
            if active_mode:
                legs.append((active_mode, active_label, leg_start, leg_end, leg_dep, leg_arr))
            active_mode, active_label = mode, label
            leg_start, leg_dep = stop_info[prev][0], dep
        leg_end, leg_arr = name, arr
    if active_mode:
        legs.append((active_mode, active_label, leg_start, leg_end, leg_dep, leg_arr))
    for mode, label, a, b, dep, arr in legs:
        parts.append(f"{('Ride ' + label) if mode == 'transit' else 'Walk'}: {a} -> {b} ({format_clock(dep)}–{format_clock(arr)})")
    parts.append(f"Walk {destination_walk}s from {stop_info[goal][0]}")
    start = datetime.fromtimestamp(start_time).strftime("%H:%M")
    return (
        " | ".join(parts),
        " > ".join([stop_info[source][0]] + [stop_info[n][0] for _, n, *_ in chain]),
        [source] + [n for _, n, *_ in chain],
    )


def format_clock(seconds):
    seconds %= 86400
    return f"{seconds//3600:02d}:{(seconds%3600)//60:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--departure-date", default="2026-10-13")
    ap.add_argument("--departure-time", default="08:00")
    ap.add_argument("--od-matrix", type=Path, default=ROOT / "baseline_od_matrix.csv")
    ap.add_argument("--tracts", type=Path, default=ROOT / "tl_2023_36_tract.shp")
    ap.add_argument("--feed-dir", type=Path, default=ROOT / "mta_gtfs")
    ap.add_argument("--output", type=Path, default=ROOT / "baseline_astar_routes.csv")
    args = ap.parse_args()
    day = date.fromisoformat(args.departure_date)
    hour, minute = map(int, args.departure_time.split(":"))
    start_time = hour * 3600 + minute * 60

    print(f"Loading active GTFS schedules for {day} {args.departure_time}...")
    stop_info, edges, max_speed = load_transit(day, args.feed_dir)
    print(f"Loaded {len(stop_info):,} stops; A* speed bound {max_speed:.2f} m/s")
    access = tract_stop_access(args.tracts, stop_info)
    matrix = pd.read_csv(args.od_matrix, dtype=str, index_col=0).fillna("0")
    # The supplied matrix includes a trailing total row/column; route only
    # tract GEOIDs, not those aggregate summaries.
    is_geoid = lambda value: str(value).strip().isdigit() and len(str(value).strip()) == 11
    destinations = [str(x).strip() for x in matrix.columns if is_geoid(x)]
    origins = [str(x).strip() for x in matrix.index if is_geoid(x)]
    missing = sorted((set(origins) | set(destinations)) - set(access))
    if missing:
        print(f"Warning: {len(missing)} tracts were not present in the shapefile; their OD pairs will be marked missing.")

    # One incremental, exact A* search per origin serves every destination,
    # carrying settled labels forward to avoid repeating the same graph work.
    rows = []
    node_visit_counts = Counter()
    node_route_counts = defaultdict(set)
    for oi, origin in enumerate(origins, 1):
        if origin not in access:
            for dest in destinations:
                rows.append((origin, dest, "", "", "", "", "tract_not_found"))
            continue
        source, origin_walk = access[origin]
        goals = {access[d][0] for d in destinations if d in access}
        dest_walk = {access[d][0]: access[d][1] for d in destinations if d in access}
        reached = astar_many_targets(source, start_time + origin_walk, goals, dest_walk, stop_info, edges, max_speed)
        by_tract = {}
        for dest in destinations:
            if dest not in access:
                by_tract[dest] = ("", "", "", "", "tract_not_found")
                continue
            target, walk_out = access[dest]
            if target not in reached:
                by_tract[dest] = ("", "", "", "", "unreachable_on_schedule")
                continue
            arrival, parents = reached[target]
            path, stops, node_ids = format_path(target, source, parents, stop_info, start_time, origin_walk, walk_out)
            elapsed = arrival + walk_out - start_time
            by_tract[dest] = (f"{elapsed/60:.2f}", path, stops, json.dumps(node_ids, ensure_ascii=False), "ok")
            node_visit_counts.update(node_ids)
            for node in set(node_ids):
                node_route_counts[node].add((origin, dest))
        for dest in destinations:
            duration, path, stops, node_sequence, status = by_tract[dest]
            rows.append((origin, dest, duration, path, stops, node_sequence, status))
        if oi % 50 == 0 or oi == len(origins):
            print(f"Processed {oi:,}/{len(origins):,} origin tracts")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["h_tract", "w_tracts", "travel_time_min", "path", "stop_sequence", "node_sequence", "status", "departure_date", "departure_time"])
        for origin, dest, duration, path, stops, node_sequence, status in rows:
            writer.writerow([origin, dest, duration, path, stops, node_sequence, status, day.isoformat(), args.departure_time])
    counts_file = args.output.with_name("node_visit_counts.csv")
    with counts_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "stop_name", "visit_count", "unique_od_paths"])
        for node, count in node_visit_counts.most_common():
            writer.writerow([node, stop_info[node][0], count, len(node_route_counts[node])])
    print(f"Wrote {len(rows):,} OD routes to {args.output}")
    print(f"Wrote {len(node_visit_counts):,} visited-node counts to {counts_file}")


if __name__ == "__main__":
    main()
