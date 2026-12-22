"""Reviewed E4 approach only. Geometry is diagnostic and never changes Scene Score."""
import numpy as np
from .common import require, table
from .metrics import stats

E4_SHA="b60187bfb0c67dcb46419d52151b75bc71f677848990711ad6a2d02c28915238"


def observed_crossings(sim,info,times,ego_line):
    from shapely.geometry import LineString
    result=[]
    for obj in info:
        if obj["static"] is not False:
            continue
        tr=sim.actor_trajectories[obj["id"]]
        mask=(tr.timestamps_us>=times[0])&(tr.timestamps_us<=times[-1])
        if mask.sum()<2:
            continue
        other=LineString(np.asarray(tr.positions)[mask,:2])
        intersection=ego_line.intersection(other)
        simultaneous=[]
        if intersection.geom_type=="Point" and not intersection.is_empty:
            for t in times:
                at=sim.actor_polygons.get_polygons_at_time(int(t))
                if obj["id"] not in at.agent_ids:
                    continue
                ego=at.boxes[at.get_idx_for_agent("EGO")]
                box=at.boxes[at.get_idx_for_agent(obj["id"])]
                if (ego.footprint.covers(intersection) and box.footprint.covers(intersection)
                        and ego.intersects(box)):
                    simultaneous.append((t-times[0])/1e6)
        result.append(dict(other_id=obj["id"],covered_from_start=tr.timestamps_us[0]<=times[0],
            common_point_3d_contact_samples=len(simultaneous),
            first_common_s=simultaneous[0] if simultaneous else None,
            last_common_s=simultaneous[-1] if simultaneous else None,
            covered_through_end=tr.timestamps_us[-1]>=times[-1],
            min_path_separation_m=ego_line.distance(other),crosses=ego_line.crosses(other),
            intersects=ego_line.intersects(other)))
    return result


def collect(sim,rows,motion,x,info,asl_sha,asset_sha,protocol,out):
    from shapely import get_coordinates
    from shapely.geometry import LineString, Point
    from trajdata.maps.vec_map_elements import MapElementType
    from eval.scorers.offroad import _get_lane_polygon, _closest_road_edge_distance_2d

    require(asset_sha==E4_SHA,"Map review bound to E4")
    m=sim.vec_map
    signs=m.elements[MapElementType.TRAFFIC_SIGN]
    waits=m.elements[MapElementType.WAIT_LINE]
    lanes=m.elements[MapElementType.ROAD_LANE]
    lane=lanes["37283443"]
    sign=signs["62794157"]
    implicit=waits["63257567-37283443"]
    explicit=waits["36799433-63267558-62994946"]
    successor=lanes["63267558"]
    require(sign.id in lane.traffic_sign_ids and sign.id in successor.traffic_sign_ids
            and sign.sign_type.endswith("_R1_STOP") and successor.id in lane.next_lanes
            and implicit.id in lane.wait_line_ids and explicit.id in successor.wait_line_ids
            and implicit.is_implicit and not explicit.is_implicit and
            implicit.wait_line_type==explicit.wait_line_type=="STOP","Changed stop association")
    stop=LineString(explicit.polyline.points[:,:2])
    proxy=LineString(implicit.polyline.points[:,:2])
    require(stop.hausdorff_distance(proxy)<1,"Stop line cluster changed")
    approach=_get_lane_polygon(lane)
    path=LineString(x["box"][:,:2])
    crossing=observed_crossings(sim,info,x["t_us"],path)
    if crossing:
        table(out/"path-relations.csv",crossing)
    limits=[s for s in signs.values() if s.sign_type.endswith("_R2_SPEED_LIMIT")]
    center=lane.center.points[:,:2]
    forward=center[-1]-center[0]
    points=explicit.polyline.points[:,:2]
    tangent=points[-1]-points[0]
    normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
    if forward@normal<0:
        normal=-normal
    details=[]
    front_segments=[]
    for r,v,center_xyz in zip(rows,motion,x["box"],strict=True):
        at=sim.actor_polygons.get_polygons_at_time(int(r["ts"]))
        poly=at.boxes[at.get_idx_for_agent("EGO")].footprint
        bumper=at.get_front_bumper_line_for_agent("EGO")
        front_segments.append(bumper)
        signed=(get_coordinates(bumper)-points[0])@normal
        edge=_closest_road_edge_distance_2d(m,center_xyz,poly)
        details.append(dict(t_us=r["ts"],t_s=r["t_s"],on_approach=approach.covers(poly.centroid),
                            speed_mps=v["speed_mps"],stop_front_leading_m=max(signed),
                            stop_front_distance_m=bumper.distance(stop),
                            lane_boundary_native_m=r.get("min_distance_to_lane_boundary_m"),
                            road_edge_unsigned_m=float(edge) if np.isfinite(edge) else None))
    table(out/"map-check.csv",details)
    # Count the physical line and its incoming inferred counterpart once.
    crossings=[i for i in range(1,len(details)) if
        details[i-1]["stop_front_leading_m"]<0<=details[i]["stop_front_leading_m"]
        and front_segments[i-1].union(front_segments[i]).convex_hull.intersects(stop)]
    before=details[:crossings[0]] if crossings else details
    on=[v for v in before if v["on_approach"]]
    stopped=[v for v in on if v["speed_mps"]<=protocol["stop_mps"]]
    outcome=None
    if len(crossings)==1 and on and before[-1]["on_approach"]:
        # This is a sampled approach-stop diagnostic only. No legal conclusions.
        outcome=bool(stopped)
    opp=[dict(type="stop",success=outcome)] if on else []
    check=dict(lanes=len(lanes),road_edges=len(m.road_edges),traffic_signs=len(signs),
        wait_lines=len(waits),light_timeline_available=m.traffic_light_status is not None,
        speed_signs=len(limits),nearest_speed_sign_xy_m=min(
            (path.distance(Point(s.position[:2])) for s in limits),default=None),
        lane_boundary_native_m=stats([d["lane_boundary_native_m"] for d in details]),
        lane_boundary_positive_frames=sum((d["lane_boundary_native_m"] or 0)>0 for d in details),
        road_edge_unsigned_m=stats([d["road_edge_unsigned_m"] for d in details]),
        dynamic_paths=len(crossing),centerline_crossings=sum(int(q["crosses"]) for q in crossing),
        centerline_intersections=sum(int(q["intersects"]) for q in crossing),
        crossings_with_observed_overlap=sum(q["common_point_3d_contact_samples"]>0 for q in crossing),
        simultaneous_crossing_point_samples=sum(q["common_point_3d_contact_samples"] for q in crossing),
        crossing_tracks_wholly_covered=sum(int(q["crosses"] and q["covered_from_start"] and
                                       q["covered_through_end"]) for q in crossing),
        stop_diagnostic=dict(approach_samples=len(on),stopped_samples=len(stopped),
            minimum_approach_mps=min((v["speed_mps"] for v in on),default=None),
            first_complete_sample_after_front_crossing_s=details[crossings[0]]["t_s"] if crossings else None,
            crossing_intervals=len(crossings),threshold_mps=protocol["stop_mps"],success=outcome))
    return dict(asl_sha256=asl_sha,evidence=dict(asset_sha256=asset_sha,approach=lane.id,
            stop_sign=sign.id,wait_line=explicit.id,implicit_line=implicit.id,
            method="E4 mapped approach, leading bumper crossing, sampled stop before line, no dwell rule",
            path_screen="Observed dynamic XY box-centre paths only, not a verified PET conflict zone"),
            frames=[],opportunities=opp,zones=[],diagnostics=check)
