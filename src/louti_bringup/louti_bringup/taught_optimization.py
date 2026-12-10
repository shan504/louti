"""Opt-in preparation of NEW taught routes; never changes legacy replay.

Remove bounded reverse-and-rejoin pockets, then smooth inside a 2 cm tube.
This is geometric cleanup, not a claim of collision-free foot placement.
All edits are reported and the raw poses remain in the taught JSON/journal.
"""
from dataclasses import replace
import math

import numpy as np

ALGORITHM = 'stairs-local-v1'


def arc_length(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def at_arc(points, arc, distance):
    return np.array([np.interp(distance, arc, points[:, axis]) for axis in range(3)])


def resample(points, spacing=.075):
    result = [points[0].copy()]
    for first, last in zip(points[:-1], points[1:]):
        distance = float(np.linalg.norm(last-first))
        if distance < 1e-9:
            continue
        n = max(1, int(math.ceil(distance/spacing-1e-10)))
        result.extend(first+(last-first)*(i/n) for i in range(1, n+1))
    return np.asarray(result)


def remove_pockets(points):
    """Never globally sort a route or skip to a nearby stair flight.

    A retreat must rejoin the SAME incoming direction within 1.2 m of recorded
    arc. Bound sideways departure to 10 cm, retreat to 50 cm, height range to
    25 cm and vertical line residual to 14 cm. Inspect the first rejoin only.
    Genuine platform hairpins, separate flights and extended returns survive.
    """
    arc = arc_length(points)
    kept, edits, i = [0], [], 1
    while i < len(points)-1:
        kept.append(i)
        previous = at_arc(points, arc, max(arc[kept[-2]], arc[i]-.30))
        incoming = points[i, :2]-previous[:2]
        norm = float(np.linalg.norm(incoming))
        chosen = None
        if norm > .04:
            forward = incoming/norm
            if float((points[i+1, :2]-points[i, :2]) @ forward) < -.005:
                for j in range(i+2, len(points)-1):
                    if arc[j]-arc[i] > 1.2:
                        break
                    section = points[i:j+1]
                    signed = (section[:, :2]-points[i, :2]) @ forward
                    if -float(signed.min()) > .5 or np.ptp(section[:, 2]) > .25:
                        break
                    advance = float(signed[-1])
                    if advance < .06:
                        continue
                    delta = points[j]-points[i]
                    xy_square = float(delta[:2] @ delta[:2])
                    fraction = (section[:, :2]-points[i, :2]) @ delta[:2]/xy_square
                    residual = section-(points[i]+fraction[:, None]*delta)
                    onward = at_arc(points, arc, min(arc[-1], arc[j]+.25))[:2]-points[j, :2]
                    onward_norm = float(np.linalg.norm(onward))
                    lateral = float(np.linalg.norm(residual[:, :2], axis=1).max())
                    vertical = float(np.abs(residual[:, 2]).max())
                    if (advance/math.sqrt(xy_square) >= math.cos(math.pi/4)
                            and onward_norm > .04 and float(onward @ forward)/onward_norm > .7
                            and lateral <= .10 and vertical <= .14):
                        chosen = j
                        edits.append(dict(start_arc_m=float(arc[i]), end_arc_m=float(arc[j]),
                            retreat_m=float(-signed.min()), lateral_m=lateral,
                            vertical_residual_m=vertical,
                            removed_length_m=float(arc[j]-arc[i]-np.linalg.norm(delta))))
                    break
        if chosen is None:
            i += 1
        else:
            kept.append(chosen)
            # Disjoint edits. Never enlarge a cleanup by recursively editing
            # the replacement chord or use it as a new incoming direction.
            i = chosen+1
    if kept[-1] != len(points)-1:
        kept.append(len(points)-1)
    return points[kept].copy(), edits


def bounded_smooth(points):
    """Local fairing, pinned at endpoints, platform turns and slope breaks."""
    arc = arc_length(points)
    pinned = np.zeros(len(points), dtype=bool)
    pinned[[0, -1]] = True
    for i in range(1, len(points)-1):
        before = points[i]-at_arc(points, arc, max(0., arc[i]-.25))
        after = at_arc(points, arc, min(arc[-1], arc[i]+.25))-points[i]
        n1, n2 = np.linalg.norm(before[:2]), np.linalg.norm(after[:2])
        if min(n1, n2) < .02:
            pinned[i] = True
            continue
        turn = math.acos(float(np.clip(before[:2] @ after[:2]/(n1*n2), -1., 1.)))
        slope_change = abs(math.atan2(before[2], n1)-math.atan2(after[2], n2))
        if turn > math.radians(40.) or slope_change > math.radians(18.):
            pinned[np.abs(arc-arc[i]) <= .12] = True
    result = points.copy()
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    weights = steps[:-1]/np.maximum(steps[:-1]+steps[1:], 1e-12)
    for _ in range(12):
        neighbors = (1.-weights[:, None])*result[:-2]+weights[:, None]*result[2:]
        candidate = .55*points[1:-1]+.45*neighbors
        movement = candidate-points[1:-1]
        norm = np.linalg.norm(movement, axis=1)
        candidate = points[1:-1]+movement*np.minimum(1., .02/np.maximum(norm, 1e-12))[:, None]
        result[1:-1] = candidate
        result[pinned] = points[pinned]
    return result, float(np.linalg.norm(result-points, axis=1).max())


def optimize_stair_route(replay):
    source = np.asarray(replay.points, dtype=float)
    cleaned, edits = remove_pockets(source)
    dense = resample(cleaned)
    smoothed, max_shift = bounded_smooth(dense)
    # Retain every surviving vertex and sample the resulting local segments;
    # do not interpolate globally across corners or stair height changes.
    result = resample(smoothed)
    result[0], result[-1] = source[0], source[-1]
    if len(result) > 10000:
        raise ValueError('优化路线超过 10000 点，原始采集仍保留')
    arc = arc_length(result)
    turns = []
    for i in range(1, len(result)-1):
        a, b = result[i, :2]-result[i-1, :2], result[i+1, :2]-result[i, :2]
        norms = float(np.linalg.norm(a)*np.linalg.norm(b))
        if norms > .0001:
            angle = math.degrees(math.acos(float(np.clip(a @ b/norms, -1., 1.))))
            if angle > 100.:
                turns.append(dict(arc_m=float(arc[i]), turn_deg=float(angle)))
    report = dict(algorithm=ALGORITHM, before_length_m=float(replay.length_m),
        after_length_m=float(arc[-1]), local_pockets_removed=len(edits), edits=edits,
        max_smoothing_shift_m=max_shift, remaining_sharp_turns=turns,
        point_count=len(result), manual_stair_test_required=True)
    optimized = replace(replay, points=result, length_m=float(arc[-1]),
        small_backtracks_removed=replay.small_backtracks_removed+len(edits))
    return optimized, report
