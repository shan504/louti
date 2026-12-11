"""Conservative recorded straight-ascent / level-landing recognition; no ROS.

Geometry only: a body-center trace cannot certify support under all four feet.
Unrecognized turns keep the ordinary follower; never extrapolate across a gap.
"""
import math
import numpy as np


def landing_sections(points, arc):
    # Fixed arc sampling makes recognition independent of recording frequency.
    samples = np.unique(np.r_[np.arange(0., arc[-1], .10), arc[-1]])
    p = np.column_stack([np.interp(samples, arc, points[:, k]) for k in range(3)])
    result = []
    i = 0
    while i+6 < len(p):
        seed = p[i+5]-p[i]
        xy = np.linalg.norm(seed[:2])
        if xy < .20 or seed[2] < .15:
            i += 1
            continue
        direction = seed[:2]/xy
        # Reject backwards, lateral or vertical-only seed pockets.
        section = p[i:i+6]-p[i]
        along = section[:, :2] @ direction
        side = section[:, :2] @ np.array([-direction[1], direction[0]])
        if np.min(np.diff(along)) < -.015 or np.max(np.abs(side)) > .06:
            i += 1
            continue
        found = None
        for j in range(i+5, min(len(p)-3, i+151)):
            offset = p[j]-p[i]
            previous = p[j]-p[j-1]
            if (previous[:2] @ direction < -.02 or
                    abs(direction[0]*offset[1]-direction[1]*offset[0]) > .10 or
                    p[j, 2] < np.max(p[i:j, 2])-.10):
                break
            level = p[j:j+4]-p[j]
            # Require a recorded 30 cm straight level approach before any turn.
            if (np.ptp(level[:, 2]) <= .035 and
                    level[-1, :2] @ direction >= .25 and
                    np.max(np.abs(level[:, :2] @ np.array([-direction[1], direction[0]]))) <= .04 and
                    np.min(np.diff(level[:, :2] @ direction)) >= 0. and
                    offset[2] >= .20):
                found = j
                break
        if found is None:
            i += 1
            continue
        # Body center must advance 20 cm onto the recorded horizontal approach.
        gate = found+2
        result.append(dict(start_arc_m=float(samples[i]), landing_arc_m=float(samples[found]),
                           gate_arc_m=float(samples[gate]), direction=direction.tolist(),
                           gate_position=p[gate].tolist()))
        i = gate+1
    return result


class StairLandingGuide:
    def __init__(self, points, arc):
        self.sections = landing_sections(points, arc)
        self.released = set()
        self.active = None

    def select(self, progress, position, point, enabled):
        for index, flight in enumerate(self.sections):
            if index in self.released or (self.active != index and not flight['start_arc_m'] <= progress <= flight['gate_arc_m']):
                continue
            if enabled:
                self.active = index
            gate = np.asarray(flight['gate_position'])
            forward = np.asarray(flight['direction'])
            side = np.array([-forward[1], forward[0]])
            offset = position-gate
            arrived = (offset[:2] @ forward >= -.06 and
                       abs(offset[:2] @ side) <= .12 and abs(offset[2]) <= .08)
            if arrived:
                if enabled:
                    self.released.add(index)
                    self.active = None
                return None
            # Spatial horizontal lookahead, bounded by THIS landing gate.
            # Do not consume progress or jump to a later flight with similar XY.
            end = flight['gate_arc_m']
            lookahead = min(progress+.30, end)
            for a in np.unique(np.r_[np.arange(lookahead, end, .025), end]):
                lookahead = min(float(a), end)
                if (point(lookahead)[:2]-position[:2]) @ forward >= .25:
                    break
            target = point(lookahead)
            # Bearing to a 3 cm carrot is unstable on stairs. Use the flight
            # tangent with a small cross-track correction, not the next turn.
            lateral = float((target[:2]-position[:2]) @ side)
            correction = float(np.clip(math.atan2(lateral, .5), -.17, .17))
            heading = math.atan2(forward[1], forward[0])+correction
            at_edge = offset[:2] @ forward >= -.03
            return dict(index=index, target=target, target_arc=lookahead, heading=heading,
                        hold=bool(at_edge), gate_arc_m=end,
                        landing_height_error_m=float(offset[2]),
                        gate_remaining_m=float(-offset[:2] @ forward))
        return None
