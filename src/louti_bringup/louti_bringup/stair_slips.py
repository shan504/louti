"""Prepare forward climbing guidance from bounded recorded retreat/rejoin events.

This is an execution copy, not evidence that a physical slip occurred or that
the resulting stair surface is traversable. Never rewrite the saved recording.
Flat entries, descending flights and genuine landing reversals are unchanged.
"""
from dataclasses import replace
import math

import numpy as np

from .taught_optimization import arc_length, at_arc


def prepare_forward_stairs(replay):
    points = np.asarray(replay.points, dtype=float)
    arc = arc_length(points)
    output, edits = [points[0].copy()], []
    i = 1
    while i < len(points)-1:
        output.append(points[i].copy())
        before = at_arc(points, arc, max(0., arc[i]-.40))
        incoming = points[i]-before
        horizontal = float(np.linalg.norm(incoming[:2]))
        chosen = None
        # Climbing into this pocket is required. A nearby platform turn or
        # flat stair-entry wiggle must not acquire a new shortcut.
        if horizontal >= .12 and incoming[2] >= .06:
            forward = incoming[:2]/horizontal
            if float((points[i+1, :2]-points[i, :2]) @ forward) < -.003:
                for j in range(i+2, len(points)-1):
                    if arc[j]-arc[i] > 1.50:
                        break
                    section = points[i:j+1]
                    signed = (section[:, :2]-points[i, :2]) @ forward
                    retreat = -float(signed.min())
                    side = section[:, :2]-points[i, :2]-signed[:, None]*forward
                    if (retreat > .40 or np.linalg.norm(side, axis=1).max() > .12
                            or np.ptp(section[:, 2]) > .45):
                        break
                    if signed[-1] < .06:
                        continue
                    # Evaluate the FIRST forward rejoin, including whether it
                    # is followed by the SAME climbing flight, not a U-turn.
                    delta = points[j]-points[i]
                    length_xy = float(np.linalg.norm(delta[:2]))
                    onward = at_arc(points, arc, min(arc[-1], arc[j]+.35))-points[j]
                    onward_xy = float(np.linalg.norm(onward[:2]))
                    drop = float((np.maximum.accumulate(section[:, 2])-section[:, 2]).max())
                    fraction = np.clip((section-points[i]) @ delta/float(delta @ delta), 0., 1.)
                    chord_error = float(np.linalg.norm(section-(points[i]+fraction[:, None]*delta), axis=1).max())
                    if (retreat >= .03 and drop >= .04 and delta[2] >= -.04
                            and signed[-1]/length_xy >= math.cos(math.radians(35.))
                            and onward_xy >= .10 and onward[2] >= .03
                            and float(onward[:2] @ forward)/onward_xy >= math.cos(math.radians(35.))
                            and chord_error <= .35):
                        chosen = j
                        edits.append(dict(start_arc_m=float(arc[i]), end_arc_m=float(arc[j]),
                            retreat_m=retreat, vertical_drop_m=drop,
                            max_chord_error_m=chord_error,
                            removed_length_m=float(arc[j]-arc[i]-np.linalg.norm(delta))))
                    break
        if chosen is None:
            i += 1
        else:
            delta = points[chosen]-points[i]
            count = max(1, int(math.ceil(float(np.linalg.norm(delta))/.075)))
            output.extend(points[i]+delta*(k/count) for k in range(1, count+1))
            # Disjoint edits; no recursive cleanup of a replacement chord.
            i = chosen+1
    if not np.array_equal(output[-1], points[-1]):
        output.append(points[-1].copy())
    if not edits:
        return replay
    result = np.asarray(output)
    if len(result) > 10000:
        raise ValueError('楼梯滑退整理超过点数上限，原始路线未修改')
    return replace(replay, points=result, length_m=float(arc_length(result)[-1]),
        small_backtracks_removed=replay.small_backtracks_removed+len(edits),
        stair_slip_repairs=tuple(edits))
