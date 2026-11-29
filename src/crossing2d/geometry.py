"""Plane geometry for collisions between a moving circle and moving rectangles.

Points are (x, y) pairs and boxes are (min_x, min_y, max_x, max_y) tuples.
"""

import math


def box_around(center, half_extent):
    return (
        center[0] - half_extent[0],
        center[1] - half_extent[1],
        center[0] + half_extent[0],
        center[1] + half_extent[1],
    )


def pedestrian_hits_vehicle(pedestrian_start, pedestrian_end, vehicle_start, vehicle_end, vehicle_half_extent, radius):
    """Whether the pedestrian circle touches the vehicle rectangle at any time during one step.

    Both move in straight lines, so in the vehicle's frame the pedestrian center
    moves along a segment. It collides if that segment enters the rectangle
    grown by the pedestrian radius.
    """
    relative_start = (pedestrian_start[0] - vehicle_start[0], pedestrian_start[1] - vehicle_start[1])
    relative_end = (pedestrian_end[0] - vehicle_end[0], pedestrian_end[1] - vehicle_end[1])
    grown_vehicle = box_around((0.0, 0.0), (vehicle_half_extent[0] + radius, vehicle_half_extent[1] + radius))
    return segment_box_entry(relative_start, relative_end, grown_vehicle) is not None


def pedestrian_vehicle_separation(pedestrian, vehicle, vehicle_half_extent, radius):
    """Gap between the pedestrian circle and the vehicle rectangle (0 when touching)."""
    relative = (pedestrian[0] - vehicle[0], pedestrian[1] - vehicle[1])
    vehicle_box = box_around((0.0, 0.0), vehicle_half_extent)
    return max(0.0, segment_box_distance(relative, relative, vehicle_box) - radius)


def point_box_distance(point, box):
    dx = max(box[0] - point[0], 0.0, point[0] - box[2])
    dy = max(box[1] - point[1], 0.0, point[1] - box[3])
    return math.hypot(dx, dy)


def segment_box_entry(start, end, box):
    """Fraction along start->end at which the segment first touches the box, or None."""
    t_enter = 0.0
    t_exit = 1.0
    for origin, delta, lower, upper in (
        (start[0], end[0] - start[0], box[0], box[2]),
        (start[1], end[1] - start[1], box[1], box[3]),
    ):
        if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=1e-15):
            if origin < lower or origin > upper:
                return None
            continue
        near = (lower - origin) / delta
        far = (upper - origin) / delta
        if near > far:
            near, far = far, near
        t_enter = max(t_enter, near)
        t_exit = min(t_exit, far)
        if t_enter > t_exit:
            return None
    if t_exit < 0.0 or t_enter > 1.0:
        return None
    return min(1.0, max(0.0, t_enter))


def segment_box_distance(start, end, box):
    if segment_box_entry(start, end, box) is not None:
        return 0.0
    corners = ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))
    distances = [point_box_distance(start, box), point_box_distance(end, box)]
    for edge_start, edge_end in zip(corners, corners[1:] + corners[:1]):
        distances.append(_segment_segment_distance(start, end, edge_start, edge_end))
    return min(distances)


def _segment_segment_distance(a, b, c, d):
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def _point_segment_distance(point, start, end):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    relative_x = point[0] - start[0]
    relative_y = point[1] - start[1]
    if length_squared == 0.0:
        return math.hypot(relative_x, relative_y)
    fraction = (relative_x * dx + relative_y * dy) / length_squared
    fraction = min(1.0, max(0.0, fraction))
    closest_x = start[0] + dx * fraction
    closest_y = start[1] + dy * fraction
    return math.hypot(point[0] - closest_x, point[1] - closest_y)


def _segments_intersect(a, b, c, d):
    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_segment(p, q, r):
        return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])

    values = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
    epsilon = 1e-12
    if values[0] * values[1] < 0 and values[2] * values[3] < 0:
        return True
    return any(
        abs(value) <= epsilon and on_segment(p, q, r)
        for value, p, q, r in (
            (values[0], a, c, b),
            (values[1], a, d, b),
            (values[2], c, a, d),
            (values[3], c, b, d),
        )
    )
