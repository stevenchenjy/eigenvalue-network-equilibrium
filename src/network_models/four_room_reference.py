"""A shortcut for checking the four-room model by hand."""


def four_room_expected_steps(c, p0, epsilon, max_steps):
    """Check the first L1 crossing using the group totals instead of p @ P.

    Inputs come from a validated four-room case with 0 < c < 1. Return None
    when the formula does not give a crossing by max_steps.
    """
    # At t=0 the two rooms in a group can still have different probabilities.
    initial_distance = sum(abs(probability - 0.25) for probability in p0)
    if initial_distance < epsilon:
        return 0

    # After one step, both rooms in each group have equal probabilities.
    # The L1 distance is then twice the size of Group A's difference from 0.5.
    group_a_start = p0[0] + p0[1]
    group_difference = 2 * abs(group_a_start - 0.5)
    shrink_per_step = abs(1 - 2 * c)
    for step in range(1, max_steps + 1):
        distance = group_difference * shrink_per_step**step
        if distance < epsilon:
            return step
    return None
