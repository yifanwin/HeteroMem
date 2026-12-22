"""Route one station's current menu before making a model call."""


def route_turn(moves, *, station_error: bool, large_calls: int,
               max_large_calls: int) -> tuple[bool, str]:
    n = len(moves)
    first_act = moves[0].action if moves else ""
    tool_moves = [m for m in moves if m.action == "tool_call"]
    n_tool = len(tool_moves)
    uniq_tools = len({m.node_id for m in tool_moves})
    has_submit = any(m.action == "submit_answer" for m in moves)

    if n <= 1:
        return False, "single_option"
    if large_calls >= max_large_calls:
        return False, "budget_cap"
    if uniq_tools >= 2:
        return True, "multi_tool_competing"
    if has_submit and n_tool >= 2:
        return True, "submit_verify"
    if first_act == "use_item" and n >= 2:
        return True, "use_item_choice"
    if station_error and n >= 2 and (n_tool >= 1 or has_submit):
        return True, "error_recovery"
    return False, "routine_local"
