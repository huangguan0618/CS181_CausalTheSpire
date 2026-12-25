"""Executable context-rule predicate matcher used by stage-one screens."""


def _value(row, path):
    current = row
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        else:
            return None
    return current


def matches_rule(rule, observation):
    """Evaluate a rule's JSON `condition.all` predicates on one observation.

    Supported operators: eq, ne, in, contains, gte, gt, lte, lt, exists.
    `contains` checks membership in a list-valued field (usually candidate_cards).
    """
    condition = rule.get("condition", {})
    predicates = condition.get("all", [])
    for predicate in predicates:
        field = predicate.get("field")
        operator = predicate.get("op")
        expected = predicate.get("value")
        actual = _value(observation, field) if isinstance(field, str) else None
        if operator == "eq":
            valid = actual == expected
        elif operator == "ne":
            valid = actual != expected
        elif operator == "in":
            valid = actual in expected if isinstance(expected, (list, tuple, set)) else False
        elif operator == "contains":
            valid = isinstance(actual, (list, tuple, set)) and expected in actual
        elif operator == "gte":
            valid = isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual >= expected
        elif operator == "gt":
            valid = isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual > expected
        elif operator == "lte":
            valid = isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual <= expected
        elif operator == "lt":
            valid = isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual < expected
        elif operator == "exists":
            valid = (actual is not None) is bool(expected)
        else:
            raise ValueError(f"unsupported predicate operator: {operator!r}")
        if not valid:
            return False
    return True
