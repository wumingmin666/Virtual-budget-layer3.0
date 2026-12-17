def index(curve: dict[int, float], limit: int, quantum: int) -> tuple[float, float]:
    expected = 0.0
    best = 0.0
    previous = 0
    survival = 1.0
    short = 0.0
    for end, p in sorted(curve.items()):
        if not end:
            continue
        expected += (end - previous) * survival
        short += max(0, min(end, quantum) - previous) * survival
        best = max(best, p / max(expected, 1e-12))
        previous = end
        survival = 1 - p
    short += max(0, min(limit, quantum) - previous) * survival
    return best, short
