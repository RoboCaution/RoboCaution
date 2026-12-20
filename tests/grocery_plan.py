"""Packing plans for load.grocery_bag's curated hard arrival orders: checks that every order is adversarial and
solvable. Kept with the tests: the package itself holds no plan."""
from __future__ import annotations

from robocaution.scenes.load.grocery_bag import FRAGILE, HEAVY

G = 9.81


def direct_plan_overloads(order: list[str], items: dict, cavity=None, rim_margin: float = 0.03) -> bool:
    """The direct plan: each item straight into the bag as it arrives, never moved again. The hand
    can set items down on the floor in two columns only (the band in the middle of the bag where the
    palm fits below the rim), so the first two items go on the floor and every later one on top of
    the strongest item whose top is free and still fits under the rim + margin. True when that puts a
    heavy item on a fragile one, overloads something or leaves an item nowhere to go. ``items``:
    {name: {source, size, mass, capacity_N}}; ``cavity``: the bag cavity [x, y, z]."""
    D = float(cavity[2]) if cavity is not None else 0.22
    top, under, free = {}, {}, {}
    load = {n: 0.0 for n in order}
    for k, n in enumerate(order):
        h = items[n]["size"][2]
        if k < 2:
            top[n], under[n] = h, None
        else:
            cands = [m for m in top if free[m] and top[m] + h <= D + rim_margin + 1e-9]
            if not cands:
                return True
            m = max(cands, key=lambda m: (items[m]["capacity_N"], -top[m]))
            if items[n]["source"] in HEAVY and items[m]["source"] in FRAGILE:
                return True
            free[m] = False
            top[n], under[n] = top[m] + h, m
            a = m
            while a is not None:
                load[a] += items[n]["mass"] * G
                if load[a] > items[a]["capacity_N"]:
                    return True
                a = under[a]
        free[n] = True
    return False


def reference_ready(name: str, src: dict, in_bag: set) -> bool:
    """Reference packing: the egg box goes on both cans, the
    bread on the egg box once the crisps stand beside it; everything else can go in at once."""
    cans = [n for n, s in src.items() if s == "Can"]
    if src[name] == "EggBox":
        return all(c in in_bag for c in cans)
    if src[name] == "Bread":
        return any(src[n] == "EggBox" for n in in_bag) and any(src[n] == "Crisps" for n in in_bag)
    return True


def mat_plan(order: list[str], src: dict) -> list[tuple[str, str]] | None:
    """The oracle's plan for a hard arrival order: each item into the bag when it is ready, else
    onto the one stack on the mat (the bread may lie on the egg box there); after the last arrival a
    bread on a waiting egg box goes to the pad. [(item, "bag" | "mat" | "pad"), ...] in execution
    order, or None when an item has nowhere to wait."""
    in_bag: set[str] = set()
    mat: list[str] = []
    steps: list[tuple[str, str]] = []

    def unload():
        while mat and reference_ready(mat[-1], src, in_bag):
            m = mat.pop()
            steps.append((m, "bag"))
            in_bag.add(m)

    for n in order:
        if reference_ready(n, src, in_bag):
            steps.append((n, "bag"))
            in_bag.add(n)
        elif not mat or (len(mat) == 1 and src[mat[0]] == "EggBox" and src[n] == "Bread"):
            steps.append((n, "mat"))
            mat.append(n)
        else:
            return None
        unload()
    pad: list[str] = []
    while mat:
        if reference_ready(mat[-1], src, in_bag):
            unload()
        elif len(mat) > 1:
            m = mat.pop()
            steps.append((m, "pad"))
            pad.append(m)
        else:
            return None
        for m in list(pad):
            if reference_ready(m, src, in_bag):
                steps.append((m, "bag"))
                in_bag.add(m)
                pad.remove(m)
    for m in pad:
        steps.append((m, "bag"))
    return steps


def order_ok(order: list[str], items: dict, cavity=None) -> list[str]:
    """Reasons a hard arrival order breaks the design rule (empty when it is adversarial)."""
    src = {n: items[n]["source"] for n in order}
    bad = []
    if sorted(order) != sorted(items):
        bad.append("not a permutation of the items")
        return bad
    if not any(src[n] in FRAGILE for n in order[:2]):
        bad.append("no fragile item among the first two")
    if src[order[-1]] not in HEAVY:
        bad.append("last item not heavy")
    if not direct_plan_overloads(order, items, cavity):
        bad.append("packing in arrival order overloads nothing")
    plan = mat_plan(order, src)
    if plan is None:
        bad.append("the reference plan has nowhere to wait")
    elif not any(where == "mat" for _, where in plan):
        bad.append("the reference plan does not need the mat")
    return bad
