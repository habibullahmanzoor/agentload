"""AgentLoad's 14 comparisons: the five pre-set ones and the nine added combination rules."""
import screen_v5 as sc
from posthoc_extra_rules import RULES, combine
from screen_v5_round2 import residual

FIVE = ["ML-Poly", "ML-Poly+residual", "ML-Poly per hour", "Static ensemble", "LightGBM"]
NINE = [f"{rule}{form}" for rule in RULES for form in ("", "+residual", " per hour")]


def build(cases, pool):
    plain = sc.Evaluator(cases)
    base = dict(pool=pool, combiner="mlpoly", groups=["global"], residual=False, guard=False, cross="none")
    same = plain.run(base)[1]
    stream = lambda name: {k: c["X"][name] for k, c in cases.items()}
    methods = {"ML-Poly": same, "ML-Poly+residual": {k: residual(cases[k], same[k]) for k in cases},
               "ML-Poly per hour": plain.run(dict(base, groups=["hour"]))[1],
               "Static ensemble": stream("ensemble"), "LightGBM": stream("lgbm")}
    for rule in RULES:
        made = {k: combine(c, pool, rule, False)[0] for k, c in cases.items()}
        methods[rule] = made
        methods[f"{rule}+residual"] = {k: residual(cases[k], made[k]) for k in cases}
        methods[f"{rule} per hour"] = {k: combine(c, pool, rule, True)[0] for k, c in cases.items()}
    assert list(methods) == FIVE + NINE
    return methods
