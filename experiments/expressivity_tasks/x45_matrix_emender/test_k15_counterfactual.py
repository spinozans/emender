from experiments.expressivity_tasks.x45_matrix_emender.k15_counterfactual import alternatives
from .test_k15_relation import get


def test_single_stays_dead_while_latest_survivor_falls_back():
    sites=get(b'xyABCxyAXY'+b'0'*20+b'xyABCZZ','full'); rows=list(alternatives(sites))
    assert [(single,alt) for single,alt,_ in rows[:3]]==[(True,65),(True,66),(False,67)]
    assert sites[1][1][-1]==88
