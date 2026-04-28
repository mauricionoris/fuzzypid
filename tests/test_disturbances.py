
from fuzzypid.sim.disturbances import Disturbance
def test_disturbance_aliases():
    assert Disturbance(kind="sinus").kind == "sinus_current"
    assert Disturbance(kind="sine").kind == "sinus_current"
    assert Disturbance(kind="sin").kind == "sinus_current"
    assert Disturbance(kind="step").kind == "step_current"
    assert Disturbance(kind="none").kind == "none"