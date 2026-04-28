from fuzzypid.controllers.pid import PIDController, PIDGains


def test_pid_basic_response():
    pid = PIDController(PIDGains(Kp=2.0, Ki=0.0, Kd=0.0, N=20.0), dt=0.1)
    pid.reset()
    u = pid.act(1.0)
    assert u > 0
    u2 = pid.act(-1.0)
    assert u2 < 0


def test_pid_integrator_accumulates_and_clamps():
    pid = PIDController(PIDGains(Kp=0.0, Ki=1.0, Kd=0.0, N=20.0), dt=0.1, integrator_limit=0.15)
    pid.reset()
    for _ in range(10):
        pid.act(1.0)
    # integrator should clamp, thus u ~= Ki * I <= Ki*limit
    u = pid.act(1.0)
    assert u <= 0.1500001
