from __future__ import annotations

from typing import Any, Dict, List

from ..controllers import (
    PIDController,
    PIDGains,
    FuzzyPIDController,
    FuzzyRules,
    SafeRLGainSupervisor,
    RLSupervisorConfig,
    load_gains,
    MenuAction,
)
from ..rl import QLearningConfig, StateDiscretizer
from .common import PIDPolicy, FuzzyPIDPolicy, Controller


def make_controller(ctrl_cfg: Dict[str, Any], dt: float) -> tuple[str, Controller]:
    """Build a Controller from a controller YAML dict.

    Returns: (controller_name, controller_instance)
    """
    c = ctrl_cfg.get("controller", ctrl_cfg)
    ctype = str(c.get("type", "pid"))
    name = str(c.get("name", ctype))

    aw = c.get("anti_windup", {}) or {}
    integrator_limit = float(aw.get("integrator_limit", 1e6))

    if ctype == "pid":
        g = c.get("gains", {})
        gains = PIDGains(
            Kp=float(g.get("Kp", 1.0)),
            Ki=float(g.get("Ki", 0.0)),
            Kd=float(g.get("Kd", 0.0)),
            N=float(g.get("N", 25.0)),
        )
        pid = PIDController(gains=gains, dt=dt, integrator_limit=integrator_limit)
        return name, PIDPolicy(pid)

    if ctype == "fuzzypid":
        bg = c.get("base_gains", {})
        base = PIDGains(
            Kp=float(bg.get("Kp", 1.0)),
            Ki=float(bg.get("Ki", 0.0)),
            Kd=float(bg.get("Kd", 0.0)),
            N=float(bg.get("N", 25.0)),
        )
        rules_d = c.get("rules", {}) or {}
        # Support either explicit FuzzyRules fields or boost maxima
        if any(k in rules_d for k in ("kp_up", "kp_down", "ki_up", "ki_down", "kd_up", "kd_down")):
            rules = FuzzyRules(**{k: rules_d[k] for k in rules_d if hasattr(FuzzyRules, k)})
        else:
            kp_boost = float(rules_d.get("kp_boost_max", 0.20))
            ki_boost = float(rules_d.get("ki_boost_max", 0.20))
            kd_boost = float(rules_d.get("kd_boost_max", 0.15))
            rules = FuzzyRules(
                kp_up=1.0 + kp_boost,
                kp_down=max(0.0, 1.0 - kp_boost),
                ki_up=1.0 + ki_boost,
                ki_down=max(0.0, 1.0 - ki_boost),
                kd_up=1.0 + kd_boost,
                kd_down=max(0.0, 1.0 - kd_boost),
            )
        ctrl = FuzzyPIDController(base_gains=base, dt=dt, rules=rules)
        # apply integrator limit by reaching into inner PID
        ctrl.pid.integrator_limit = integrator_limit
        return name, FuzzyPIDPolicy(ctrl)

    if ctype == "rl_supervisor":
        # Build menu
        menu_specs = c.get("menu", [])
        base_gains_map: Dict[str, PIDGains] = {}
        menu: List[MenuAction] = []

        for spec in menu_specs:
            nm = str(spec["name"])
            if "gains_source" in spec:
                g = load_gains(spec["gains_source"])
            elif "source" in spec:
                g = load_gains(spec["source"])
            else:
                base_name = str(spec.get("base"))
                if base_name not in base_gains_map:
                    raise ValueError(f"Unknown base gains '{base_name}' for menu item '{nm}'")
                g0 = base_gains_map[base_name]
                scale = float(spec.get("scale", 1.0))
                scale_N = float(spec.get("scale_N", 1.0))
                g = PIDGains(Kp=g0.Kp * scale, Ki=g0.Ki * scale, Kd=g0.Kd * scale, N=g0.N * scale_N)

            base_gains_map[nm] = g
            menu.append(MenuAction(name=nm, gains=g))

        # RL config
        rl = c.get("rl", {}) or {}

        # --- Safety: restrict integral gain (Ki) to avoid windup under saturation ---
        # The manuscript and empirical runs often show PD-dominant behavior (Ki ~ 0) under
        # actuator limits; allowing RL to pick large Ki can lock u at +/-u_limit.
        # Defaults are intentionally conservative.
        safe_ki_mode = str(rl.get("safe_ki_mode", "fixed")).lower()  # fixed | free
        safe_ki_value = float(rl.get("safe_ki_value", 0.0))
        q_cfg = QLearningConfig(
            lr=float(rl.get("lr", 0.1)),
            gamma=float(rl.get("gamma", 0.95)),
            epsilon_start=float(rl.get("epsilon_start", 1.0)),
            epsilon_end=float(rl.get("epsilon_end", 0.05)),
            epsilon_decay_steps=int(rl.get("epsilon_decay_steps", 5000)),
        )
        bins = rl.get("bins", {}) or {}
        discretizer = StateDiscretizer(
            e_edges=tuple(float(x) for x in bins.get("abs_e", (0.1, 0.5))),
            de_edges=tuple(float(x) for x in bins.get("abs_de", (0.2,))),
        )
        rew = rl.get("reward", {}) or {}
        sup_cfg = RLSupervisorConfig(
            decision_period_s=float(c.get("decision_period_s", 1.0)),
            lam_effort=float(rew.get("effort_weight", 0.01)),
            mu_saturation=float(rew.get("sat_penalty", 5.0)),
            switch_penalty=float(rew.get("switch_penalty", 0.0)),
            min_dwell_windows=int(rew.get("min_dwell_windows", 1)),
        )

        # Apply Ki restriction to the menu (after parsing all entries)
        if safe_ki_mode == "fixed":
            menu = [MenuAction(name=a.name, gains=PIDGains(Kp=a.gains.Kp, Ki=safe_ki_value, Kd=a.gains.Kd, N=a.gains.N)) for a in menu]

        sup = SafeRLGainSupervisor(menu=menu, dt=dt, cfg=sup_cfg, q_cfg=q_cfg, discretizer=discretizer)
        # apply integrator limit to PID inside supervisor
        sup.pid.integrator_limit = integrator_limit
        return name, sup

    raise ValueError(f"Unknown controller type: {ctype}")
