"""
data_generator.py
------------------
Generates a synthetic (but realistically-behaved) time-series dataset that mimics
a paper machine going through many grade-change events.

Why synthetic data?
Real QCS / DCS historian, MIS and scanner data was not provided with the hackathon
brief, so this generator produces data with the SAME statistical relationships
described in the brief:
    - Stock flow, filler flow, steam pressure, machine speed drive Basis Weight,
      Moisture, Ash and Caliper.
    - A grade change forces step changes in setpoints, and the process variables
      ramp towards new targets with first-order + delay dynamics and noise.
    - A "hidden" (undocumented) coupling is injected between furnish consistency
      (an unmeasured disturbance) and both Ash and Caliper, so the correlation
      engine has something genuine to discover that is NOT one of the four
      documented control loops.

Run directly to write data/process_history.csv:
    python -m data.data_generator
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# Documented / "known" loops per the brief (used later so the correlation
# engine can label a correlation as "known" vs "new/hidden")
KNOWN_LOOPS = {
    ("stock_flow", "basis_weight"),
    ("filler_flow", "ash"),
    ("steam_pressure", "moisture"),
    ("machine_speed", "basis_weight"),
}

GRADES = {
    "G20": {"basis_weight": 60, "moisture": 6.0, "ash": 12.0, "caliper": 90},
    "G35": {"basis_weight": 80, "moisture": 6.5, "ash": 14.0, "caliper": 110},
    "G50": {"basis_weight": 100, "moisture": 7.0, "ash": 16.0, "caliper": 130},
    "G70": {"basis_weight": 120, "moisture": 7.2, "ash": 10.0, "caliper": 150},
}
GRADE_NAMES = list(GRADES.keys())


def _first_order_step(current, target, tau, dt=1.0, noise=0.0):
    """Simple first-order-lag response towards a target, plus gaussian noise."""
    current = current + (target - current) * (dt / tau)
    return current + RNG.normal(0, noise)


def simulate(n_events=60, minutes_per_event=45, seed=42):
    global RNG
    RNG = np.random.default_rng(seed)

    rows = []
    t_global = 0
    prev_grade = RNG.choice(GRADE_NAMES)

    # State variables persist between events (continuous machine run)
    state = {
        "basis_weight": GRADES[prev_grade]["basis_weight"],
        "moisture": GRADES[prev_grade]["moisture"],
        "ash": GRADES[prev_grade]["ash"],
        "caliper": GRADES[prev_grade]["caliper"],
        "stock_flow": 50.0,
        "filler_flow": 10.0,
        "steam_pressure": 40.0,
        "machine_speed": 900.0,
        "furnish_consistency": 4.0,  # unmeasured disturbance
    }

    for event_id in range(n_events):
        new_grade = RNG.choice([g for g in GRADE_NAMES if g != prev_grade])
        target = GRADES[new_grade]

        # target setpoints for manipulated variables, derived loosely from grade target
        sp_stock_flow = 40 + target["basis_weight"] * 0.5
        sp_filler_flow = 5 + target["ash"] * 0.6
        sp_steam_pressure = 30 + target["moisture"] * 2.0
        sp_machine_speed = 1000 - target["basis_weight"] * 1.2

        # An occasional "disturbance scenario": furnish consistency drifts during
        # the transition, which is not one of the documented loops but genuinely
        # affects Ash and Caliper -> the correlation engine should surface this.
        disturbance_event = RNG.random() < 0.35
        furnish_target = state["furnish_consistency"] + (RNG.normal(0.6, 0.3) if disturbance_event else 0.0)

        # Some actuator saturation events (e.g., filler valve maxed out)
        actuator_saturated = RNG.random() < 0.15

        for minute in range(minutes_per_event):
            t_global += 1
            time_since_change = minute

            # Ramp manipulated (actuator) variables towards new setpoints
            state["stock_flow"] = _first_order_step(state["stock_flow"], sp_stock_flow, tau=8, noise=0.4)
            eff_filler_target = sp_filler_flow * (0.92 if actuator_saturated else 1.0)
            state["filler_flow"] = _first_order_step(state["filler_flow"], eff_filler_target, tau=10, noise=0.3)
            state["steam_pressure"] = _first_order_step(state["steam_pressure"], sp_steam_pressure, tau=6, noise=0.5)
            state["machine_speed"] = _first_order_step(state["machine_speed"], sp_machine_speed, tau=12, noise=1.5)
            state["furnish_consistency"] = _first_order_step(state["furnish_consistency"], furnish_target, tau=15, noise=0.05)

            # Quality variables respond to manipulated variables (documented loops)
            # plus the hidden furnish-consistency disturbance.
            bw_target = target["basis_weight"] + (state["stock_flow"] - sp_stock_flow) * 0.6 \
                        - (state["machine_speed"] - sp_machine_speed) * 0.05
            state["basis_weight"] = _first_order_step(state["basis_weight"], bw_target, tau=5, noise=0.5)

            moisture_target = target["moisture"] + (state["steam_pressure"] - sp_steam_pressure) * -0.02
            state["moisture"] = _first_order_step(state["moisture"], moisture_target, tau=7, noise=0.08)

            ash_target = target["ash"] + (state["filler_flow"] - sp_filler_flow) * 0.15 \
                         + (state["furnish_consistency"] - 4.0) * 0.8  # hidden coupling
            state["ash"] = _first_order_step(state["ash"], ash_target, tau=9, noise=0.15)

            caliper_target = target["caliper"] + (state["moisture"] - target["moisture"]) * 3.0 \
                              + (state["furnish_consistency"] - 4.0) * 4.0  # hidden coupling
            state["caliper"] = _first_order_step(state["caliper"], caliper_target, tau=6, noise=0.8)

            deviation_pct = abs(state["basis_weight"] - target["basis_weight"]) / target["basis_weight"] * 100
            off_spec = deviation_pct > 2.5

            rows.append({
                "t": t_global,
                "event_id": event_id,
                "from_grade": prev_grade,
                "to_grade": new_grade,
                "time_since_grade_change": time_since_change,
                "basis_weight": round(state["basis_weight"], 3),
                "basis_weight_setpoint": target["basis_weight"],
                "stock_flow": round(state["stock_flow"], 3),
                "filler_flow": round(state["filler_flow"], 3),
                "steam_pressure": round(state["steam_pressure"], 3),
                "machine_speed": round(state["machine_speed"], 3),
                "moisture": round(state["moisture"], 3),
                "ash": round(state["ash"], 3),
                "caliper": round(state["caliper"], 3),
                "furnish_consistency": round(state["furnish_consistency"], 3),
                "recipe_bw_min": round(target["basis_weight"] * 0.975, 2),
                "recipe_bw_max": round(target["basis_weight"] * 1.025, 2),
                "actuator_saturated": int(actuator_saturated),
                "disturbance_event": int(disturbance_event),
                "deviation_pct": round(deviation_pct, 3),
                "off_spec": int(off_spec),
            })

        prev_grade = new_grade

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    df = simulate()
    out_path = "data/process_history.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows across {df['event_id'].nunique()} grade-change events to {out_path}")
    print(f"Off-spec rate: {df['off_spec'].mean():.1%}")
