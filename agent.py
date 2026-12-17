"""
agent.py  --  Smart Greenhouse Controller (Project 04)
=======================================================
Three controllers (agents) for the greenhouse in environment.py:

  1. SimpleReflexAgent  - IF-ELSE rules on the CURRENT percept only (the baseline)
  2. ModelBasedAgent    - keeps an internal state and PREDICTS the next hour
  3. UtilityBasedAgent  - tries all 8 actions, predicts each result and picks the
                          best trade-off between plant health and energy cost

All agents have the same interface:
    action = agent.act(percept)
        percept = {"day", "hour", "temperature", "moisture", "light"}   (from environment.py)
        action  = (heater, fan, sprinkler), each 0 or 1                 (as step() expects)

No machine learning is used. All decisions are made in this file.
The environment is only used to run the comparison (run_experiment).
"""

import math

from environment import (
    ALL_ACTIONS, HOURS_PER_DAY, NUM_DAYS,
    TEMP_IDEAL, MOISTURE_IDEAL, DAYLIGHT_START, DAYLIGHT_END,
    HEAT_EXCHANGE, SUN_HEATING, HEATER_EFFECT, FAN_EFFECT,
    EVAP_BASE, EVAP_TEMP, EVAP_LIGHT, SPRINKLER_EFFECT,
    plant_health, energy_used, run_experiment,
)

# ======================================================================
# SETTINGS
# ======================================================================

# --- Simple reflex: "strong sun" threshold (light % at which we act early) ---
STRONG_SUN = 70.0

# --- Model-based: what the agent knows about the typical climate (its prior knowledge) ---
# The agent cannot see the outdoor temperature. It only knows the typical daily
# pattern: average 14 C, swing of 6.5 C, warmest at 15:00, coldest at 03:00.
AVG_OUTDOOR_MEAN = 14.0
AVG_OUTDOOR_SWING = 6.5
BIAS_SMOOTHING = 0.5        # how fast the agent corrects its outdoor-temperature guess (0..1)
DEFAULT_CLOUD = 0.75        # first guess of how sunny the day is (0.5 cloudy .. 1.0 clear)

# --- Utility-based: weights of the utility formula ---
#   utility = HEALTH_WEIGHT * predicted_health  -  ENERGY_WEIGHT * energy_cost
HEALTH_WEIGHT = 1.0         # one point of plant health (0-100) is worth 1.0
ENERGY_WEIGHT = 2.0         # one unit of energy costs 2.0 utility points


# ======================================================================
# SMALL HELPER FUNCTIONS (used by the model-based agent)
# ======================================================================

def typical_outdoor_temp(hour):
    """The agent's guess of the outdoor temperature at a given hour (typical day)."""
    return AVG_OUTDOOR_MEAN + AVG_OUTDOOR_SWING * math.sin(2 * math.pi * (hour - 9) / HOURS_PER_DAY)


def daylight_shape(hour):
    """
    Shape of sunlight during the day: 0 at night, rises from sunrise to 1.0 at
    midday, falls back to 0 at sunset. (Light = 100 * cloudiness * shape.)
    """
    if DAYLIGHT_START <= hour < DAYLIGHT_END:
        return math.sin(math.pi * (hour - DAYLIGHT_START) / (DAYLIGHT_END - DAYLIGHT_START))
    return 0.0


# ======================================================================
# AGENT 1: SIMPLE REFLEX AGENT (also the BASELINE)
# ======================================================================

class SimpleReflexAgent:
    """
    Uses ONLY the current percept. No memory, no prediction.
    Condition-action rules:
      1. temperature below ideal range            -> heater ON
      2. temperature above ideal range, or strong sun and nearly too warm -> fan ON
      3. moisture below ideal range, or strong sun and nearly too dry     -> sprinkler ON
    """
    name = "Simple Reflex (baseline)"

    def __init__(self):
        self.last_reason = ""

    def reset(self):
        self.last_reason = ""

    def act(self, percept):
        temp = percept["temperature"]
        moisture = percept["moisture"]
        light = percept["light"]
        reasons = []

        # Rule 1: too cold -> heater
        heater = 0
        if temp < TEMP_IDEAL[0]:
            heater = 1
            reasons.append("temperature %.1f is below %.0f -> heater ON" % (temp, TEMP_IDEAL[0]))

        # Rule 2: too hot -> fan. In strong sun the greenhouse heats up quickly,
        # so the fan also starts a little early (within 2 C of the upper limit).
        fan = 0
        if temp > TEMP_IDEAL[1]:
            fan = 1
            reasons.append("temperature %.1f is above %.0f -> fan ON" % (temp, TEMP_IDEAL[1]))
        elif light >= STRONG_SUN and temp > TEMP_IDEAL[1] - 2:
            fan = 1
            reasons.append("strong sun (%.0f%%) and temperature %.1f is close to the limit -> fan ON"
                           % (light, temp))

        # Rule 3: too dry -> sprinkler. In strong sun the soil dries faster,
        # so the sprinkler also starts a little early (within 10 % of the lower limit).
        sprinkler = 0
        if moisture < MOISTURE_IDEAL[0]:
            sprinkler = 1
            reasons.append("moisture %.1f is below %.0f -> sprinkler ON" % (moisture, MOISTURE_IDEAL[0]))
        elif light >= STRONG_SUN and moisture < MOISTURE_IDEAL[0] + 10:
            sprinkler = 1
            reasons.append("strong sun (%.0f%%) and moisture %.1f is low -> sprinkler ON" % (light, moisture))

        self.last_reason = "; ".join(reasons) if reasons else "everything is fine -> all OFF"
        return (heater, fan, sprinkler)


# ======================================================================
# AGENT 2: MODEL-BASED AGENT
# ======================================================================

class ModelBasedAgent:
    """
    Keeps an INTERNAL STATE and uses an INTERNAL MODEL of the greenhouse.

    Internal state (updated after every hourly step):
      * last_percept, last_action, last_prediction - what happened one hour ago
      * history          - the previous percepts (last 24 hours)
      * outdoor_bias     - how much warmer/colder than "typical" it is outside today.
                           The agent cannot see the outdoor temperature, but it can
                           work it out from how the temperature changed last hour.
      * cloud_estimate   - how sunny today is, worked out from the light it measured.
      * prediction_errors - how wrong its last predictions were (for testing/report)

    Internal model:  predict_next(percept, action) predicts the next-hour
    temperature, soil moisture AND light.

    Decision: first predict the next hour with ALL devices OFF. Then act only on
    the PREDICTED problems (not on the current values) -> it reacts one hour earlier
    than the reflex agent.
    """
    name = "Model-Based"

    def __init__(self):
        self.reset()

    def reset(self):
        """Clear the internal state (start of a new experiment)."""
        self.history = []               # previous percepts
        self.last_percept = None
        self.last_action = None
        self.last_prediction = None     # what we predicted for the hour we are in now
        self.outdoor_bias = 0.0
        self.cloud_estimate = DEFAULT_CLOUD
        self.prediction_errors = []     # list of dicts: abs error of temp / moisture / light
        self.last_reason = ""

    # ---------------- the internal MODEL ----------------
    def predict_next(self, percept, action):
        """
        Predict the greenhouse one hour from now if `action` is applied now.
        Returns {"temperature", "moisture", "light"}. Does not change any state.
        """
        heater, fan, sprinkler = action
        temp = percept["temperature"]
        moisture = percept["moisture"]
        sun = percept["light"]
        hour = percept["hour"]

        # Outdoor temperature is NOT visible: guess = typical value for this hour
        # + the correction (bias) learned from the last hours.
        outside = typical_outdoor_temp(hour) + self.outdoor_bias

        # Same physical laws as the greenhouse (known to the designer)
        next_temp = (temp
                     + HEAT_EXCHANGE * (outside - temp)
                     + SUN_HEATING * sun
                     + heater * HEATER_EFFECT
                     - fan * FAN_EFFECT)

        evaporation = EVAP_BASE + EVAP_TEMP * max(temp, 0.0) + EVAP_LIGHT * sun
        next_moisture = moisture - evaporation + sprinkler * SPRINKLER_EFFECT
        next_moisture = min(100.0, max(0.0, next_moisture))

        # Light of the next hour = (how sunny today) x (daylight shape of the next hour)
        next_hour = (hour + 1) % HOURS_PER_DAY
        next_light = 100.0 * self.cloud_estimate * daylight_shape(next_hour)

        return {"temperature": next_temp, "moisture": next_moisture, "light": next_light}

    # ---------------- updating the internal state ----------------
    def _update_state(self, percept):
        """Called at the start of every hour with the new percept."""
        # 1. Check how good our last prediction was.
        if self.last_prediction is not None:
            self.prediction_errors.append({
                "temperature": abs(self.last_prediction["temperature"] - percept["temperature"]),
                "moisture": abs(self.last_prediction["moisture"] - percept["moisture"]),
                "light": abs(self.last_prediction["light"] - percept["light"]),
            })

        # 2. Work out last hour's outdoor temperature from what happened.
        #    We know the temperature law, so we solve it for the outdoor temperature.
        if self.last_percept is not None:
            prev = self.last_percept
            h, f, _ = self.last_action
            change = (percept["temperature"] - prev["temperature"]
                      - SUN_HEATING * prev["light"] - h * HEATER_EFFECT + f * FAN_EFFECT)
            outside_then = prev["temperature"] + change / HEAT_EXCHANGE
            observed_bias = outside_then - typical_outdoor_temp(prev["hour"])
            # smooth correction so one odd hour does not mislead the agent
            self.outdoor_bias = ((1 - BIAS_SMOOTHING) * self.outdoor_bias
                                 + BIAS_SMOOTHING * observed_bias)

        # 3. Work out how sunny today is (only when the sun is high enough to be reliable).
        shape = daylight_shape(percept["hour"])
        if shape > 0.2:
            self.cloud_estimate = percept["light"] / (100.0 * shape)

        # 4. Remember this percept (keep the last 24 hours only).
        self.history.append(percept)
        if len(self.history) > HOURS_PER_DAY:
            self.history.pop(0)

    # ---------------- decision ----------------
    def _choose_action(self, percept):
        """Rules on the PREDICTED next hour (all devices OFF)."""
        pred = self.predict_next(percept, (0, 0, 0))
        reasons = []

        heater = 0
        if pred["temperature"] < TEMP_IDEAL[0]:
            heater = 1
            reasons.append("predicted temperature %.1f < %.0f -> heater ON" % (pred["temperature"], TEMP_IDEAL[0]))

        fan = 0
        if pred["temperature"] > TEMP_IDEAL[1]:
            fan = 1
            reasons.append("predicted temperature %.1f > %.0f -> fan ON" % (pred["temperature"], TEMP_IDEAL[1]))

        sprinkler = 0
        if pred["moisture"] < MOISTURE_IDEAL[0]:
            sprinkler = 1
            reasons.append("predicted moisture %.1f < %.0f -> sprinkler ON" % (pred["moisture"], MOISTURE_IDEAL[0]))

        self.last_reason = "; ".join(reasons) if reasons else "prediction is fine -> all OFF"
        return (heater, fan, sprinkler)

    def act(self, percept):
        self._update_state(percept)                       # learn from the last hour
        action = self._choose_action(percept)             # decide
        self.last_percept = percept                       # remember for the next hour
        self.last_action = action
        self.last_prediction = self.predict_next(percept, action)
        return action


# ======================================================================
# AGENT 3: UTILITY-BASED AGENT
# ======================================================================

class UtilityBasedAgent(ModelBasedAgent):
    """
    Uses the same internal model as the model-based agent (so it inherits its
    memory and predict_next), but chooses differently:

    For each of the 8 actuator combinations:
        1. predict the next-hour state with the model
        2. predicted_health = plant_health(predicted temperature, moisture, light)
        3. energy = heater 3.0 + fan 1.0 + sprinkler 0.5 (only for devices that are ON)
        4. utility = HEALTH_WEIGHT * predicted_health - ENERGY_WEIGHT * energy
    It picks the action with the HIGHEST utility.

    Meaning of the weights (default health 1.0, energy 2.0):
      * Raising health by 1 point is worth 1.0 utility.
      * Using 1 unit of energy costs 2.0 utility.
      * So the heater (3.0 energy) costs 6.0 and is only switched on if it improves
        predicted plant health by MORE than 6 points. A small, harmless dip in
        temperature is tolerated to save energy.
      * Larger ENERGY_WEIGHT -> saves more energy, accepts lower health.
        Smaller ENERGY_WEIGHT -> protects the plant more, uses more energy.
    """
    name = "Utility-Based"

    def __init__(self, health_weight=HEALTH_WEIGHT, energy_weight=ENERGY_WEIGHT):
        self.health_weight = health_weight
        self.energy_weight = energy_weight
        super().__init__()

    def reset(self):
        super().reset()
        self.last_scores = []           # table of all 8 actions (for the app / report)

    def utility(self, percept, action):
        """
        Utility of one action. Returns (utility, predicted_health, energy).
        """
        pred = self.predict_next(percept, action)
        next_hour = (percept["hour"] + 1) % HOURS_PER_DAY
        health = plant_health(pred["temperature"], pred["moisture"], pred["light"], next_hour)
        energy = sum(energy_used(action))
        value = self.health_weight * health - self.energy_weight * energy
        return value, health, energy

    def _choose_action(self, percept):
        self.last_scores = []
        best_action = None
        best_value = None
        for action in ALL_ACTIONS:                    # all 8 combinations
            value, health, energy = self.utility(percept, action)
            self.last_scores.append({"action": action, "utility": value,
                                     "health": health, "energy": energy})
            if best_value is None or value > best_value:   # ties keep the first (cheaper) action
                best_value = value
                best_action = action
        self.last_reason = ("best of 8 actions: utility %.1f (predicted health %.1f, energy %.1f)"
                            % (best_value,
                               [s for s in self.last_scores if s["action"] == best_action][0]["health"],
                               sum(energy_used(best_action))))
        return best_action


# ======================================================================
# 30-DAY COMPARISON (used by app.py)
# ======================================================================

def make_agents(health_weight=HEALTH_WEIGHT, energy_weight=ENERGY_WEIGHT):
    """Create a FRESH set of the three agents (no memory from earlier runs)."""
    return {
        SimpleReflexAgent.name: SimpleReflexAgent(),
        ModelBasedAgent.name: ModelBasedAgent(),
        UtilityBasedAgent.name: UtilityBasedAgent(health_weight, energy_weight),
    }


def compare_agents(seed=0, num_days=NUM_DAYS,
                   health_weight=HEALTH_WEIGHT, energy_weight=ENERGY_WEIGHT):
    """
    Run all three agents for the full experiment (default 30 days = 720 hours).

    Fairness: every agent gets a fresh agent object and a fresh environment built
    from the SAME seed, so all three start from the same state and experience
    exactly the same weather (the weather does not depend on the agent's actions).

    Returns a dictionary: agent name -> result dictionary with
        "average_health", "total_energy", "energy_heater", "energy_fan",
        "energy_sprinkler", "health_by_day" (array), "energy_by_day" (array)
    """
    results = {}
    for name, agent in make_agents(health_weight, energy_weight).items():
        results[name] = run_experiment(agent, seed=seed, num_days=num_days)
    return results


# ======================================================================
# TESTS (run only when you run this file directly)
# ======================================================================
if __name__ == "__main__":
    import numpy as np
    from environment import GreenhouseEnv

    def p(hour, temp, moisture, light):
        """Build a percept in the same format as environment.get_percept()."""
        return {"day": 1, "hour": hour, "temperature": temp, "moisture": moisture, "light": light}

    # ---------------------------------------------------------------
    print("=== Test 1: Simple Reflex Agent decisions ===")
    reflex = SimpleReflexAgent()
    cases = [
        ("comfortable night", p(2, 22, 55, 0), (0, 0, 0)),
        ("cold night",        p(3, 15, 55, 0), (1, 0, 0)),
        ("hot day",           p(14, 30, 55, 80), (0, 1, 0)),
        ("dry soil",          p(2, 22, 30, 0), (0, 0, 1)),
        ("strong sun",        p(12, 25, 48, 90), (0, 1, 1)),
        ("cold and dry",      p(4, 12, 30, 0), (1, 0, 1)),
    ]
    for label, percept, expected in cases:
        action = reflex.act(percept)
        print("%-18s -> %s | %s" % (label, action, reflex.last_reason))
        assert action == expected, label
    print("PASS")

    # ---------------------------------------------------------------
    print("\n=== Test 2: Model-Based Agent predictions (predicted vs actual, first 8 hours) ===")
    env = GreenhouseEnv(seed=3)
    mb = ModelBasedAgent()
    percept = env.reset()
    for _ in range(8):
        hour_now = percept["hour"]
        action = mb.act(percept)
        pred = mb.last_prediction
        percept, done, info = env.step(action)
        print("hour %2d -> %2d action %s | predicted T %.2f M %.2f L %.1f | actual T %.2f M %.2f L %.1f"
              % (hour_now, percept["hour"], action, pred["temperature"], pred["moisture"], pred["light"],
                 percept["temperature"], percept["moisture"], percept["light"]))
    # run one more full day to measure the prediction quality
    for _ in range(24):
        action = mb.act(percept)
        percept, done, info = env.step(action)
    errs = mb.prediction_errors
    mae_t = np.mean([e["temperature"] for e in errs])
    mae_m = np.mean([e["moisture"] for e in errs])
    mae_l = np.mean([e["light"] for e in errs])
    print("average absolute error over %d predictions: temperature %.2f C | moisture %.2f %% | light %.2f %%"
          % (len(errs), mae_t, mae_m, mae_l))
    assert mae_m < 0.1 and mae_t < 1.5 and mae_l < 10
    print("PASS (all three variables are predicted; memory holds %d percepts)" % len(mb.history))

    # ---------------------------------------------------------------
    print("\n=== Test 3: Utility-Based Agent decisions ===")
    # Each case below is a separate situation, so every case gets a FRESH agent
    # (otherwise the agent would treat the cases as consecutive hours).
    def decide(percept, health_weight=HEALTH_WEIGHT, energy_weight=ENERGY_WEIGHT):
        agent = UtilityBasedAgent(health_weight, energy_weight)
        return agent.act(percept), agent

    for label, percept, expected in [
        ("comfortable night", p(2, 22, 55, 0), (0, 0, 0)),
        ("very cold night",   p(3, 8, 55, 0),  (1, 0, 0)),
        ("very dry soil",     p(2, 22, 20, 0), (0, 0, 1)),
        ("hot afternoon",     p(14, 32, 55, 90), (0, 1, 0)),
    ]:
        action, agent = decide(percept)
        print("%-18s -> %s | %s" % (label, action, agent.last_reason))
        assert action == expected, label
    # utility table for the very cold night
    _, agent = decide(p(3, 8, 55, 0))
    print("utility table for a very cold night (temperature 8 C):")
    for row in agent.last_scores:
        print("   action %s -> health %6.2f | energy %.1f | utility %7.2f"
              % (row["action"], row["health"], row["energy"], row["utility"]))
    # the trade-off: change the weights on the same situation
    cold = p(3, 15, 55, 0)
    lazy_action, _ = decide(cold, health_weight=1.0, energy_weight=100.0)   # energy very expensive
    rich_action, _ = decide(cold, health_weight=1.0, energy_weight=0.0)     # energy is free
    print("cold night (15 C): energy weight 100 ->", lazy_action, "| energy weight 0 ->", rich_action)
    assert lazy_action == (0, 0, 0) and rich_action[0] == 1
    print("PASS (weights change the decision)")

    # ---------------------------------------------------------------
    print("\n=== Test 4: all three agents working with environment.py (first 24 hours) ===")
    for name, agent in make_agents().items():
        env = GreenhouseEnv(seed=1)
        percept = env.reset()
        for _ in range(24):
            percept, done, info = env.step(agent.act(percept))
        print("%-26s after 24 h: day %d hour %d | T %.1f M %.1f | health %.1f | energy %.1f"
              % (name, percept["day"], percept["hour"], percept["temperature"],
                 percept["moisture"], env.average_health, env.total_energy))
        assert env.t == 24
    print("PASS")

    # ---------------------------------------------------------------
    print("\n=== Test 5: full 30-day simulation for each agent ===")
    results = compare_agents(seed=1)
    for name, r in results.items():
        print("%-26s days logged: %d | hours: %d" % (name, len(r["health_by_day"]),
                                                      len(r["health_by_day"]) * HOURS_PER_DAY))
        assert len(r["health_by_day"]) == 30 and len(r["energy_by_day"]) == 30
        assert 0 <= r["average_health"] <= 100
    print("PASS")

    # ---------------------------------------------------------------
    print("\n=== Test 6: fair comparison (identical start and weather for all agents) ===")
    class Recorder:
        """Test helper: wraps an agent and records every percept it is shown."""
        def __init__(self, agent):
            self.agent = agent
            self.seen = []
        def act(self, percept):
            self.seen.append((percept["day"], percept["hour"], percept["light"]))
            self.first = getattr(self, "first", percept)
            return self.agent.act(percept)

    recorders = {}
    for name, agent in make_agents().items():
        rec = Recorder(agent)
        run_experiment(rec, seed=5)
        recorders[name] = rec
    names = list(recorders)
    same_start = all(recorders[n].first == recorders[names[0]].first for n in names)
    same_sky = all(recorders[n].seen == recorders[names[0]].seen for n in names)
    print("same initial percept:", same_start, "| same day/hour/light for all 720 hours:", same_sky)
    assert same_start and same_sky
    print("PASS")

    # ---------------------------------------------------------------
    print("\n=== Test 7: reproducibility (same seed -> same results) ===")
    a = compare_agents(seed=11)
    b = compare_agents(seed=11)
    c = compare_agents(seed=12)
    repro = all(a[n]["average_health"] == b[n]["average_health"] and
                a[n]["total_energy"] == b[n]["total_energy"] for n in a)
    differs = any(a[n]["average_health"] != c[n]["average_health"] for n in a)
    print("seed 11 twice identical:", repro, "| seed 12 gives different results:", differs)
    assert repro and differs
    print("PASS")

    # ---------------------------------------------------------------
    print("\n=== Test 8: FINAL COMPARISON (seed 1, 30 days = 720 hours) ===")
    print("%-26s %-15s %-13s %-9s %-7s %-10s" %
          ("Controller", "Avg health (%)", "Total energy", "Heater", "Fan", "Sprinkler"))
    for name, r in results.items():
        print("%-26s %-15.2f %-13.1f %-9.1f %-7.1f %-10.1f" %
              (name, r["average_health"], r["total_energy"],
               r["energy_heater"], r["energy_fan"], r["energy_sprinkler"]))
    print("\nALL TESTS PASSED")