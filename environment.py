"""
environment.py  --  Smart Greenhouse Controller (Project 04)
=============================================================
This file is the "world" of the project. It contains NO agent logic and
does NOT import agent.py.

What it provides:
  * 3 simulated variables: temperature (C), soil moisture (%), light (%)
  * 24 hourly steps per day, 30 days per experiment (720 hours)
  * 3 actuators: heater, fan, sprinkler (each ON=1 / OFF=0)
  * plant health (0-100) from temperature, moisture and light
  * energy used by heater, fan and sprinkler
  * reset(), get_percept(), step(action)
  * reproducible weather from a seed

Design decisions:
  * The greenhouse is NOT reset at midnight. Day 2 starts with the state
    in which day 1 ended. Only reset() restarts the whole experiment.
  * The weather is generated from the seed BEFORE the experiment starts and
    never depends on the agent's actions. So every agent that uses the same
    seed gets exactly the same weather and the same initial state.

How agent.py will use this file (the "interface"):
    env = GreenhouseEnv(seed=1)
    percept = env.get_percept()              # dict with day, hour, temperature, moisture, light
    action = agent.act(percept)              # tuple (heater, fan, sprinkler), each 0 or 1
    percept, done, info = env.step(action)
"""

import numpy as np

# ======================================================================
# CONSTANTS
# ======================================================================

HOURS_PER_DAY = 24
NUM_DAYS = 30                       # length of one experiment (30 days = 720 hours)

# --- Initial greenhouse state (same for every agent -> fair comparison) ---
INITIAL_TEMPERATURE = 22.0          # degrees Celsius
INITIAL_MOISTURE = 55.0             # soil moisture in percent (0-100)

# --- What the plant likes ---
TEMP_IDEAL = (18.0, 26.0)           # ideal temperature range (C)
MOISTURE_IDEAL = (40.0, 70.0)       # ideal soil moisture range (%)
LIGHT_IDEAL_MIN = 40.0              # in daytime the plant wants at least this light (%)
DAYLIGHT_START = 6                  # sun rises at 06:00
DAYLIGHT_END = 18                   # sun sets at 18:00

# --- Plant health settings ---
TEMP_TOLERANCE = 10.0               # health reaches 0 when temperature is 10 C outside the ideal range
MOISTURE_TOLERANCE = 30.0           # health reaches 0 when moisture is 30 % outside the ideal range
HEALTH_WEIGHTS = {"temperature": 0.4, "moisture": 0.4, "light": 0.2}   # sum = 1.0

# --- Energy used per hour when a device is ON ---
HEATER_COST = 3.0
FAN_COST = 1.0
SPRINKLER_COST = 0.5

# --- Physics of the greenhouse (simple, easy to explain) ---
HEAT_EXCHANGE = 0.3     # fraction of the (outside - inside) gap that is closed each hour
SUN_HEATING = 0.03      # degrees gained per hour per unit of light (light 100 -> +3 C)
HEATER_EFFECT = 4.0     # heater adds this many degrees per hour
FAN_EFFECT = 3.0        # fan removes this many degrees per hour
EVAP_BASE = 0.5         # moisture lost per hour even at night
EVAP_TEMP = 0.02        # extra moisture lost per hour per degree C
EVAP_LIGHT = 0.02       # extra moisture lost per hour per unit of light
SPRINKLER_EFFECT = 10.0 # moisture gained per hour when the sprinkler is ON

# All 8 possible actions (heater, fan, sprinkler). Handy for agent.py later.
ALL_ACTIONS = [(h, f, s) for h in (0, 1) for f in (0, 1) for s in (0, 1)]


# ======================================================================
# WEATHER
# ======================================================================

def generate_weather(seed, num_days=NUM_DAYS):
    """
    Create the whole weather schedule for the experiment in advance.

    Returns two numpy arrays (outdoor_temp, light), each of length
    num_days * 24 + 1.  The "+1" is so that the very last step can still
    look at the light of the "next hour".

    Index t = day * 24 + hour  (day starts at 0).

    The same seed always gives exactly the same weather.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(HOURS_PER_DAY)

    temp_days = []
    light_days = []
    # one extra day is generated so we have the extra "+1" hour available
    for _ in range(num_days + 1):
        # Every day has its own character: warm/cold and sunny/cloudy
        mean_temp = rng.uniform(8.0, 20.0)      # average outside temperature
        swing = rng.uniform(5.0, 8.0)           # difference between day and night
        cloud = rng.uniform(0.5, 1.0)           # 1.0 = clear sky, 0.5 = cloudy

        # Outside temperature: coldest at 03:00, warmest at 15:00, plus small noise
        temp = mean_temp + swing * np.sin(2 * np.pi * (hours - 9) / HOURS_PER_DAY)
        temp = temp + rng.normal(0.0, 0.5, HOURS_PER_DAY)

        # Light (%): zero at night, a smooth bump between sunrise and sunset.
        # So light changes according to the simulated hour.
        is_day = (hours >= DAYLIGHT_START) & (hours < DAYLIGHT_END)
        bump = np.sin(np.pi * (hours - DAYLIGHT_START) / (DAYLIGHT_END - DAYLIGHT_START))
        light = np.where(is_day, 100.0 * cloud * bump, 0.0)

        temp_days.append(temp)
        light_days.append(light)

    outdoor_temp = np.concatenate(temp_days)[: num_days * HOURS_PER_DAY + 1]
    light = np.concatenate(light_days)[: num_days * HOURS_PER_DAY + 1]
    return outdoor_temp, light


# ======================================================================
# PLANT HEALTH AND ENERGY (simple functions)
# ======================================================================

def range_score(value, low, high, tolerance):
    """
    Score from 0 to 100 for one variable.
      * inside the ideal range [low, high]  -> 100
      * outside: drops in a straight line and reaches 0 when the value is
        `tolerance` away from the range.
    """
    if low <= value <= high:
        return 100.0
    distance = (low - value) if value < low else (value - high)
    return max(0.0, 100.0 * (1.0 - distance / tolerance))


def light_score(light, hour):
    """
    Score from 0 to 100 for light.
      * at night the plant does not need light -> 100
      * in the daytime: 100 when light >= LIGHT_IDEAL_MIN, less when it is dimmer.
    """
    if DAYLIGHT_START <= hour < DAYLIGHT_END:
        return min(100.0, 100.0 * light / LIGHT_IDEAL_MIN)
    return 100.0


def plant_health(temperature, moisture, light, hour):
    """
    Plant health (0-100 %) = weighted average of the three scores:
        40 % temperature + 40 % moisture + 20 % light
    The result is always kept within 0-100.
    """
    t_score = range_score(temperature, TEMP_IDEAL[0], TEMP_IDEAL[1], TEMP_TOLERANCE)
    m_score = range_score(moisture, MOISTURE_IDEAL[0], MOISTURE_IDEAL[1], MOISTURE_TOLERANCE)
    l_score = light_score(light, hour)
    health = (HEALTH_WEIGHTS["temperature"] * t_score
              + HEALTH_WEIGHTS["moisture"] * m_score
              + HEALTH_WEIGHTS["light"] * l_score)
    return min(100.0, max(0.0, health))


def energy_used(action):
    """
    Energy used in ONE hour for an action (heater, fan, sprinkler).
    Returns (heater_energy, fan_energy, sprinkler_energy).
    A device that is OFF uses 0 energy.
    """
    heater, fan, sprinkler = action
    return (heater * HEATER_COST, fan * FAN_COST, sprinkler * SPRINKLER_COST)


# ======================================================================
# THE ENVIRONMENT CLASS
# ======================================================================

class GreenhouseEnv:
    """
    The greenhouse world.

    Percept (what the agent sees):
        {"day", "hour", "temperature", "moisture", "light"}
        (the agent does NOT see the outdoor temperature)

    Action (what the agent does) = tuple of three 0/1 values:
        (heater, fan, sprinkler)      e.g. (1, 0, 1) = heater ON, fan OFF, sprinkler ON
    """

    def __init__(self, seed=0, num_days=NUM_DAYS):
        self.seed = seed
        self.num_days = num_days
        self.total_steps = num_days * HOURS_PER_DAY
        # Weather is created once here; reset() reuses it, so the weather of
        # a given seed never changes between runs.
        self.outdoor_temp, self.light = generate_weather(seed, num_days)
        self.reset()

    # ---- reset: restart the COMPLETE experiment ----
    def reset(self, seed=None):
        """
        Restart the whole experiment: back to day 1, hour 0, the initial
        state, and all energy / health records cleared.
        If a new seed is given, new weather is generated.
        Returns the first percept.
        """
        if seed is not None and seed != self.seed:
            self.seed = seed
            self.outdoor_temp, self.light = generate_weather(seed, self.num_days)
        self.t = 0                              # global hour counter (0 .. total_steps)
        self.temperature = INITIAL_TEMPERATURE
        self.moisture = INITIAL_MOISTURE
        # records of the experiment (one entry per simulated hour)
        self.health_log = []                    # plant health after each hour
        self.energy_log = []                    # total energy used in each hour
        self.energy_heater = 0.0                # running totals per device
        self.energy_fan = 0.0
        self.energy_sprinkler = 0.0
        return self.get_percept()

    # ---- helper properties ----
    @property
    def hour(self):
        """Hour of the day (0-23)."""
        return self.t % HOURS_PER_DAY

    @property
    def day(self):
        """Day number, starting from 1."""
        return min(self.t // HOURS_PER_DAY + 1, self.num_days)

    @property
    def done(self):
        """True when all days of the experiment have been simulated."""
        return self.t >= self.total_steps

    @property
    def total_energy(self):
        """Total energy used so far by heater + fan + sprinkler."""
        return self.energy_heater + self.energy_fan + self.energy_sprinkler

    @property
    def average_health(self):
        """Average plant health (0-100) over all hours simulated so far."""
        if not self.health_log:
            return 0.0
        return float(np.mean(self.health_log))

    # ---- percept ----
    def get_percept(self):
        """What the agent can observe right now."""
        return {
            "day": self.day,
            "hour": self.hour,
            "temperature": round(float(self.temperature), 2),
            "moisture": round(float(self.moisture), 2),
            "light": round(float(self.light[self.t]), 2),
        }

    # ---- step: apply the action for one hour ----
    def step(self, action):
        """
        Apply (heater, fan, sprinkler) for one hour and move to the next hour.

        Returns: (next_percept, done, info)
        info = {"outdoor_temp", "action", "health", "energy"} for the hour
        that was just simulated (outdoor_temp is for display only).
        """
        if self.done:
            raise RuntimeError("Experiment finished. Call reset() first.")

        heater, fan, sprinkler = action
        for a in (heater, fan, sprinkler):
            if a not in (0, 1):
                raise ValueError("Each action value must be 0 or 1")

        outside = float(self.outdoor_temp[self.t])   # outdoor temperature this hour
        sun = float(self.light[self.t])               # light this hour

        # Temperature: moves towards the outside temperature, is warmed by
        # the sun, warmed by the heater and cooled by the fan.
        new_temp = (self.temperature
                    + HEAT_EXCHANGE * (outside - self.temperature)
                    + SUN_HEATING * sun
                    + heater * HEATER_EFFECT
                    - fan * FAN_EFFECT)

        # Moisture: soil dries faster when it is hot and sunny; sprinkler adds water.
        evaporation = (EVAP_BASE
                       + EVAP_TEMP * max(self.temperature, 0.0)
                       + EVAP_LIGHT * sun)
        new_moisture = self.moisture - evaporation + sprinkler * SPRINKLER_EFFECT
        new_moisture = min(100.0, max(0.0, new_moisture))   # keep within 0-100 %

        # Save the new state. Nothing is reset at midnight, so the next day
        # automatically starts from this state (continuity).
        self.temperature = new_temp
        self.moisture = new_moisture
        self.t += 1                                  # now we are in the next hour

        # Energy used during the hour that just passed
        e_heater, e_fan, e_sprinkler = energy_used((heater, fan, sprinkler))
        hour_energy = e_heater + e_fan + e_sprinkler
        self.energy_heater += e_heater
        self.energy_fan += e_fan
        self.energy_sprinkler += e_sprinkler
        self.energy_log.append(hour_energy)

        # Plant health of the new state (light and hour of the new hour)
        health = plant_health(self.temperature, self.moisture,
                              float(self.light[self.t]), self.hour)
        self.health_log.append(health)

        info = {"outdoor_temp": round(outside, 2),
                "action": (heater, fan, sprinkler),
                "health": round(health, 2),
                "energy": hour_energy}
        return self.get_percept(), self.done, info


# ======================================================================
# RUNNER: run one controller for the whole experiment
# ======================================================================

def run_experiment(agent, seed=0, num_days=NUM_DAYS):
    """
    Run one agent for the full experiment (default 30 days) and return a
    summary. The agent only needs a method  act(percept) -> (heater, fan, sprinkler).

    Because the environment is created from the same seed, every agent that
    is run with the same seed sees the same initial state and the same weather.
    """
    env = GreenhouseEnv(seed=seed, num_days=num_days)
    percept = env.reset()
    done = False
    while not done:
        action = agent.act(percept)
        percept, done, info = env.step(action)

    # Daily averages: reshape the hourly logs into (days, 24) and average / sum.
    health_by_day = np.array(env.health_log).reshape(num_days, HOURS_PER_DAY).mean(axis=1)
    energy_by_day = np.array(env.energy_log).reshape(num_days, HOURS_PER_DAY).sum(axis=1)
    return {
        "average_health": env.average_health,
        "total_energy": env.total_energy,
        "energy_heater": env.energy_heater,
        "energy_fan": env.energy_fan,
        "energy_sprinkler": env.energy_sprinkler,
        "health_by_day": health_by_day,
        "energy_by_day": energy_by_day,
    }


# ======================================================================
# TESTS (run only when you run this file directly)
# ======================================================================
if __name__ == "__main__":

    class DoNothingAgent:
        """Test-only helper (NOT an AI agent): always keeps every device OFF."""
        def act(self, percept):
            return (0, 0, 0)

    print("=== Test 1: initial greenhouse state ===")
    env = GreenhouseEnv(seed=42)
    print(env.get_percept())
    assert env.get_percept() == {"day": 1, "hour": 0, "temperature": 22.0,
                                 "moisture": 55.0, "light": 0.0}
    print("PASS")

    print("\n=== Test 2: one hourly step (all devices OFF) ===")
    percept, done, info = env.step((0, 0, 0))
    print(percept)
    print(info)
    assert percept["hour"] == 1 and percept["day"] == 1 and not done
    print("PASS")

    print("\n=== Test 3: heater, fan and sprinkler (same start, one hour each) ===")
    results = {}
    for name, action in [("off", (0, 0, 0)), ("heater", (1, 0, 0)),
                         ("fan", (0, 1, 0)), ("sprinkler", (0, 0, 1))]:
        e = GreenhouseEnv(seed=42)
        p, _, inf = e.step(action)
        results[name] = p
        print(f"{name:9s} -> temp {p['temperature']:6.2f} | moisture {p['moisture']:6.2f} "
              f"| health {inf['health']:6.2f} | energy {inf['energy']}")
    assert results["heater"]["temperature"] > results["off"]["temperature"]
    assert results["fan"]["temperature"] < results["off"]["temperature"]
    assert results["sprinkler"]["moisture"] > results["off"]["moisture"]
    print("PASS (heater warms, fan cools, sprinkler wets)")

    print("\n=== Test 4: 24-hour day transition (state must continue) ===")
    env.reset()
    for _ in range(23):
        env.step((0, 0, 0))
    before = env.get_percept()
    env.step((0, 0, 0))
    after = env.get_percept()
    print("day 1 hour 23:", before)
    print("day 2 hour 0 :", after)
    assert before["day"] == 1 and before["hour"] == 23
    assert after["day"] == 2 and after["hour"] == 0
    assert abs(after["temperature"] - before["temperature"]) < 5   # no jump back to 22
    assert after["moisture"] < before["moisture"]                  # continued drying, no refill
    print("PASS")

    print("\n=== Test 5: continuous 30-day simulation ===")
    env.reset()
    steps = 0
    while not env.done:
        env.step((0, 0, 1) if env.moisture < 40 else (0, 0, 0))   # simple fixed rule (test only)
        steps += 1
    print("steps:", steps, "| day:", env.day, "| done:", env.done)
    print("average health: %.2f | total energy: %.1f" % (env.average_health, env.total_energy))
    assert steps == 720 and env.done
    assert len(env.health_log) == 720 and len(env.energy_log) == 720
    assert all(0.0 <= h <= 100.0 for h in env.health_log)
    print("PASS")

    print("\n=== Test 6: reset restarts the complete experiment ===")
    first = env.reset()
    print(first)
    assert first == {"day": 1, "hour": 0, "temperature": 22.0, "moisture": 55.0, "light": 0.0}
    assert env.total_energy == 0.0 and env.health_log == [] and not env.done
    print("PASS")

    print("\n=== Test 7: same seed -> same weather and same initial state ===")
    a = GreenhouseEnv(seed=7)
    b = GreenhouseEnv(seed=7)
    c = GreenhouseEnv(seed=8)
    same = np.array_equal(a.outdoor_temp, b.outdoor_temp) and np.array_equal(a.light, b.light)
    different = not np.array_equal(a.outdoor_temp, c.outdoor_temp)
    print("seed 7 vs seed 7 same weather:", same, "| same start:", a.get_percept() == b.get_percept())
    print("seed 7 vs seed 8 different weather:", different)
    r1 = run_experiment(DoNothingAgent(), seed=7)
    r2 = run_experiment(DoNothingAgent(), seed=7)
    print("same agent, same seed, two runs -> same result:",
          r1["average_health"] == r2["average_health"])
    assert same and different and r1["average_health"] == r2["average_health"]
    print("PASS")

    print("\n=== Test 8: run_experiment summary (do-nothing agent, 30 days) ===")
    print("average health: %.2f | total energy: %.1f | days logged: %d"
          % (r1["average_health"], r1["total_energy"], len(r1["health_by_day"])))
    assert len(r1["health_by_day"]) == 30 and r1["total_energy"] == 0.0
    print("PASS")

    print("\nALL TESTS PASSED")