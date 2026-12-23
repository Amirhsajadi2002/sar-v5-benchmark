"""test_coop.py -- checks of model lab 3 (cooperative navigation).   python test_coop.py"""
import numpy as np

from coop_world import CoopWorld, COOP
from coop_filters import CoopSettings

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"   [{info}]" if info else ""))


# C1: without the range the coop filter must give EXACTLY the purple filter (the partner copy is then only
#     watched, never used): proves the coop code does not change the own filter by itself
cs = CoopSettings(); cs.range_on = False
w = CoopWorld(seed=1, ccfg=cs)
w.advance(300.0); w.start_timed_outage("quad", 120.0); w.advance(119.0)
d = max(abs(w.summary(ag)[COOP][0] - w.summary(ag)["purple"][0]) for ag in ("usv", "quad"))
check("C1 range OFF: coop = purple exactly (both agents)", d < 1e-6, f"largest difference {d:.2e} m")
kb = w.boat.kf[COOP]
e_copy = np.hypot(*(kb.partner_pos() - w.drone.x[0:2]))
e_pur = w.summary("quad")["purple"][0]
check("C2 range OFF: the boat's copy of the drone drifts like the drone's own purple filter (same data, same model)",
      abs(e_copy - e_pur) < 0.5 * e_pur + 5.0, f"copy {e_copy:.1f} m, drone purple {e_pur:.1f} m")

# C3: with the range, drone outage, boat on GNSS: the coop filter of the drone beats its purple filter and
#     stays honest (true error inside its own 2DRMS)
w = CoopWorld(seed=1)
w.advance(300.0); w.start_timed_outage("quad", 300.0); w.advance(299.0)
s = w.summary("quad")
check("C3 range ON, drone outage 300 s: coop < purple, and inside its 2DRMS",
      s[COOP][0] < s["purple"][0] and s[COOP][0] < s[COOP][1],
      f"coop {s[COOP][0]:.1f} m (2DRMS {s[COOP][1]:.1f}), purple {s['purple'][0]:.1f} m")
b = w.boat.kf[COOP].range_bias()
check("C4 range offset learned while both had GNSS (true 2.8 m)", abs(b[0] - 2.8) < 2.0 * b[1] + 0.5,
      f"{b[0]:.2f} +- {b[1]:.2f} m")
sb = w.summary("usv")
check("C5 the boat (GNSS on) is not harmed by the range", sb[COOP][0] < sb["purple"][0] + 0.5,
      f"coop {sb[COOP][0]:.2f} m, purple {sb['purple'][0]:.2f} m")
print(f"\n{sum(ok)}/{len(ok)} passed")
