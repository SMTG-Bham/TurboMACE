"""cProfile of ASE steps of the embedding model (front-end overhead, #23)."""
import cProfile, pstats, sys, os, time
import numpy as np
from ase.build import bulk
import turbomace
from turbomace.ase import TurboMACECalculator
HERE = os.path.dirname(os.path.abspath(__file__))
dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
model = turbomace.load(os.path.join(HERE, "embedding_prod.tmace"), device=dev, precision="fp32")
a = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
rng = np.random.default_rng(0)
a.set_atomic_numbers(rng.choice([1, 6, 7, 8], size=len(a)))
a.rattle(0.05, seed=0); a.info["charge"] = 1; a.info["spin"] = 2
a.calc = TurboMACECalculator(model)
def step():
    a.positions += 1e-4 * rng.standard_normal((len(a), 3)); a.get_forces(); a.get_stress()
for _ in range(10): step()
pr = cProfile.Profile(); pr.enable()
for _ in range(200): step()
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(35)
