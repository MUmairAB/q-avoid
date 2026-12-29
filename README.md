# Q-Avoid

**Quantum amplitude estimation for satellite collision risk, tested on real ESA conjunction data.**

Satellite operators decide whether to burn fuel on an avoidance maneuver based on the probability of collision (Pc), and a typical trigger is Pc ≥ 1e-4. Pc is a rare-event probability, and that is exactly where Monte Carlo is expensive. Q-Avoid swaps the estimation step for a quantum subroutine, maximum-likelihood amplitude estimation (MLAE), and compares it with Monte Carlo at **equal cost**, measured in calls to the uncertainty model.

Q-Avoid took **1st place at the ACENET (Atlantic Canada) node of the [Qollab x IonQ Hackathon 2026](https://qollab.xyz/explore/hackathon-2026/acenet)**, out of 26 projects. It also received the node's awards for Most Impact and Best of Quantum Impact. The judged version is on [Qollab](https://qollab.xyz/u/tushitag/q-avoid?v=v1.6).

Made by Tushita Govindaraj and Muhammad Umair Akram Butt (team RAI-Lab, University of New Brunswick).

## Results

All results use the last CDM of 365 real events from the ESA Kelvins Collision Avoidance dataset, simulated on Qiskit 2.x.

| | Monte Carlo | Quantum MLAE |
|---|---|---|
| Error scaling with budget N (fitted slope) | N^-0.49 | N^-0.99 |
| Rel. error at 205,700 calls (event with Pc = 3e-4) | 12.1% | 0.5% |
| Calls for 10% error at Pc = 1e-4 | ~1,000,000 | 26,200 (38x fewer) |
| Calls for 10% error at Pc = 1e-6 | ~100,000,000 | 205,700 (486x fewer) |
| Correct maneuver calls at 6,800 calls/event (286 events) | 87.6% | 97.7% |
| ...on hard cases, Pc within 5x of threshold (103 events) | 72.3% | 93.7% |

The MLAE numbers are measured in simulation. The Monte Carlo calls for 10% error come from the formula (1 - Pc) / (Pc × 0.1²).

![Relative error against the number of oracle calls, for both methods](figures/error_vs_queries.png)
![Oracle calls needed for 10% error as collisions get rarer](figures/cost_vs_rarity.png)

## How it works

1. **Data → geometry** (`qavoid/encounter.py`): we project the relative position, velocity and both objects' covariances from each CDM onto the encounter plane (the short-term encounter model). With a 10 m hard-body radius, our median Pc is within 0.05 orders of magnitude of ESA's reported value.
2. **Classical baseline** (`qavoid/classical.py`): a reference integral over the hard-body disk serves as ground truth, alongside Monte Carlo.
3. **Quantum subroutine** (`qavoid/quantum.py`), 7 qubits:
   - Load the cell probabilities p_i of an 8×8 grid on the encounter plane. The x and y registers are prepared independently.
   - A uniformly-controlled RY writes the conditional hit probability f_i onto a "hit" qubit, so P(hit) = Σ p_i f_i = Pc exactly.
   - Grover amplification Q = A S₀ A† S_χ, followed by MLAE over k = 0, 1, 2, 4, …
4. **Fair accounting:** one Monte Carlo sample costs 1 call, and one shot of A·Q^k costs 2k+1 calls.

For large sweeps, both methods use exact statistical shortcuts: binomial hit counts in place of explicit sampling. The notebook checks each shortcut against the real sampler or Qiskit circuits.

## Limits

- The advantage is in **query complexity**, not wall-clock time on today's simulators or hardware.
- In this 2D Gaussian toy, the oracle data (p_i, f_i) is computed classically. A real advantage needs a reversible circuit for a high-fidelity uncertainty model, where sampling is the only option.
- Results come from ideal simulation. The deepest circuit (k = 32) has about 8,600 CNOTs, so noise would cap the usable k on current devices.
- The hard-body radius is assumed, and the chaser covariance frame is approximated, because the dataset is anonymised.
- The median Pc agrees well with ESA, but single events can differ: 63% are within a factor of 10 of ESA's value.
- The baseline is plain Monte Carlo. Methods made for rare events, such as importance sampling, need fewer samples and were not tested.

## Files

| File | Contents |
|---|---|
| `q_avoid.ipynb` | All experiments and figures, with explanations |
| `main.py` | The main experiments from the command line |
| `qavoid/encounter.py` | Loads the ESA data and projects each event onto the encounter plane |
| `qavoid/classical.py` | Reference integral and Monte Carlo |
| `qavoid/quantum.py` | Circuit, amplification, and MLAE |
| `tests/` | Checks of the encounter model, the circuit, and the estimation |

## Run it

Install the packages with Python 3.12 or newer:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-notebook.txt
```

The script and the tests work without the dataset, because one real ESA event is stored in the code:

```bash
python main.py --quick
python -m pytest
```

The notebook and the maneuver decisions need the ESA data. Download it from [Zenodo](https://zenodo.org/records/4463683) and extract `kelvins_competition_data/train_data.zip` to `data/train_data.csv`. Then run:

```bash
python main.py
jupyter notebook q_avoid.ipynb
```

## References

- Uriot et al., *Spacecraft Collision Avoidance Challenge: design and results of a machine learning competition*, 2020, arXiv:2008.03069 ([dataset](https://zenodo.org/records/4463683))
- Suzuki et al., *Amplitude estimation without phase estimation*, Quantum Inf. Process. 19, 75 (2020)
- Alfano, *A numerical implementation of spherical object collision probability*, J. Astronaut. Sci. (2005)

## License

[MIT](LICENSE). The ESA dataset is not included, and it has its own license (CC BY 4.0).
