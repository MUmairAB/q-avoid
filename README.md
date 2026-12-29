# Q-Avoid: Satellite Collision Risk with Quantum Amplitude Estimation

This repository compares two ways to estimate the probability that a satellite collides with another object:

- Monte Carlo sampling; and
- maximum-likelihood amplitude estimation (MLAE), a quantum algorithm that we simulate with Qiskit.

Both methods are tested on real conjunction data from the European Space Agency (ESA). They are compared at equal cost, measured in calls to the uncertainty model.

Q-Avoid took **1st place at the ACENET (Atlantic Canada) node of the [Qollab x IonQ Hackathon 2026](https://qollab.xyz/explore/hackathon-2026/acenet)**, out of 26 projects. It also received the node's awards for Most Impact and Best of Quantum Impact. The judged version is on [Qollab](https://qollab.xyz/u/tushitag/q-avoid?v=v1.6).

## 1. Problem

When two objects are predicted to pass close to each other, the satellite operator receives a Conjunction Data Message (CDM) and decides whether to spend fuel on an avoidance maneuver. The decision depends on the probability of collision, Pc. A typical rule is to maneuver when Pc is at least 10<sup>−4</sup>, which is 1 in 10,000.

Monte Carlo is expensive for such rare events. It needs about one million samples to estimate a Pc of 1 in 10,000 with 10% error. Q-Avoid replaces this estimation step with a quantum one. The data handling, the geometry, and the final decision stay classical.

## 2. Data and method

We use the last CDM of 365 real events from the ESA Kelvins Collision Avoidance dataset, all with an ESA risk above 10<sup>−6</sup>.

1. **Geometry** (`qavoid/encounter.py`): we project the relative position and the uncertainty of both objects onto the encounter plane, which is perpendicular to the relative velocity. Pc is the probability that the relative position falls inside a disk around the origin. The radius of this disk is the combined size of the two objects, and we assume 10 m.
2. **Classical baseline** (`qavoid/classical.py`): a numerical integral over the disk gives the reference value of Pc. Monte Carlo is compared with this value.
3. **Quantum estimation** (`qavoid/quantum.py`): a circuit A with 7 qubits encodes Pc, and MLAE estimates it.
   - Six qubits hold an 8 × 8 grid on the encounter plane. Cell i has the probability p<sub>i</sub>.
   - The last qubit is the "hit" qubit. It stores f<sub>i</sub>, the probability of a collision when the object is in cell i.
   - The probability of measuring a hit is the sum of p<sub>i</sub> f<sub>i</sub>. This equals Pc after a small correction for the area outside the grid.
   - The Grover operator Q = A S<sub>0</sub> A<sup>†</sup> S<sub>χ</sub> amplifies the hit probability. We apply it k = 0, 1, 2, 4, … times, and MLAE fits Pc to the measured counts.
4. **Cost**: one Monte Carlo sample costs 1 call. One shot of the circuit with k amplification steps costs 2k + 1 calls.

For the large experiments, we draw the number of hits directly from its binomial distribution instead of simulating every sample and every circuit. The notebook checks this shortcut against the real Monte Carlo sampler and the Qiskit circuits.

## 3. Results

N is the number of calls to the uncertainty model.

| | Monte Carlo | Quantum MLAE |
| --- | --- | --- |
| How the error falls with N | N<sup>−0.49</sup>, close to 1/√N | N<sup>−0.99</sup>, close to 1/N |
| Error after 10 times more calls | 3.1 times smaller | 9.8 times smaller |
| Relative error at 205,700 calls, Pc = 3 × 10<sup>−4</sup> | 12.1% | 0.5% |
| Calls for 10% error at Pc = 10<sup>−4</sup> | about 1 million | 26,200 (38 times fewer) |
| Calls for 10% error at Pc = 10<sup>−6</sup> | about 100 million | 205,700 (486 times fewer) |
| Correct maneuver decisions, 286 events | 87.6% | 97.7% |
| Correct maneuver decisions, 103 hard events | 72.3% | 93.7% |

### Error against cost

Both methods get the same number of calls on one real event (ESA event 12555), and each budget is repeated 300 times. The exponents in the table are the slopes of these two lines, fitted from 1,800 calls upward.

![Relative error against the number of calls, for both methods](figures/error_vs_queries.png)

### Cost of rare events

The advantage of MLAE grows as collisions get rarer. This experiment uses chosen values of Pc, not ESA events. The MLAE cost is measured in simulation, and the Monte Carlo cost comes from the formula (1 − Pc) / (Pc × 0.1<sup>2</sup>).

![Calls needed for 10% error as collisions get rarer](figures/cost_vs_rarity.png)

### Maneuver decisions

Each of the 286 events with Pc between 10<sup>−6</sup> and 10<sup>−2</sup> gets 6,800 calls per estimate. We repeat each estimate 200 times and count how often it leads to the correct decision. The 103 hard events have a Pc within a factor of 5 of the threshold. When Pc is almost equal to the threshold, both methods are correct only about half of the time.

![Share of correct maneuver decisions for each event](figures/decision_accuracy.png)

## 4. Limitations

- The advantage is in the number of calls, not in the running time on today's simulators or hardware.
- We compute p<sub>i</sub> and f<sub>i</sub> classically, which is as hard as the problem itself for this 2D Gaussian model. A real advantage needs a quantum circuit for a detailed uncertainty model, where sampling is the only option.
- All results come from ideal simulation without noise. The deepest circuit in the notebook (k = 32) has about 8,600 CNOT gates, so noise would limit k on current devices.
- The dataset is anonymized. We assume the radius of 10 m and approximate the orientation of the second object's uncertainty.
- Our median Pc agrees well with ESA, but single events can differ: 63% are within a factor of 10 of ESA's value.
- The baseline is plain Monte Carlo. Methods made for rare events, such as importance sampling, need fewer samples and were not tested.

## 5. Repository structure

```text
q_avoid.ipynb    All experiments and figures, with explanations
main.py          The main experiments from the command line
qavoid/          Reusable code for the geometry, the baseline, and the quantum circuit
tests/           Checks of the geometry, the circuit, and the estimation
figures/         Figures from the notebook and from main.py (main_*.png)
```

## 6. Setup

Python 3.12 or newer is recommended.

```bash
git clone https://github.com/MUmairAB/q-avoid.git
cd q-avoid
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-notebook.txt
```

## 7. Running the code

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

## 8. References

- Uriot et al., *Spacecraft Collision Avoidance Challenge: design and results of a machine learning competition*, 2020, arXiv:2008.03069 ([dataset](https://zenodo.org/records/4463683))
- Suzuki et al., *Amplitude estimation without phase estimation*, Quantum Inf. Process. 19, 75 (2020)
- Alfano, *A numerical implementation of spherical object collision probability*, J. Astronaut. Sci. (2005)

## 9. License

[MIT](LICENSE). The ESA dataset is not included, and it has its own license (CC BY 4.0).
