"""Checks of the encounter model, the circuit, and amplitude estimation."""

import numpy as np
import pandas as pd
import pytest
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Statevector

from qavoid.classical import pc_monte_carlo, pc_reference
from qavoid.encounter import (
    EXAMPLE_ENCOUNTER,
    KELVINS_COLUMNS,
    Encounter,
    encounter_from_row,
    load_kelvins,
)
from qavoid.quantum import (
    amplified_circuit,
    build_grover,
    build_state_preparation,
    encode_grid,
    mlae_fit,
    mlae_schedule,
    oracle_queries,
    run_mlae_backend,
)

# A likely collision, so that a few thousand samples are enough
LIKELY_ENCOUNTER = Encounter(
    event_id=0, mean=np.array([8.0, -5.0]), sigma=np.array([12.0, 20.0]), hbr=10.0)

# The grid normally covers 4 sigma on both axes, which gives x and y the same cell
# probabilities. Here it must stretch along x to reach the disk, so that swapped
# axes give a wrong result.
STRETCHED_ENCOUNTER = Encounter(
    event_id=0, mean=np.array([50.0, 0.0]), sigma=np.array([12.0, 20.0]), hbr=10.0)

ENCOUNTERS = [EXAMPLE_ENCOUNTER, LIKELY_ENCOUNTER, STRETCHED_ENCOUNTER]


def hit_probability(circuit):
    circuit.remove_final_measurements()
    return Statevector(circuit).probabilities([circuit.num_qubits - 1])[1]


def make_cdm(event_id, time_to_tca, risk):
    """A head-on pass along T that misses by 300 m along R and 400 m along N."""
    cdm = dict.fromkeys(KELVINS_COLUMNS, 0.0)
    cdm.update(
        event_id=event_id, time_to_tca=time_to_tca, risk=risk, miss_distance=500.0,
        relative_position_r=300.0, relative_position_n=400.0, relative_velocity_t=-14_000.0,
        t_sigma_r=30.0, t_sigma_t=900.0, t_sigma_n=30.0,
        c_sigma_r=40.0, c_sigma_t=900.0, c_sigma_n=40.0,
    )
    return cdm


def test_monte_carlo_agrees_with_reference_integral():
    n_samples = 200_000
    true_pc = pc_reference(LIKELY_ENCOUNTER)
    standard_error = np.sqrt(true_pc * (1 - true_pc) / n_samples)

    estimate = pc_monte_carlo(LIKELY_ENCOUNTER, n_samples, rng=1)

    assert abs(estimate - true_pc) < 4 * standard_error


@pytest.mark.parametrize("encounter", ENCOUNTERS)
@pytest.mark.parametrize("n_bits", [2, 3, 4])
def test_grid_adds_no_error(encounter, n_bits):
    grid = encode_grid(encounter, n_bits=n_bits)

    assert grid.amplitude * grid.box_mass == pytest.approx(pc_reference(encounter), rel=1e-9)


@pytest.mark.parametrize("encounter", ENCOUNTERS)
def test_amplified_circuit_follows_theory(encounter):
    grid = encode_grid(encounter)
    state_preparation = build_state_preparation(grid)
    grover = build_grover(state_preparation)
    theta = np.arcsin(np.sqrt(grid.amplitude))

    for k in (0, 1, 5):
        circuit = amplified_circuit(state_preparation, grover, k)
        assert hit_probability(circuit) == pytest.approx(
            np.sin((2 * k + 1) * theta) ** 2, abs=1e-9)


def test_schedule_and_oracle_cost():
    schedule = mlae_schedule(4)

    assert schedule == [0, 1, 2, 4]
    # One shot of k = 0, 1, 2, 4 costs 1, 3, 5, and 9 calls
    assert oracle_queries(schedule, shots=100) == 1_800


@pytest.mark.parametrize("amplitude", [1e-6, 1e-4, 1e-2, 0.3])
def test_fit_recovers_amplitude_from_expected_hits(amplitude):
    schedule = mlae_schedule(10)
    theta = np.arcsin(np.sqrt(amplitude))
    expected_hits = 100 * np.sin((2 * np.array(schedule) + 1) * theta) ** 2

    assert mlae_fit(schedule, expected_hits, shots=100) == pytest.approx(amplitude, rel=1e-2)


def test_backend_job_keeps_hits_in_schedule_order():
    shots = 4_000
    grid = encode_grid(LIKELY_ENCOUNTER, n_bits=2)
    state_preparation = build_state_preparation(grid)
    theta = np.arcsin(np.sqrt(grid.amplitude))

    _, hits = run_mlae_backend(
        state_preparation, [0, 1], shots, BasicSimulator(), seed_simulator=1)

    for k, hit_count in zip([0, 1], hits):
        expected = np.sin((2 * k + 1) * theta) ** 2
        standard_error = np.sqrt(expected * (1 - expected) / shots)
        assert abs(hit_count / shots - expected) < 4 * standard_error


def test_projection_removes_the_direction_of_motion():
    encounter = encounter_from_row(pd.Series(make_cdm(event_id=1, time_to_tca=0.1, risk=-4.0)))

    # The 900 m along-track uncertainty must not appear in the encounter plane
    assert np.linalg.norm(encounter.mean) == pytest.approx(500.0)
    assert encounter.sigma == pytest.approx([50.0, 50.0])


def test_loader_keeps_last_message_of_risky_events(tmp_path):
    messages = pd.DataFrame([
        make_cdm(event_id=1, time_to_tca=2.0, risk=-7.0),
        make_cdm(event_id=1, time_to_tca=0.1, risk=-4.0),
        make_cdm(event_id=2, time_to_tca=2.0, risk=-4.0),
        make_cdm(event_id=2, time_to_tca=0.1, risk=-30.0),
    ])
    csv_path = tmp_path / "train_data.csv"
    messages.to_csv(csv_path, index=False)

    events = load_kelvins(csv_path)

    assert events["event_id"].tolist() == [1]
    assert events["time_to_tca"].tolist() == [0.1]
