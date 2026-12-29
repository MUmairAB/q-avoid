"""Run the Q-Avoid experiments from the command line.

The ESA dataset is optional. Without it, the script uses one real conjunction
(event 12555) and skips the maneuver decisions over all events.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit.primitives import StatevectorSampler
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Statevector

from qavoid.classical import pc_monte_carlo, pc_monte_carlo_fast, pc_reference
from qavoid.encounter import EXAMPLE_ENCOUNTER, encounter_from_row, load_kelvins
from qavoid.quantum import (
    amplified_circuit,
    build_grover,
    build_state_preparation,
    encode_grid,
    mlae_circuits,
    mlae_schedule,
    oracle_queries,
    run_mlae_backend,
    run_mlae_ideal,
    run_mlae_qiskit,
)

MANEUVER_THRESHOLD = 1e-4
SHOTS = 100
TARGET_ERROR = 0.1
DATA_PATH = Path("data/train_data.csv")
FIGURES_FOLDER = Path("figures")
MONTE_CARLO_COLOR = "#d1495b"
QUANTUM_COLOR = "#2e86ab"


def relative_rmse(estimates, true_value):
    return np.sqrt(np.mean((np.asarray(estimates) - true_value) ** 2)) / true_value


def repeat_mlae(grid_amplitude, schedule, rng, repetitions):
    return np.array([
        run_mlae_ideal(grid_amplitude, schedule, SHOTS, rng)[0]
        for _ in range(repetitions)
    ])


def check_circuit(encounter, grid, state_preparation, rng):
    """Compare the circuit with the reference integral and with theory."""
    true_pc = pc_reference(encounter)
    hit_qubit = state_preparation.num_qubits - 1
    circuit_pc = Statevector(state_preparation).probabilities([hit_qubit])[1] * grid.box_mass
    print(f"Reference integral:         Pc = {true_pc:.6e}")
    print(f"Circuit, exact statevector: Pc = {circuit_pc:.6e}")

    grover = build_grover(state_preparation)
    theta = np.arcsin(np.sqrt(grid.amplitude))
    for k in (1, 8, 32):
        circuit = amplified_circuit(state_preparation, grover, k)
        circuit.remove_final_measurements()
        hit_probability = Statevector(circuit).probabilities([hit_qubit])[1]
        theory = np.sin((2 * k + 1) * theta) ** 2
        print(f"  k = {k:2d}: P(hit) = {hit_probability:.5f}, theory {theory:.5f}")

    monte_carlo_pc = pc_monte_carlo(encounter, 100_000, rng)
    print(f"Monte Carlo, 100,000 calls: Pc = {monte_carlo_pc:.3e}")
    return true_pc


def compare_samplers(grid, state_preparation, true_pc, rng, qiskit_runs):
    """Check that the fast sampling used in the sweeps matches real circuits."""
    schedule = mlae_schedule(7)
    circuits = mlae_circuits(state_preparation, schedule, seed=7)

    # A Generator gives each run new shots. An integer seed would repeat the same run.
    sampler = StatevectorSampler(seed=np.random.default_rng(11))
    qiskit_estimates = grid.box_mass * np.array([
        run_mlae_qiskit(circuits, schedule, SHOTS, sampler)[0] for _ in range(qiskit_runs)
    ])
    fast_estimates = grid.box_mass * repeat_mlae(grid.amplitude, schedule, rng, 200)

    print(f"Schedule k = {schedule}: {oracle_queries(schedule, SHOTS):,} oracle calls per estimate, "
          f"deepest circuit {circuits[-1].count_ops()['cx']:,} CNOTs")
    print(f"Qiskit sampler, {qiskit_runs} runs: mean {qiskit_estimates.mean():.3e}, "
          f"relative error {relative_rmse(qiskit_estimates, true_pc):.3f}")
    print(f"Fast sampling, 200 runs:  mean {fast_estimates.mean():.3e}, "
          f"relative error {relative_rmse(fast_estimates, true_pc):.3f}")

    # One short job in the form that a remote backend needs
    amplitude, hits = run_mlae_backend(
        state_preparation, schedule=[0, 1], shots=10_000,
        backend=BasicSimulator(), seed_simulator=11,
    )
    print(f"One backend job, k = [0, 1]: hits {hits}, Pc = {amplitude * grid.box_mass:.3e}")


def error_vs_calls(grid, true_pc, rng, repetitions):
    """Give both methods the same number of oracle calls and measure the error."""
    results = []
    print(f"{'oracle calls':>13} {'Monte Carlo':>12} {'MLAE':>8}")
    for n_powers in range(1, 12):
        schedule = mlae_schedule(n_powers)
        oracle_calls = oracle_queries(schedule, SHOTS)
        mlae_estimates = grid.box_mass * repeat_mlae(grid.amplitude, schedule, rng, repetitions)
        monte_carlo_estimates = pc_monte_carlo_fast(true_pc, oracle_calls, rng, repetitions)

        monte_carlo_error = relative_rmse(monte_carlo_estimates, true_pc)
        mlae_error = relative_rmse(mlae_estimates, true_pc)
        results.append((oracle_calls, monte_carlo_error, mlae_error))
        print(f"{oracle_calls:>13,} {monte_carlo_error:>12.3f} {mlae_error:>8.3f}")

    # The first three budgets are too small for the scaling to show
    results = np.array(results)
    log_calls, log_monte_carlo, log_mlae = np.log10(results[3:]).T
    monte_carlo_slope = np.polyfit(log_calls, log_monte_carlo, 1)[0]
    mlae_slope = np.polyfit(log_calls, log_mlae, 1)[0]
    print(f"Fitted slope: Monte Carlo {monte_carlo_slope:.2f} (theory -0.5), "
          f"MLAE {mlae_slope:.2f} (theory -1)")
    return results


def calls_vs_rarity(rng, repetitions):
    """Find the oracle calls needed for the target error as Pc gets smaller."""
    results = []
    print(f"{'Pc':>7} {'Monte Carlo':>13} {'MLAE':>9} {'saving':>7}")
    for true_pc in np.logspace(-2, -6, 5):
        monte_carlo_calls = (1 - true_pc) / (true_pc * TARGET_ERROR ** 2)

        mlae_calls = np.nan
        for n_powers in range(1, 16):
            schedule = mlae_schedule(n_powers)
            estimates = repeat_mlae(true_pc, schedule, rng, repetitions)
            if relative_rmse(estimates, true_pc) < TARGET_ERROR:
                mlae_calls = oracle_queries(schedule, SHOTS)
                break

        results.append((true_pc, monte_carlo_calls, mlae_calls))
        print(f"{true_pc:>7.0e} {monte_carlo_calls:>13,.0f} {mlae_calls:>9,.0f} "
              f"{monte_carlo_calls / mlae_calls:>6.0f}x")
    return np.array(results)


def maneuver_decisions(encounters, rng, repetitions):
    """Compare the maneuver decision of both methods with the true one."""
    schedule = mlae_schedule(6)
    oracle_calls = oracle_queries(schedule, SHOTS)

    results = []
    for encounter in encounters:
        true_pc = pc_reference(encounter)
        if not 1e-6 < true_pc < 1e-2:
            continue

        grid = encode_grid(encounter)
        mlae_estimates = grid.box_mass * repeat_mlae(grid.amplitude, schedule, rng, repetitions)
        monte_carlo_estimates = pc_monte_carlo_fast(true_pc, oracle_calls, rng, repetitions)

        should_maneuver = true_pc >= MANEUVER_THRESHOLD
        results.append((
            true_pc,
            np.mean((monte_carlo_estimates >= MANEUVER_THRESHOLD) == should_maneuver),
            np.mean((mlae_estimates >= MANEUVER_THRESHOLD) == should_maneuver),
        ))

    true_pcs, monte_carlo_correct, mlae_correct = np.array(results).T
    near_threshold = (true_pcs > MANEUVER_THRESHOLD / 5) & (true_pcs < MANEUVER_THRESHOLD * 5)
    print(f"{oracle_calls:,} oracle calls per estimate")
    print(f"All {len(true_pcs)} events: Monte Carlo {monte_carlo_correct.mean():.1%} correct, "
          f"MLAE {mlae_correct.mean():.1%}")
    print(f"{near_threshold.sum()} events within 5x of the threshold: "
          f"Monte Carlo {monte_carlo_correct[near_threshold].mean():.1%} correct, "
          f"MLAE {mlae_correct[near_threshold].mean():.1%}")


def save_comparison_plot(results, x_label, y_label, title, file_name, reverse_x=False):
    x_values, monte_carlo, mlae = results.T
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(x_values, monte_carlo, "o-", color=MONTE_CARLO_COLOR, label="Monte Carlo")
    ax.loglog(x_values, mlae, "s-", color=QUANTUM_COLOR, label="Quantum MLAE")
    if reverse_x:
        ax.invert_xaxis()
    ax.set(xlabel=x_label, ylabel=y_label, title=title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_FOLDER / file_name, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Quantum amplitude estimation for satellite collision risk")
    parser.add_argument("--quick", action="store_true", help="use fewer repetitions")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="path to train_data.csv")
    args = parser.parse_args()

    repetitions = 60 if args.quick else 200
    rng = np.random.default_rng(2026)

    encounter = EXAMPLE_ENCOUNTER
    grid = encode_grid(encounter)
    state_preparation = build_state_preparation(grid)

    print(f"1. Circuit check on ESA event {encounter.event_id}")
    true_pc = check_circuit(encounter, grid, state_preparation, rng)

    print("\n2. Amplitude estimation with Qiskit")
    compare_samplers(grid, state_preparation, true_pc, rng, qiskit_runs=10 if args.quick else 30)

    print("\n3. Relative error at the same number of oracle calls")
    error_results = error_vs_calls(grid, true_pc, rng, repetitions)

    print(f"\n4. Oracle calls needed for {TARGET_ERROR:.0%} error")
    rarity_results = calls_vs_rarity(rng, repetitions)

    print("\n5. Maneuver decisions over the ESA events")
    if args.data.exists():
        events = load_kelvins(args.data)
        encounters = [encounter_from_row(row) for _, row in events.iterrows()]
        maneuver_decisions(encounters, rng, repetitions=min(repetitions, 100))
    else:
        print(f"Skipped, because {args.data} was not found. See the README for the download.")

    FIGURES_FOLDER.mkdir(exist_ok=True)
    save_comparison_plot(
        error_results, "oracle calls", "relative RMSE of Pc",
        f"Error at equal cost, Pc = {true_pc:.1e}", "main_error_vs_queries.png")
    save_comparison_plot(
        rarity_results, "collision probability (rarer to the right)",
        f"oracle calls for {TARGET_ERROR:.0%} error",
        "Cost as collisions get rarer", "main_cost_vs_rarity.png", reverse_x=True)
    print(f"\nFigures saved to {FIGURES_FOLDER}/")


if __name__ == "__main__":
    main()
