"""
Spike-Timing-Dependent Plasticity (STDP) Simulator
====================================================
A from-scratch computational neuroscience simulation demonstrating
Hebbian synaptic learning in spiking neural networks.

Biological background:
    STDP is a synaptic learning rule discovered in the 1990s. The key insight
    is that the precise timing of pre- and post-synaptic spikes determines
    whether a synapse strengthens or weakens:

        Pre fires BEFORE post (Δt > 0):
            The pre-synaptic neuron contributed to the post-synaptic spike,
            so the synapse strengthens (Long-Term Potentiation, LTP).
            This implements "neurons that fire together, wire together."

        Pre fires AFTER post (Δt < 0):
            The pre-synaptic neuron did not contribute to the spike,
            so the synapse weakens (Long-Term Depression, LTD).

    The weight change follows an exponential decay in both directions:
        ΔW = +A_plus  * exp(-Δt / tau_plus)   for Δt > 0  (LTP)
        ΔW = -A_minus * exp( Δt / tau_minus)   for Δt < 0  (LTD)

Neuron model: Leaky Integrate-and-Fire (LIF)
    The membrane potential decays towards rest and fires when it crosses
    a threshold, then resets. This is the simplest biologically plausible
    spiking neuron model.

Four experiments:
    1. STDP window curve      Measure ΔW as a function of Δt (the classic plot)
    2. Single synapse         Weight evolution with correlated vs anti-correlated inputs
    3. Network competition    10 inputs, half correlated, STDP drives specialisation
    4. Pattern selectivity    Network learns to prefer one of two input patterns

Outputs saved to results/05_stdp/:
    stdp_window.png           The STDP learning window (LTP and LTD regions)
    single_synapse.png        Weight evolution under different timing conditions
    network_competition.png   Competitive specialisation across 10 synapses
    pattern_selectivity.png   Weight changes and response before/after learning
    summary.txt               All numerical results
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(42)

OUTPUT_DIR = "results/05_stdp"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class LIFNeuron:
    """
    Leaky Integrate-and-Fire neuron.

    The membrane potential V evolves according to:
        tau_m * dV/dt = -(V - V_rest) + R_m * I(t)

    When V crosses V_thresh, the neuron fires and V resets to V_reset.
    During the refractory period t_ref, the neuron cannot fire.

    All parameters use SI units (seconds, volts, farads) to match
    standard neuroscience notation.

    Args:
        tau_m: Membrane time constant (seconds).
        V_rest: Resting potential (volts).
        V_thresh: Firing threshold (volts).
        V_reset: Post-spike reset potential (volts).
        t_ref: Absolute refractory period (seconds).
    """

    def __init__(
        self,
        tau_m=20e-3,
        V_rest=-70e-3,
        V_thresh=-55e-3,
        V_reset=-75e-3,
        t_ref=2e-3,
    ):
        self.tau_m = tau_m
        self.V_rest = V_rest
        self.V_thresh = V_thresh
        self.V_reset = V_reset
        self.t_ref = t_ref
        self.reset()

    def reset(self):
        """Reset membrane potential and refractory counter."""
        self.V = self.V_rest
        self.t_ref_remaining = 0.0
        self.spike_times = []

    def step(self, I_input, dt, t):
        """
        Advance the neuron one time step.

        Args:
            I_input: Input current at this time step (arbitrary units).
            dt: Time step size (seconds).
            t: Current simulation time (seconds).

        Returns:
            True if the neuron fired this step, False otherwise.
        """
        if self.t_ref_remaining > 0:
            self.V = self.V_reset
            self.t_ref_remaining -= dt
            return False

        # Euler integration of the membrane equation
        dV = (-(self.V - self.V_rest) + I_input) * (dt / self.tau_m)
        self.V += dV

        if self.V >= self.V_thresh:
            self.V = self.V_reset
            self.t_ref_remaining = self.t_ref
            self.spike_times.append(t)
            return True

        return False


class STDPSynapse:
    """
    Synapse with spike-timing-dependent plasticity learning.

    Implements all-to-all STDP: every pre-spike is compared to every
    post-spike and vice versa. The weight is bounded to [w_min, w_max].

    When A_minus > A_plus, random spike pairings produce net LTD on average.
    Only causal pre-before-post pairings produce enough LTP to overcome this,
    creating competition between synapses with different timing relationships.

    Args:
        w_init: Initial synaptic weight.
        w_min: Minimum allowable weight.
        w_max: Maximum allowable weight.
        A_plus: LTP learning rate.
        A_minus: LTD learning rate. Set > A_plus for weight competition.
        tau_plus: LTP time constant (seconds).
        tau_minus: LTD time constant (seconds).
    """

    def __init__(
        self,
        w_init=0.5,
        w_min=0.0,
        w_max=1.0,
        A_plus=0.01,
        A_minus=0.0105,
        tau_plus=20e-3,
        tau_minus=20e-3,
    ):
        self.w = float(w_init)
        self.w_min = w_min
        self.w_max = w_max
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.weight_history = [w_init]

    def update(self, pre_times, post_times):
        """
        Update synaptic weight from all pairwise pre/post spike combinations.

        For each pre-spike, sum contributions from all post-spikes:
            Post after pre (Δt > 0): LTP contribution
            Post before pre (Δt < 0): LTD contribution

        Args:
            pre_times: Array of pre-synaptic spike times (seconds).
            post_times: Array of post-synaptic spike times (seconds).

        Returns:
            Updated weight value.
        """
        dw = 0.0
        for t_pre in pre_times:
            for t_post in post_times:
                dt = t_post - t_pre
                if dt > 0:
                    dw += self.A_plus * np.exp(-dt / self.tau_plus)
                elif dt < 0:
                    dw -= self.A_minus * np.exp(dt / self.tau_minus)

        self.w = float(np.clip(self.w + dw, self.w_min, self.w_max))
        self.weight_history.append(self.w)
        return self.w


def poisson_spikes(rate_hz, duration_s, dt_s):
    """
    Generate a Poisson spike train.

    Each time step independently has probability (rate * dt) of producing
    a spike, which approximates a homogeneous Poisson process.

    Args:
        rate_hz: Mean firing rate in Hz.
        duration_s: Total duration in seconds.
        dt_s: Time step size in seconds.

    Returns:
        Array of spike times in seconds.
    """
    n_steps = int(duration_s / dt_s)
    prob = rate_hz * dt_s
    return np.where(np.random.rand(n_steps) < prob)[0] * dt_s


def correlated_spikes(base_times, delay_s, jitter_s=1e-3):
    """
    Generate a spike train correlated with base_times by adding a fixed delay.

    Small Gaussian jitter makes the correlation realistic rather than perfect.

    Args:
        base_times: Reference spike times in seconds.
        delay_s: Fixed time delay to add to each base spike.
        jitter_s: Standard deviation of Gaussian jitter.

    Returns:
        Sorted array of spike times with delay and jitter applied.
    """
    times = base_times + delay_s + np.random.randn(len(base_times)) * jitter_s
    return np.sort(times[times >= 0])


def compute_stdp_window(dt_range_s, A_plus=0.01, A_minus=0.0105,
                        tau_plus=20e-3, tau_minus=20e-3):
    """
    Compute the theoretical STDP weight change for a range of spike-time differences.

    This generates the classic STDP window curve showing LTP for Δt > 0
    and LTD for Δt < 0 with exponential decay in both directions.

    Args:
        dt_range_s: Array of Δt values in seconds.
        A_plus, A_minus: LTP and LTD amplitudes.
        tau_plus, tau_minus: Time constants for LTP and LTD decay.

    Returns:
        dw: Weight change for each Δt value.
    """
    dw = np.zeros_like(dt_range_s)
    ltp_mask = dt_range_s > 0
    ltd_mask = dt_range_s < 0
    dw[ltp_mask] = A_plus * np.exp(-dt_range_s[ltp_mask] / tau_plus)
    dw[ltd_mask] = -A_minus * np.exp(dt_range_s[ltd_mask] / tau_minus)
    return dw


def run_experiment_1_stdp_window():
    """
    Experiment 1: Measure the STDP learning window empirically.

    Pairs a single pre- and post-synaptic spike at varying time differences
    and records the resulting weight change. The resulting curve should show
    LTP for positive Δt and LTD for negative Δt, with exponential decay.

    Returns:
        dt_ms: Array of Δt values in milliseconds.
        dw_theory: Theoretical weight change curve.
        dw_empirical: Empirically measured weight changes.
    """
    logger.info("Experiment 1: STDP learning window")

    dt_range_s = np.linspace(-0.1, 0.1, 200)
    dw_theory = compute_stdp_window(dt_range_s)

    dw_empirical = []
    for dt in dt_range_s:
        syn = STDPSynapse(w_init=0.5)
        if dt != 0:
            syn.update(pre_times=np.array([0.0]), post_times=np.array([dt]))
        dw_empirical.append(syn.w - 0.5)

    return dt_range_s * 1000, dw_theory, np.array(dw_empirical)


def run_experiment_2_single_synapse():
    """
    Experiment 2: Weight evolution under three timing conditions.

    Simulates three synapses independently over 10 seconds:
        Correlated (+10ms):    Pre fires 10ms before post -> net LTP
        Uncorrelated:          Random timing -> near-neutral drift
        Anti-correlated (-10ms): Post fires 10ms before pre -> net LTD

    Returns:
        Dict mapping condition name to weight history array.
    """
    logger.info("Experiment 2: Single synapse weight evolution")

    dt = 1e-3
    T = 10.0
    window = 0.1
    results = {}

    for condition, pre_rate, post_delay in [
        ("Correlated (+10ms)", 20, +10e-3),
        ("Uncorrelated", 20, None),
        ("Anti-correlated (-10ms)", 20, -10e-3),
    ]:
        syn = STDPSynapse(w_init=0.5)
        pre_times = poisson_spikes(pre_rate, T, dt)
        weight_history = [0.5]

        t = 0.0
        while t < T - window:
            win_pre = pre_times[(pre_times >= t) & (pre_times < t + window)]

            if post_delay is not None:
                # Post fires a fixed delay after each pre spike
                win_post = correlated_spikes(win_pre, post_delay) if len(win_pre) else np.array([])
                win_post = win_post[(win_post >= t) & (win_post < t + window)]
            else:
                # Post fires at an independent random rate
                win_post = poisson_spikes(15, window, dt) + t

            syn.update(win_pre - t, win_post - t)
            weight_history.append(syn.w)
            t += window

        results[condition] = np.array(weight_history)

    return results


def run_experiment_3_network():
    """
    Experiment 3: Competitive weight specialisation in a 10-input network.

    Ten pre-synaptic neurons connect to one post-synaptic neuron.
    Correlated inputs (0-4) share a common driver and fire consistently
    8ms before the post-synaptic neuron, producing net LTP.
    Uncorrelated inputs (5-9) fire independently at a moderate rate
    with random timing relative to the post neuron, producing net LTD.

    With A_minus > A_plus, random timing produces net weight decrease
    on average, creating competition: only causally-paired synapses survive.

    Returns:
        weight_history: Dict mapping synapse index to weight history list.
        correlated_idx: Indices of correlated synapses.
        uncorrelated_idx: Indices of uncorrelated synapses.
    """
    logger.info("Experiment 3: Network competitive specialisation")

    n_pre = 10
    dt = 1e-3
    T = 30.0
    window = 0.2

    # A_minus > A_plus: random timing produces net LTD, causal timing produces net LTP
    synapses = [
        STDPSynapse(w_init=0.5, A_plus=0.03, A_minus=0.035, tau_plus=20e-3, tau_minus=20e-3)
        for _ in range(n_pre)
    ]

    correlated_idx = list(range(n_pre // 2))
    uncorrelated_idx = list(range(n_pre // 2, n_pre))

    # Shared Poisson driver that the correlated inputs are locked to
    base_times = poisson_spikes(15, T, dt)

    pre_trains = []
    for i in range(n_pre):
        if i in correlated_idx:
            # Each correlated neuron fires with a small fixed offset from the driver
            spikes = correlated_spikes(base_times, delay_s=2e-3 + i * 0.5e-3, jitter_s=1e-3)
        else:
            # Uncorrelated neurons fire at an independent moderate rate
            spikes = poisson_spikes(12, T, dt)
        pre_trains.append(spikes)

    weight_history = {i: [synapses[i].w] for i in range(n_pre)}

    t = 0.0
    while t < T - window:
        # Post fires 8ms after each correlated pre spike (guaranteed LTP for correlated)
        corr_pre_in_win = np.concatenate([
            pre_trains[i][(pre_trains[i] >= t) & (pre_trains[i] < t + window)] - t
            for i in correlated_idx
        ])
        post_times = np.unique(np.clip(corr_pre_in_win + 8e-3, 1e-3, window - 1e-3))

        for i in range(n_pre):
            win_pre = pre_trains[i][(pre_trains[i] >= t) & (pre_trains[i] < t + window)] - t
            synapses[i].update(win_pre, post_times)
            weight_history[i].append(synapses[i].w)

        t += window

    return weight_history, correlated_idx, uncorrelated_idx


def run_experiment_4_pattern_learning():
    """
    Experiment 4: Pattern selectivity via STDP.

    Five inputs are presented with two patterns alternately:
        Pattern A: inputs 0, 1, 2 fire at high rate
        Pattern B: inputs 2, 3, 4 fire at high rate

    After training, the post-synaptic neuron should respond more strongly
    to whichever pattern produced stronger causal spike pairings. The
    stochastic nature of Poisson spiking means the winner varies slightly
    between runs, which is biologically realistic.

    Returns:
        weight_snapshots: Dict with 'initial' and 'final' weight lists.
        response_A_before, response_B_before: Pre-training response strengths.
        response_A_after, response_B_after: Post-training response strengths.
        pattern_A, pattern_B: Lists of active input indices per pattern.
    """
    logger.info("Experiment 4: Pattern selectivity learning")

    n_pre = 5
    T_per_pattern = 2.0
    n_repetitions = 10
    dt = 1e-3
    window = 0.1

    synapses = [STDPSynapse(w_init=0.5) for _ in range(n_pre)]
    pattern_A = [0, 1, 2]
    pattern_B = [2, 3, 4]

    def measure_response(synapses, active_inputs, duration=1.0):
        """
        Measure how strongly the network responds to a given input pattern.

        Returns the cumulative weighted input over the duration, which
        approximates how much drive the pattern provides to the post neuron.
        """
        spikes = [
            poisson_spikes(30 if i in active_inputs else 3, duration, dt)
            for i in range(n_pre)
        ]
        total = 0.0
        t = 0.0
        while t < duration - window:
            total += sum(
                synapses[i].w * len(spikes[i][(spikes[i] >= t) & (spikes[i] < t + window)])
                for i in range(n_pre)
            )
            t += window
        return total

    response_A_before = measure_response(synapses, pattern_A)
    response_B_before = measure_response(synapses, pattern_B)
    weight_snapshots = {"initial": [s.w for s in synapses]}

    # Alternate pattern presentations during training
    for _ in range(n_repetitions):
        for active in [pattern_A, pattern_B]:
            pre_trains = [
                poisson_spikes(30 if i in active else 3, T_per_pattern, dt)
                for i in range(n_pre)
            ]

            t = 0.0
            while t < T_per_pattern - window:
                total_drive = sum(
                    synapses[i].w * len(
                        pre_trains[i][(pre_trains[i] >= t) & (pre_trains[i] < t + window)]
                    )
                    for i in range(n_pre)
                )
                # Post firing rate proportional to weighted input, capped at 40 Hz
                post_rate = min(total_drive * 5, 40)
                post_times = poisson_spikes(post_rate, window, dt)

                for i in range(n_pre):
                    win_pre = (
                        pre_trains[i][(pre_trains[i] >= t) & (pre_trains[i] < t + window)] - t
                    )
                    synapses[i].update(win_pre, post_times)
                t += window

    weight_snapshots["final"] = [s.w for s in synapses]
    response_A_after = measure_response(synapses, pattern_A)
    response_B_after = measure_response(synapses, pattern_B)

    return (
        weight_snapshots,
        response_A_before, response_B_before,
        response_A_after, response_B_after,
        pattern_A, pattern_B,
    )


def save_stdp_window_plot(dt_ms, dw_theory, dw_empirical, output_dir):
    """
    Save the STDP learning window plot showing LTP and LTD regions.

    Args:
        dt_ms: Array of Δt values in milliseconds.
        dw_theory: Theoretical weight change curve.
        dw_empirical: Empirically measured weight changes.
        output_dir: Destination directory.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d1117")
    bg, text_color, grid_color = "#161b22", "#e6edf3", "#21262d"
    ax.set_facecolor(bg)
    ax.tick_params(colors=text_color)
    for spine in ax.spines.values():
        spine.set_color(grid_color)

    ax.fill_between(dt_ms, dw_theory, 0, where=dw_theory > 0,
                    alpha=0.2, color="#3fb950", label="LTP region")
    ax.fill_between(dt_ms, dw_theory, 0, where=dw_theory < 0,
                    alpha=0.2, color="#f78166", label="LTD region")
    ax.plot(dt_ms, dw_theory, color="#58a6ff", lw=2, label="Theoretical curve")
    ax.scatter(dt_ms[::4], dw_empirical[::4], color="#d29922", s=14,
               zorder=5, label="Empirical (single spike pair)", alpha=0.9)
    ax.axhline(0, color="#8b949e", lw=1, ls="--")
    ax.axvline(0, color="#8b949e", lw=1, ls="--")
    ax.set_xlabel("Δt = t_post - t_pre (ms)", color=text_color)
    ax.set_ylabel("ΔW (weight change)", color=text_color)
    ax.set_title(
        "STDP Learning Window\nLTP for pre before post, LTD for post before pre",
        color=text_color,
    )
    ax.legend(facecolor=bg, labelcolor=text_color, fontsize=9)
    ax.text(-80, dw_theory.max() * 0.7, "LTP\n(pre then post)", color="#3fb950", fontsize=9)
    ax.text(60, dw_theory.min() * 0.7, "LTD\n(post then pre)", color="#f78166", fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, "stdp_window.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_single_synapse_plot(results, output_dir):
    """
    Save weight evolution curves for the three timing conditions.

    Args:
        results: Dict mapping condition name to weight history array.
        output_dir: Destination directory.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0d1117")
    bg, text_color, grid_color = "#161b22", "#e6edf3", "#21262d"
    ax.set_facecolor(bg)
    ax.tick_params(colors=text_color)
    for spine in ax.spines.values():
        spine.set_color(grid_color)

    colors = {"Correlated (+10ms)": "#3fb950", "Uncorrelated": "#8b949e",
              "Anti-correlated (-10ms)": "#f78166"}
    for condition, weights in results.items():
        t_axis = np.linspace(0, 10, len(weights))
        ax.plot(t_axis, weights, color=colors[condition], lw=2, label=condition)

    ax.axhline(0.5, color="#8b949e", lw=1, ls=":", alpha=0.5, label="Initial weight")
    ax.set_xlabel("Time (s)", color=text_color)
    ax.set_ylabel("Synaptic Weight", color=text_color)
    ax.set_title("Single Synapse Weight Evolution Under Different Timing Conditions",
                 color=text_color)
    ax.legend(facecolor=bg, labelcolor=text_color)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.15, color=grid_color)

    plt.tight_layout()
    path = os.path.join(output_dir, "single_synapse.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_network_competition_plot(weight_history, corr_idx, uncorr_idx, output_dir):
    """
    Save two panels showing weight trajectories and final weight distribution.

    Args:
        weight_history: Dict mapping synapse index to weight history.
        corr_idx: Indices of correlated synapses.
        uncorr_idx: Indices of uncorrelated synapses.
        output_dir: Destination directory.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")
    bg, text_color, grid_color = "#161b22", "#e6edf3", "#21262d"

    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    n_steps = len(list(weight_history.values())[0])
    t_axis = np.linspace(0, 30, n_steps)

    for i in corr_idx:
        ax1.plot(t_axis, weight_history[i], color="#3fb950", lw=1.5, alpha=0.8,
                 label="Correlated" if i == corr_idx[0] else "")
    for i in uncorr_idx:
        ax1.plot(t_axis, weight_history[i], color="#f78166", lw=1.5, alpha=0.8,
                 label="Uncorrelated" if i == uncorr_idx[0] else "")

    ax1.axhline(0.5, color="#8b949e", lw=1, ls=":", alpha=0.5)
    ax1.set_xlabel("Time (s)", color=text_color)
    ax1.set_ylabel("Synaptic Weight", color=text_color)
    ax1.set_title("Weight Trajectories: Correlated vs Uncorrelated", color=text_color)
    ax1.legend(facecolor=bg, labelcolor=text_color)
    ax1.set_ylim(-0.05, 1.05)

    final_weights = [weight_history[i][-1] for i in range(len(weight_history))]
    colors = ["#3fb950" if i in corr_idx else "#f78166" for i in range(len(final_weights))]
    bars = ax2.bar(range(len(final_weights)), final_weights, color=colors, alpha=0.85)
    ax2.axhline(0.5, color="#8b949e", lw=1, ls="--", label="Initial weight")
    ax2.set_xlabel("Synapse Index", color=text_color)
    ax2.set_ylabel("Final Weight", color=text_color)
    ax2.set_title("Final Weights After STDP Training", color=text_color)
    ax2.legend(facecolor=bg, labelcolor=text_color)
    ax2.set_ylim(0, 1.1)

    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(color="#3fb950", label="Correlated"),
        Patch(color="#f78166", label="Uncorrelated"),
    ], facecolor=bg, labelcolor=text_color)

    plt.tight_layout()
    path = os.path.join(output_dir, "network_competition.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_pattern_selectivity_plot(weight_snaps, rA_bef, rB_bef, rA_aft, rB_aft,
                                   pattern_A, pattern_B, output_dir):
    """
    Save weight changes and response comparisons for the pattern learning experiment.

    Args:
        weight_snaps: Dict with 'initial' and 'final' weight lists.
        rA_bef, rB_bef: Pre-training response to patterns A and B.
        rA_aft, rB_aft: Post-training response to patterns A and B.
        pattern_A, pattern_B: Active synapse indices per pattern.
        output_dir: Destination directory.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")
    bg, text_color, grid_color = "#161b22", "#e6edf3", "#21262d"

    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    n_syn = len(weight_snaps["initial"])
    x = np.arange(n_syn)
    w = 0.35
    ax1.bar(x - w / 2, weight_snaps["initial"], w, color="#58a6ff", alpha=0.7, label="Before training")
    ax1.bar(x + w / 2, weight_snaps["final"], w, color="#d29922", alpha=0.9, label="After training")

    for xi in pattern_A:
        ax1.axvspan(xi - 0.5, xi + 0.5, alpha=0.07, color="#3fb950")
    for xi in pattern_B:
        ax1.axvspan(xi - 0.5, xi + 0.5, alpha=0.07, color="#f78166")

    ax1.set_xlabel("Synapse Index", color=text_color)
    ax1.set_ylabel("Weight", color=text_color)
    ax1.set_title("Pattern A (green) and Pattern B (red) Active Regions", color=text_color)
    ax1.legend(facecolor=bg, labelcolor=text_color)
    ax1.set_ylim(0, 1.1)

    categories = ["Pattern A\n(before)", "Pattern B\n(before)",
                  "Pattern A\n(after)", "Pattern B\n(after)"]
    values = [rA_bef, rB_bef, rA_aft, rB_aft]
    bar_colors = ["#58a6ff", "#58a6ff", "#3fb950", "#f78166"]
    bars = ax2.bar(categories, values, color=bar_colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", color=text_color, fontsize=9)

    ax2.axvline(1.5, color="#8b949e", lw=1.5, ls="--", alpha=0.7)
    ax2.set_ylabel("Cumulative Post-Synaptic Drive", color=text_color)
    ax2.set_title("Response Strength Before and After STDP Training", color=text_color)

    plt.tight_layout()
    path = os.path.join(output_dir, "pattern_selectivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Saved {path}")


def save_summary(exp1, exp2, exp3, exp4, output_dir):
    """
    Save a plain-text summary of all experiment results.

    Args:
        exp1: Tuple (dt_ms, dw_theory, _) from Experiment 1.
        exp2: Dict of condition -> weight history from Experiment 2.
        exp3: Tuple (weight_history, corr_idx, uncorr_idx) from Experiment 3.
        exp4: Tuple of pattern learning results from Experiment 4.
        output_dir: Destination directory.
    """
    dt_ms, dw_theory, _ = exp1
    wh, corr_idx, uncorr_idx = exp3
    (w_snaps, rA_bef, rB_bef, rA_aft, rB_aft, pA, pB) = exp4

    corr_final = np.mean([wh[i][-1] for i in corr_idx])
    uncorr_final = np.mean([wh[i][-1] for i in uncorr_idx])
    winner = "A" if rA_aft > rB_aft else "B"

    lines = [
        "STDP Plasticity Simulator - Results",
        "=" * 50,
        "",
        "Experiment 1: STDP Learning Window",
        f"  LTP peak (pre before post) : +{dw_theory.max():.4f}",
        f"  LTD peak (post before pre) : {dw_theory.min():.4f}",
        "",
        "Experiment 2: Single Synapse Weight Evolution",
    ]
    for condition, weights in exp2.items():
        lines.append(
            f"  {condition:<30}: init={weights[0]:.3f}  final={weights[-1]:.3f}  "
            f"delta={weights[-1] - weights[0]:+.3f}"
        )
    lines += [
        "",
        "Experiment 3: Network Competitive Specialisation",
        f"  Correlated synapses mean final weight   : {corr_final:.3f}",
        f"  Uncorrelated synapses mean final weight : {uncorr_final:.3f}",
        f"  Specialisation ratio                    : {corr_final / max(uncorr_final, 1e-9):.2f}x",
        "",
        "Experiment 4: Pattern Selectivity",
        f"  Pattern A response: {rA_bef:.1f} (before) -> {rA_aft:.1f} (after)",
        f"  Pattern B response: {rB_bef:.1f} (before) -> {rB_aft:.1f} (after)",
        f"  Network became selective for Pattern {winner}",
        "",
        "Summary: all experiments demonstrate Hebbian learning from first principles.",
        "Neurons that fire together, wire together.",
    ]

    path = os.path.join(output_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    print("Project 05: STDP Plasticity Simulator")
    print(f"Outputs will be saved to: {OUTPUT_DIR}")
    print()

    print("Running Experiment 1: STDP learning window...")
    exp1 = run_experiment_1_stdp_window()
    dt_ms, dw_theory, dw_emp = exp1
    save_stdp_window_plot(dt_ms, dw_theory, dw_emp, OUTPUT_DIR)

    print("Running Experiment 2: Single synapse weight evolution...")
    exp2 = run_experiment_2_single_synapse()
    save_single_synapse_plot(exp2, OUTPUT_DIR)

    print("Running Experiment 3: Network competitive specialisation...")
    exp3 = run_experiment_3_network()
    wh, corr_idx, uncorr_idx = exp3
    save_network_competition_plot(wh, corr_idx, uncorr_idx, OUTPUT_DIR)

    print("Running Experiment 4: Pattern selectivity learning...")
    exp4 = run_experiment_4_pattern_learning()
    w_snaps, rA_bef, rB_bef, rA_aft, rB_aft, pA, pB = exp4
    save_pattern_selectivity_plot(w_snaps, rA_bef, rB_bef, rA_aft, rB_aft, pA, pB, OUTPUT_DIR)

    save_summary(exp1, exp2, exp3, exp4, OUTPUT_DIR)

    corr_final = np.mean([wh[i][-1] for i in corr_idx])
    uncorr_final = np.mean([wh[i][-1] for i in uncorr_idx])
    winner = "A" if rA_aft > rB_aft else "B"

    print("\nResults:")
    print(f"  Exp 1: LTP peak +{dw_theory.max():.4f}  LTD peak {dw_theory.min():.4f}")
    print(f"  Exp 2: Correlated {exp2['Correlated (+10ms)'][-1]:.3f}  Anti-correlated {exp2['Anti-correlated (-10ms)'][-1]:.3f}")
    print(f"  Exp 3: Correlated {corr_final:.3f} vs uncorrelated {uncorr_final:.3f} ({corr_final / max(uncorr_final, 1e-9):.1f}x)")
    print(f"  Exp 4: Selective for Pattern {winner}")
    print(f"\nAll outputs saved to {OUTPUT_DIR}/")
