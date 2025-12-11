import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jn
import random
import math
import pandas as pd

# ==============================================================================
# Forward Model (Biot-Stoll with Contact Squirt Flow & Shear)
# ==============================================================================
def biot_sck(d, n):
    """
    Calculates the reflection coefficient (RL) and absorption (ABSP)
    for a given grain size (d) and porosity (n) using the Biot-Stoll model.
    """
    # This function can produce invalid values (NaN or infinity) for certain
    # input combinations. We handle these cases by suppressing warnings here
    # and checking for finite values in the misfit function.
    with np.errstate(divide='ignore', invalid='ignore'):
        # --- Physical Constants ---
        rho_f = 1000   # Fluid Density (kg/m3)
        k_f = 2.2e9    # Fluid Bulk Modulus (Pa)
        rho_g = 2650   # Grain Density (kg/m3)
        k_r = 36e9     # Grain Bulk Modulus (Pa)
        eta = 0.001    # Fluid Viscosity (Kg/ms)
        f = 10000      # Frequency (Hz)
        omega = 2 * np.pi * f

        # --- Helper Functions ---
        def permeability(d, n, K=5):
            return (d**2 * n**3) / (36 * K * (1 - n)**2)

        def pore_size(d, n):
            return (d * n) / (3 * (1 - n))

        def tortuosity(d):
            phi = -np.log2(d * 1000)
            c = np.where(phi <= 2, 1.35,
                         np.where(phi >= 8, 3.0, -0.3 + 0.4125 * phi))
            return c

        def shear_mod(n, z=0.5, rho_g=2650, rho_f=1000, K0=0.5):
            e = n / (1 - n)
            T_z = (1 - n) * (rho_g - rho_f) * 9.81 * z
            T_x = K0 * T_z
            T_y = K0 * T_z
            T_a = (T_x + T_y + T_z) / 3
            mu_r = 1.835e5 * e**(-1.12) * np.sqrt(T_a)
            return mu_r

        def bulk_mod(mu_r, d):
            phi = -np.log2(d * 1000)
            poisson = np.where(phi <= 2, 0.15,
                             np.where(phi >= 8, 0.35, -0.05 + 0.05 * phi))
            K_br = (2 / 3) * mu_r * (1 + poisson) / (1 - 2 * poisson)
            return K_br

        def log_decrement(z=0.5, z0=0.1):
            del_zs = 0.1 * np.sqrt(z0 / z)
            del_zf = 0.1 * np.sqrt(z0 / z)
            return del_zf, del_zs

        def T(epsilon):
            sqrt_i = np.sqrt(1j)
            return (-sqrt_i) * jn(1, epsilon * sqrt_i) / jn(0, epsilon * sqrt_i)

        def funF(epsilon):
            T_epsilon = T(epsilon)
            return (epsilon / 4) * T_epsilon / (1 - (2j / epsilon) * T_epsilon)

        # --- Main Calculation ---
        mu = permeability(d, n)
        a_p = pore_size(d, n)
        c = tortuosity(d)
        mu_r = shear_mod(n)
        K_br = bulk_mod(mu_r, d)
        del_zf, del_zs = log_decrement()

        K_b = K_br * (1 + 1j * del_zf / np.pi)
        mu_b = mu_r * (1 + 1j * del_zs / np.pi)

        D = k_r * (1 + n * (k_r / k_f - 1))
        C = k_r * (k_r - K_b) / (D - K_b)
        H = (k_r - K_b)**2 / (D - K_b) + K_b + 4 * mu_b / 3
        M = k_r**2 / (D - K_b)

        m = c * rho_f / n
        k_a = a_p * (rho_f * omega / eta)**0.5
        F = funF(k_a)
        F = np.conjugate(F)
        rho = n * rho_f + (1 - n) * rho_g

        coeff = [
            -H * M + C**2,
            H * m * omega**2 + M * rho * omega**2 - H * 1j * omega * F * eta / mu - 2 * C * rho_f * omega**2,
            -rho * m * omega**4 + rho * omega**3 * 1j * F * eta / mu + rho_f**2 * omega**4
        ]

        if not np.all(np.isfinite(coeff)):
            return np.nan, np.nan

        l_squared_roots = np.roots(coeff)
        k1, k2 = np.sqrt(l_squared_roots)

        G1 = (H * k1 * k1 - rho * omega**2) / (C * k1 * k1 - rho_f * omega**2)
        G2 = (rho * omega**2 - H * k2 * k2) / (rho_f * omega**2 - C * k1 * k1)

        AA = np.array([
            [1, (G1 - 1), (G2 - 1)],
            [rho_f * 1530 * omega, (H*k1-C*k1*G1), (H*k2-C*k2*G2)],
            [-rho_f * 1530 * omega, (M*k1*G1-C*k1), (M*k2*G2-C*k2)]
        ])

        BB = np.array([-1, rho_f*1530*omega, rho_f*1530*omega])

        try:
            X = np.linalg.solve(AA, BB)
        except np.linalg.LinAlgError:
            return np.nan, np.nan

        RL = 10 * np.log10((np.abs(X[0]))**2)
        ABSP = -(k2.imag) * 8.686
        return RL, ABSP


# ==============================================================================
# Simulated Annealing Implementation
# ==============================================================================
class SimulatedAnnealingInversion:
    def __init__(self, target_rl, target_absp, d_bounds, n_bounds,
                 initial_temp=100.0, final_temp=0.1, cooling_rate=0.99,
                 steps_per_temp=100):
        self.target_rl = target_rl
        self.target_absp = target_absp
        self.d_bounds = d_bounds
        self.n_bounds = n_bounds
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.cooling_rate = cooling_rate
        self.steps_per_temp = steps_per_temp
        self.history = []

    def _calculate_misfit(self, d, n):
        """Calculates the misfit (energy) for a given solution."""
        rl_pred, absp_pred = biot_sck(d, n)

        # Handle cases where the forward model fails by returning a large misfit
        if not np.isfinite(rl_pred) or not np.isfinite(absp_pred):
            return float('inf')

        # Normalized Euclidean distance
        rl_error = ((rl_pred - self.target_rl) / self.target_rl)**2
        absp_error = ((absp_pred - self.target_absp) / self.target_absp)**2
        misfit = np.sqrt(rl_error + absp_error)

        return misfit

    def _get_neighbor(self, current_solution):
        """Generates a random neighboring solution."""
        d, n = current_solution['d'], current_solution['n']

        # Take a small random step
        d_step = (self.d_bounds[1] - self.d_bounds[0]) * 0.05
        n_step = (self.n_bounds[1] - self.n_bounds[0]) * 0.05

        d_new = d + random.uniform(-d_step, d_step)
        n_new = n + random.uniform(-n_step, n_step)

        # Enforce bounds
        d_new = np.clip(d_new, self.d_bounds[0], self.d_bounds[1])
        n_new = np.clip(n_new, self.n_bounds[0], self.n_bounds[1])

        return {'d': d_new, 'n': n_new}

    def run(self):
        """Runs the simulated annealing algorithm."""
        print("Starting simulated annealing...")

        # 1. Initial Solution
        current_d = random.uniform(self.d_bounds[0], self.d_bounds[1])
        current_n = random.uniform(self.n_bounds[0], self.n_bounds[1])
        current_solution = {'d': current_d, 'n': current_n}
        current_misfit = self._calculate_misfit(current_d, current_n)

        best_solution = current_solution.copy()
        best_misfit = current_misfit

        temp = self.initial_temp

        # 2. Main Loop
        while temp > self.final_temp:
            for _ in range(self.steps_per_temp):
                # Generate a neighbor
                neighbor_solution = self._get_neighbor(current_solution)
                neighbor_misfit = self._calculate_misfit(neighbor_solution['d'], neighbor_solution['n'])

                # Store history for later plotting
                self.history.append({'d': neighbor_solution['d'], 'n': neighbor_solution['n'], 'misfit': neighbor_misfit})

                # Decide whether to accept the new solution
                delta_misfit = neighbor_misfit - current_misfit

                if delta_misfit < 0: # If neighbor is better, always accept
                    current_solution = neighbor_solution
                    current_misfit = neighbor_misfit
                    if current_misfit < best_misfit:
                        best_solution = current_solution.copy()
                        best_misfit = current_misfit
                else: # If neighbor is worse, accept with a certain probability
                    acceptance_prob = math.exp(-delta_misfit / temp)
                    if random.random() < acceptance_prob:
                        current_solution = neighbor_solution
                        current_misfit = neighbor_misfit

            # Cool down
            temp *= self.cooling_rate
            print(f"Temperature: {temp:.2f} | Current Misfit: {current_misfit:.4f} | Best Misfit: {best_misfit:.4f}")

        print("Simulated annealing finished.")
        print(f"Best solution found: d={best_solution['d']:.6f}, n={best_solution['n']:.4f} with misfit={best_misfit:.4f}")
        return self.history


# ==============================================================================
# Plotting and TikZ Export
# ==============================================================================
def save_for_tikz(d_mm, n, misfits, best_d, best_n, target_rl, target_absp, d_mean, d_std, n_mean, n_std, corr):
    """
    Saves the plot data and generates a corresponding .tex file for TikZ.
    """
    # 1. Save data to a .dat file
    data_for_export = pd.DataFrame({
        'd_mm': d_mm,
        'n': n,
        'misfit': misfits
    })
    data_filename = 'plot_data.dat'
    data_for_export.to_csv(data_filename, sep=' ', index=False)
    print(f"Data for plotting saved to '{data_filename}'")

    # 2. Define the LaTeX/TikZ code as a string
    tikz_code = f"""
\\documentclass[border=10pt]{{standalone}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.18}}
\\usepgfplotslibrary{{colorbrewer}}

\\begin{{document}}
\\begin{{tikzpicture}}
    \\begin{{axis}}[
        width=12cm,
        height=12cm,
        xlabel={{Grain Size, $d$ (mm)}},
        ylabel={{Porosity, $n$}},
        title={{\\textbf{{Top 50 Inversion Solutions}}}},
        grid=major,
        grid style={{dashed,gray!50}},
        legend pos=south east,
        colorbar,
        colorbar style={{
            ylabel={{Misfit Value}},
            /pgf/number format/.cd,
            fixed,
            precision=3,
        }},
        xticklabel style={{
            /pgf/number format/.cd,
            fixed,
            precision=3
        }},
        yticklabel style={{
            /pgf/number format/.cd,
            fixed,
            precision=3
        }},
        colormap/viridis,
    ]

    % Scatter plot from the data file
    \\addplot[
        scatter,
        only marks,
        point meta=\\thisrow{{misfit}},
        scatter src=explicit,
        mark=*,
        mark size=2.5pt,
        draw=black,
        line width=0.2pt,
    ] table [x=d_mm, y=n, meta=misfit] {{{data_filename}}};

    % Add legend entry for the scatter plot
    \\addlegendentry{{Top 50 Solutions}}

    % Highlight the best solution
    \\addplot[
        mark=star,
        mark size=6pt,
        red,
        mark options={{solid, fill=red!50}},
        line style={{draw=none}}
    ] coordinates {{
        ({best_d:.3f}, {best_n:.3f})
    }};
    \\addlegendentry{{Best Solution ($d={best_d:.3f}$ mm, $n={best_n:.3f}$)}}

    \\end{{axis}}

    % --- Annotation Boxes ---
    % Box for Target Values
    \\node[
        draw, rounded corners, fill=orange!20,
        align=left, text width=3.5cm,
        anchor=north west,
        inner sep=5pt
    ] at (current axis.north east) [xshift=1cm, yshift=-1cm] {{
        \\textbf{{Target Values}} \\\\ \\\\
        RL: {target_rl:.2f} dB \\\\
        ABSP: {target_absp:.2f} dB/m
    }};

    % Box for Statistics
    \\node[
        draw, rounded corners, fill=blue!10,
        align=left, text width=3.5cm,
        anchor=north west,
        inner sep=5pt
    ] at (current axis.north east) [xshift=1cm, yshift=-4.5cm] {{
        \\textbf{{Statistics (Top 50)}} \\\\ \\\\
        Mean $d$ ($\\mu$) = {d_mean:.3f} mm \\\\
        Std $d$ ($\\sigma$) = {d_std:.3f} mm \\\\ \\\\
        Mean $n$ ($\\mu$) = {n_mean:.3f} \\\\
        Std $n$ ($\\sigma$) = {n_std:.3f} \\\\ \\\\
        Corr($d, n$) = {corr:.3f}
    }};

\\end{{tikzpicture}}
\\end{{document}}
"""

    # 3. Save the TikZ code to a .tex file
    tex_filename = 'tikz_plot.tex'
    with open(tex_filename, 'w') as f:
        f.write(tikz_code)
    print(f"LaTeX/TikZ code saved to '{tex_filename}'")


def plot_sa_results(history, target_rl, target_absp):
    """
    Plots the top 50 best-fitting solutions, displays their statistics,
    and calls the TikZ export function.
    """
    # Use a standard serif font for a professional look
    try:
        plt.rcParams.update({'font.family': 'serif'})
    except:
        pass

    if not history:
        print("No valid solutions found in history to plot.")
        return

    valid_history = [s for s in history if np.isfinite(s['misfit'])]
    if not valid_history:
        print("All solutions resulted in invalid misfits.")
        return

    sorted_history = sorted(valid_history, key=lambda x: x['misfit'])
    top_50 = sorted_history[:50]

    if len(top_50) < 50:
        print(f"Warning: Found only {len(top_50)} valid solutions.")
        if not top_50:
             print("Could not find any top solutions.")
             return

    # --- Data Preparation and Unit Conversion ---
    d_values_m = np.array([s['d'] for s in top_50])
    d_values_mm = d_values_m * 1000

    n_values = np.array([s['n'] for s in top_50])
    misfits = np.array([s['misfit'] for s in top_50])

    best_d_mm = top_50[0]['d'] * 1000
    best_n = top_50[0]['n']

    # --- Calculate Statistics (using mm for grain size) ---
    d_mean = np.mean(d_values_mm)
    d_std = np.std(d_values_mm)
    n_mean = np.mean(n_values)
    n_std = np.std(n_values)
    correlation = np.corrcoef(d_values_mm, n_values)[0, 1]

    # --- Create the Matplotlib Plot ---
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(left=0.12, right=0.65, top=0.9, bottom=0.1)

    scatter = ax.scatter(d_values_mm, n_values, c=misfits, cmap='viridis_r', alpha=0.8,
                         edgecolors='k', s=80, label='Top 50 Solutions')
    ax.plot(best_d_mm, best_n, 'r*', markersize=20, markeredgecolor='k',
            label=f'Best Solution (d={best_d_mm:.3f} mm, n={best_n:.3f})')

    ax.set_xlabel('Grain Size (d) [mm]', fontsize=14)
    ax.set_ylabel('Porosity (n)', fontsize=14)
    ax.set_title('Top 50 Inversion Solutions', fontsize=16, weight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.tick_params(axis='both', which='major', labelsize=12)

    cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Misfit Value', fontsize=14)

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    target_textstr = ("Target Values\n\n"
                      f"RL: {target_rl:.2f} dB\n"
                      f"ABSP: {target_absp:.2f} dB/m")
    fig.text(0.7, 0.8, target_textstr,
             transform=fig.transFigure, fontsize=11, verticalalignment='top', bbox=props)

    stats_textstr = ("Statistics (Top 50)\n\n"
                     f"Mean d (\u03BC) = {d_mean:.3f} mm\n"
                     f"Std d (\u03C3) = {d_std:.3f} mm\n\n"
                     f"Mean n (\u03BC) = {n_mean:.3f}\n"
                     f"Std n (\u03C3) = {n_std:.3f}\n\n"
                     f"Corr(d, n) = {correlation:.3f}")
    fig.text(0.7, 0.6, stats_textstr, transform=fig.transFigure, fontsize=11,
             verticalalignment='top', bbox=props)

    plt.show()

    # --- Call the TikZ Export Function ---
    save_for_tikz(d_values_mm, n_values, misfits, best_d_mm, best_n,
                  target_rl, target_absp, d_mean, d_std, n_mean, n_std, correlation)


if __name__ == '__main__':
    # --- 1. Define Target Values ---
    target_rl = -8  # Target Reflection Coefficient (dB)
    target_absp = 4  # Target Absorption (dB/m)

    # --- 2. Define Search Boundaries ---
    d_bounds = (0.000005, 0.001)  # Search range for grain size (m)
    n_bounds = (0.1, 0.99)      # Search range for porosity

    # --- 3. Instantiate and Run the Simulated Annealing ---
    inversion = SimulatedAnnealingInversion(
        target_rl=target_rl,
        target_absp=target_absp,
        d_bounds=d_bounds,
        n_bounds=n_bounds,
        initial_temp=1.0,
        final_temp=1e-5,
        cooling_rate=0.5,
        steps_per_temp=500
    )
    final_history = inversion.run()

    # --- 4. Plot the Results and Export ---
    plot_sa_results(final_history, target_rl, target_absp)