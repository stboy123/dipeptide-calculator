import os
import subprocess
import numpy as np
import MDAnalysis as mda
from scipy.spatial import cKDTree
from MDAnalysis.lib.distances import capped_distance
import multiprocessing
import re

# =========================================================================
# MULTIPROCESSING WORKER FOR FES
# =========================================================================
def _fes_worker_task(task_args):
    gro_file, xtc_file, sel_a_str, sel_b_str, frame_indices, n_pep = task_args
    import warnings
    warnings.filterwarnings('ignore')

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    is_pipi = False
    sel_check = (sel_a_str + " " + sel_b_str).lower()
    if "sc" in sel_check or "not name bb" in sel_check:
        is_pipi = True

    u = mda.Universe(gro_file, xtc_file)
    protein_res = u.select_atoms("protein").residues
    num_mols = len(protein_res) // n_pep
    
    mols_a = []
    mols_b = []
    mol_ids_a = []
    mol_ids_b = []
    
    for i in range(num_mols):
        mol_r = protein_res[i*n_pep : (i+1)*n_pep]
        a_atoms = mol_r.atoms.select_atoms(sel_a_str)
        b_atoms = mol_r.atoms.select_atoms(sel_b_str)
        
        if len(a_atoms) > 0:
            mols_a.append(a_atoms)
            mol_ids_a.append(i)
        if len(b_atoms) > 0:
            mols_b.append(b_atoms)
            mol_ids_b.append(i)

    if len(mols_a) == 0 or len(mols_b) == 0:
        return [], []

    box_dims = u.dimensions[:3]
    box_center = box_dims / 2.0
    
    dist_list = []
    angle_list = []

    def get_orientation_vector(pos, center):
        if len(pos) >= 3:
            n = np.cross(pos[1] - pos[0], pos[2] - pos[0])
            norm = np.linalg.norm(n)
            return n / norm if norm > 1e-6 else np.array([0, 0, 1])
        elif len(pos) >= 2:
            v = pos[1] - pos[0]
            norm = np.linalg.norm(v)
            return v / norm if norm > 1e-6 else np.array([0, 0, 1])
        else:
            v = pos[0] - center
            norm = np.linalg.norm(v)
            return v / norm if norm > 1e-6 else np.array([0, 0, 1])

    for frame in frame_indices:
        ts = u.trajectory[frame] 
        
        cog_a = np.array([m.center_of_geometry() for m in mols_a])
        cog_b = np.array([m.center_of_geometry() for m in mols_b])

        tree = cKDTree(cog_b % box_dims, boxsize=box_dims)

        dists, indices = tree.query(cog_a % box_dims, k=5, workers=1)
        dists = np.atleast_2d(dists)
        indices = np.atleast_2d(indices)

        for i in range(len(mols_a)):
            mol_id_i = mol_ids_a[i]
            best_d = 999.0
            best_idx_b = -1
            
            for k_idx in range(dists.shape[1]):
                idx_b = indices[i, k_idx]
                d = dists[i, k_idx] / 10.0
                mol_id_j = mol_ids_b[idx_b]
                
                if mol_id_i != mol_id_j:
                    best_d = d
                    best_idx_b = idx_b
                    break

            if best_d <= 1.2 and best_idx_b != -1:
                atoms_i = mols_a[i].positions
                atoms_j = mols_b[best_idx_b].positions
                
                vec_i = get_orientation_vector(atoms_i, box_center)
                vec_j = get_orientation_vector(atoms_j, box_center)

                cosine_angle = np.dot(vec_i, vec_j)
                angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
                
                if is_pipi and angle > 90:
                    angle = 180 - angle

                dist_list.append(best_d)
                angle_list.append(angle)

    return dist_list, angle_list
def _imsd_worker_task(task_args):
    gro_file, xtc_file, select_str, cutoff_space, n_pep, frame_indices, masses_arr = task_args
    import warnings
    warnings.filterwarnings('ignore')

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    u = mda.Universe(gro_file, xtc_file)
    u.atoms.masses = masses_arr

    peptide_group = u.select_atoms(select_str)
    residues = peptide_group.residues
    num_residues = len(residues)
    num_mols = num_residues // n_pep
    resindex_to_idx = {res.resindex: i for i, res in enumerate(residues)}

    cluster_calc = ClusteringAnalyzer(cutoff_space, n_pep)

    all_pep_indices = peptide_group.atoms.indices
    uniform_atoms = (len(all_pep_indices) % num_mols == 0)
    if uniform_atoms:
        n_atoms_per_mol = len(all_pep_indices) // num_mols
        mol_masses_2d = peptide_group.atoms.masses.reshape(num_mols, n_atoms_per_mol)
        mol_total_masses = np.sum(mol_masses_2d, axis=1, keepdims=True)
    else:
        mol_atom_slices = []
        mol_masses_list = []
        for m in range(num_mols):
            m_atoms = residues[m * n_pep : (m + 1) * n_pep].atoms
            mol_atom_slices.append(m_atoms.indices)
            mol_masses_list.append(m_atoms.masses)

    chunk_rel_coms = np.zeros((len(frame_indices), num_mols, 3), dtype=np.float64)
    chunk_in_cluster = np.zeros((len(frame_indices), num_mols), dtype=bool)

    for idx, frame in enumerate(frame_indices):
        ts = u.trajectory[frame]
        box_dims = u.dimensions[:3]

        all_clusters, _ = cluster_calc.calculate(peptide_group, num_residues, resindex_to_idx, u.dimensions)
        if not all_clusters:
            continue

        largest_c_res = max(all_clusters, key=len)
        largest_c_mols = set(res_idx // n_pep for res_idx in largest_c_res)
        for m in largest_c_mols:
            chunk_in_cluster[idx, m] = True

        largest_c_atom_indices = residues[largest_c_res].atoms.indices
        pos_cluster = u.atoms.positions[largest_c_atom_indices] % box_dims
        shifts = np.zeros(3)
        for ax in range(3):
            L = box_dims[ax]
            coords = np.sort(pos_cluster[:, ax])
            gaps = np.append(np.diff(coords), coords[0] + L - coords[-1])
            split_point = coords[np.argmax(gaps)]
            shifts[ax] = L - split_point - 0.001

        unwrapped_all_pos = (u.atoms.positions + shifts) % box_dims

        c_pos = unwrapped_all_pos[largest_c_atom_indices]
        c_masses = u.atoms.masses[largest_c_atom_indices]
        cluster_com = np.sum(c_pos * c_masses[:, None], axis=0) / np.sum(c_masses)

        if uniform_atoms:
            pep_pos_3d = unwrapped_all_pos[all_pep_indices].reshape(num_mols, n_atoms_per_mol, 3)
            all_mol_coms = np.einsum('mij,mi->mj', pep_pos_3d, mol_masses_2d) / mol_total_masses
        else:
            all_mol_coms = np.zeros((num_mols, 3), dtype=np.float64)
            for m in range(num_mols):
                m_pos = unwrapped_all_pos[mol_atom_slices[m]]
                m_mass = mol_masses_list[m]
                all_mol_coms[m] = np.sum(m_pos * m_mass[:, None], axis=0) / np.sum(m_mass)

        chunk_rel_coms[idx] = all_mol_coms - cluster_com

    return chunk_rel_coms, chunk_in_cluster

class GromacsProcessor:
    def __init__(self, custom_path='gmx'):
        self.gmx_path = custom_path

    def make_whole(self, tpr_file, xtc_file, output_xtc):
        print(f"\n[+] Fixing PBC for {xtc_file}...")
        cmd = f"echo 0 | {self.gmx_path} trjconv -s {tpr_file} -f {xtc_file} -o {output_xtc} -pbc whole"
        try:
            result = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0:
                print(f"[✔] PBC fixed successfully! Output: {output_xtc}")
                return True
            else:
                return False
        except Exception as e:
            return False

    def calculate_sasa(self, tpr_file, xtc_file, output_xvg, selection="Protein"):
        print(f"\n[+] Calculating SASA for {xtc_file}...")
        cmd = f"echo {selection} | {self.gmx_path} sasa -s {tpr_file} -f {xtc_file} -o {output_xvg}"
        try:
            result = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0:
                print(f"[✔] SASA calculated successfully! Output: {output_xvg}")
                return True
            else:
                return False
        except Exception as e:
            return False

    def process_ap_from_sasa(self, tpr_file, xtc_file, selection="Protein"):
        """
        Runs SASA, reads the output, calculates AP (SASA_0 / SASA_t),
        and returns the times and AP values. Does not interfere with other files.
        """
        martini_radii = (
            "; Normal beads (4 heavy atoms) - radius ~0.24 nm\n"
            "BB   0.24\nQ1   0.24\nQ2   0.24\nQ3   0.24\nQ4   0.24\nQ5   0.24\nQa   0.24\nQd   0.24\n"
            "; Small beads (3 heavy atoms) - radius ~0.21 nm\n"
            "SC1  0.21\nSC2  0.21\nSC3  0.21\nSC4  0.21\nSC5  0.21\n"
            "; Tiny beads (2 heavy atoms) - radius 0.17 nm\n"
            "TC1  0.17\nTC2  0.17\nTC3  0.17\nTC4  0.17\nTC5  0.17\n"
        )
        with open("vdwradii.dat", "w") as f:
            f.write(martini_radii)

        temp_sasa_xvg = "temp_sasa_for_ap_calculation.xvg"
        print(f"\n[+] Running background SASA to compute Aggregation Propensity (AP)...")
        cmd = f"echo {selection} | {self.gmx_path} sasa -s {tpr_file} -f {xtc_file} -o {temp_sasa_xvg}"
        
        try:
            result = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode != 0 or not os.path.exists(temp_sasa_xvg):
                print("[-] Failed to calculate SASA for AP calculation.")
                if os.path.exists("vdwradii.dat"): os.remove("vdwradii.dat")
                return None
        except Exception as e:
            print(f"[-] Exception while running SASA for AP: {e}")
            if os.path.exists("vdwradii.dat"): os.remove("vdwradii.dat")
            return None

        times = []
        sasa_values = []
        with open(temp_sasa_xvg, 'r') as f:
            for line in f:
                if line.startswith(('@', '#')): 
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    times.append(float(parts[0]))
                    sasa_values.append(float(parts[1]))

        if not sasa_values:
            print("[-] No valid SASA data extracted.")
            if os.path.exists("vdwradii.dat"): os.remove("vdwradii.dat")
            return None

        sasa_0 = sasa_values[0]
        ap_values = []
        for s in sasa_values:
            if s > 0:
                ap_values.append(sasa_0 / s)
            else:
                ap_values.append(1.0)

        try:
            os.remove(temp_sasa_xvg)
            os.remove("vdwradii.dat")
        except OSError:
            pass

        return times, ap_values


class ClusteringAnalyzer:
    def __init__(self, cutoff_space, n_pep):
        self.cutoff_space = cutoff_space
        self.n_pep = n_pep

    def calculate(self, atom_group, num_residues, resindex_to_idx, box_dimensions):
        positions = atom_group.positions
        cutoff_A = self.cutoff_space * 10.0
        pairs = capped_distance(positions, positions, max_cutoff=cutoff_A, box=box_dimensions, return_distances=False)
        
        resindices = atom_group.resindices
        mol_ids = resindices // self.n_pep
        num_mols = num_residues // self.n_pep
        adj_list = {i: set() for i in range(num_mols)}
        
        if len(pairs) > 0:
            mol_pairs = mol_ids[pairs]
            valid_pairs = mol_pairs[mol_pairs[:, 0] != mol_pairs[:, 1]]
            if len(valid_pairs) > 0:
                unique_mol_pairs = np.unique(np.sort(valid_pairs, axis=1), axis=0)
                for p1, p2 in unique_mol_pairs:
                    adj_list[p1].add(p2)
                    adj_list[p2].add(p1) 
                
        visited = set()
        clusters = []
        
        for i in range(num_mols):
            if i not in visited:
                queue = [i]
                current_cluster = set([i])
                visited.add(i)
                
                while queue:
                    node = queue.pop(0)
                    for neighbor in adj_list[node]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            current_cluster.add(neighbor)
                            queue.append(neighbor)
                            
                cluster_res_indices = []
                for mol_idx in current_cluster:
                    for j in range(self.n_pep):
                        cluster_res_indices.append(mol_idx * self.n_pep + j)
                clusters.append(cluster_res_indices)
                
        return clusters, adj_list

class LiquidityAnalyzer: pass
class DensityAnalyzer: pass

# =========================================================================
# NEW ANALYZER: INTERNAL MSD (MULTIPROCESSING + VECTORIZED COM + FFT MSD)
# =========================================================================
class InternalMSDAnalyzer:
    def __init__(self, universe, cutoff_space, n_pep, cluster_calc):
        self.u = universe
        self.cutoff_space = cutoff_space
        self.n_pep = n_pep
        self.cluster_calc = cluster_calc

    @staticmethod
    def _compute_msd_fft(coords_nm):
        """
        Fast O(T log T) MSD calculation along axis 0 (time) using FFT autocorrelation.
        coords_nm shape: (n_frames, n_mols, 3)
        """
        n_frames = coords_nm.shape[0]
        D = np.square(coords_nm).sum(axis=-1)
        D = np.append(D, np.zeros((1, coords_nm.shape[1])), axis=0)

        n_fft = 1 << (2 * n_frames - 1).bit_length()
        F = np.fft.rfft(coords_nm, n=n_fft, axis=0)
        S2 = np.fft.irfft(F * np.conj(F), n=n_fft, axis=0)[:n_frames].sum(axis=-1)
        Q = 2.0 * D.sum(axis=0)
        S1 = np.zeros((n_frames, coords_nm.shape[1]), dtype=np.float64)

        for m in range(n_frames):
            Q -= (D[m - 1] if m > 0 else 0.0) + D[n_frames - m]
            S1[m] = Q / (n_frames - m)

        norm = np.arange(n_frames, 0, -1)[:, None]
        msd_per_mol = S1 - 2.0 * (S2 / norm)
        return np.mean(msd_per_mol, axis=1)

    def calculate_internal_msd(self, peptide_group, xtc_file, gro_file, select_str="protein",
                               b=0.0, e=-1.0, dt=0.0, residence_threshold=0.90,
                               target_seqs=None, n_threads=4):
        residues = peptide_group.residues
        num_residues = len(residues)
        num_mols = num_residues // self.n_pep

        mol_sequences = [
            "-".join(residues[m * self.n_pep : (m + 1) * self.n_pep].resnames).upper()
            for m in range(num_mols)
        ]
        unique_seqs = list(dict.fromkeys(mol_sequences))

        print(f"\n[+] Scanning trajectory to identify target frames for Internal MSD...")
        self.u.trajectory.rewind()
        target_frames = []
        times = []
        next_time = b

        for ts in self.u.trajectory:
            if ts is None: continue
            if ts.time < b - 0.001: continue
            if e >= 0 and ts.time > e + 0.001: break
            if dt > 0 and ts.time < next_time - 0.001: continue

            target_frames.append(ts.frame)
            times.append(ts.time)
            if dt > 0: next_time += dt

        n_frames = len(target_frames)
        if n_frames < 10:
            print("[-] Error: Not enough frames (<10) in the selected range to compute Internal MSD.")
            return None, None

        print(f"[i] Detected peptide species in system : {', '.join(unique_seqs)}")
        print(f"[i] Found {n_frames} frames. Launching {n_threads} parallel processes (Vectorized + FFT)...")

        chunks = [c for c in np.array_split(target_frames, n_threads) if len(c) > 0]
        masses_arr = self.u.atoms.masses.copy()
        tasks = [
            (gro_file, xtc_file, select_str, self.cutoff_space, self.n_pep, list(chunk), masses_arr)
            for chunk in chunks
        ]

        with multiprocessing.Pool(processes=len(tasks)) as pool:
            results = pool.map(_imsd_worker_task, tasks)

        all_rel_coms = np.concatenate([r[0] for r in results], axis=0)
        all_in_cluster = np.concatenate([r[1] for r in results], axis=0)

        selected_seqs = [s.upper().strip() for s in target_seqs] if target_seqs else unique_seqs
        residence_frac = np.sum(all_in_cluster, axis=0) / float(n_frames)
        all_coords_nm = all_rel_coms / 10.0

        max_lag = n_frames // 2
        dt_ps = (times[-1] - times[0]) / (n_frames - 1)
        lag_times_ps = np.arange(1, max_lag) * dt_ps

        results_dict = {}
        for seq in selected_seqs:
            resident_mols = [
                m for m in range(num_mols)
                if mol_sequences[m] == seq and residence_frac[m] >= residence_threshold
            ]

            if len(resident_mols) == 0:
                print(f"[!] Warning: Species '{seq}' has 0 molecules meeting {residence_threshold*100:.0f}% residence. Skipping.")
                continue

            resident_mols = np.array(resident_mols, dtype=int)
            coords_seq = all_coords_nm[:, resident_mols, :]
            msd_full = self._compute_msd_fft(coords_seq)
            msd_values_nm2 = msd_full[1:max_lag]

            results_dict[seq] = (msd_values_nm2, len(resident_mols))
            print(f"[✔] Computed Internal MSD (FFT) for {seq}: {len(resident_mols)} resident molecules.")

        if not results_dict:
            print("[-] Error: No resident molecules found for any target species.")
            return None, None

        return lag_times_ps, results_dict

    def export_and_plot_imsd(self, lag_times_ps, results_dict, base_output_file, fit_range_ns=(5.0, 30.0)):
        import matplotlib.pyplot as plt

        lag_times_ns = lag_times_ps / 1000.0
        fit_min_ns, fit_max_ns = fit_range_ns

        fit_mask = (lag_times_ns >= fit_min_ns) & (lag_times_ns <= fit_max_ns)
        if np.sum(fit_mask) < 2:
            end_idx = max(2, len(lag_times_ns) // 10)
            fit_mask = np.zeros_like(lag_times_ns, dtype=bool)
            fit_mask[:end_idx] = True
            fit_min_ns, fit_max_ns = lag_times_ns[0], lag_times_ns[end_idx - 1]

        print("\n========================================================")
        print("           INTERNAL MSD & DIFFUSION RESULTS             ")
        print("========================================================")
        print(f" Linear Fit Window      : {fit_min_ns:.2f} - {fit_max_ns:.2f} ns")

        fit_summary = {}
        is_multi = len(results_dict) > 1
        base_name, ext = os.path.splitext(base_output_file)
        if not ext:
            ext = ".xvg"

        for seq, (msd_values_nm2, n_resident) in results_dict.items():
            slope, intercept = np.polyfit(lag_times_ns[fit_mask], msd_values_nm2[fit_mask], 1)
            D_internal = max(0.0, slope / 6.0)
            fit_summary[seq] = (slope, intercept, D_internal, n_resident)

            print(f" [{seq}] Resident Mols : {n_resident}")
            print(f" 👉 [{seq}] Internal D  : {D_internal:.6f} nm^2/ns ({D_internal * 1e-5:.6e} cm^2/s)")
            print("--------------------------------------------------------")

            out_xvg = f"{base_name}_{seq}{ext}" if is_multi else f"{base_name}{ext}"
            with open(out_xvg, 'w') as f:
                f.write(f"# Internal Mean Squared Displacement (Cluster COM-Subtracted) - {seq}\n")
                f.write(f"# Resident Molecules: {n_resident}\n")
                f.write(f"# Fit Window (ns): {fit_min_ns:.2f} to {fit_max_ns:.2f}\n")
                f.write(f"# D_internal = {D_internal:.6f} nm^2/ns ({D_internal * 1e-5:.6e} cm^2/s)\n")
                f.write(f'@    title "Internal MSD ({seq})"\n')
                f.write('@    xaxis  label "Lag Time, \\xt\\f{} (ps)"\n')
                f.write('@    yaxis  label "Internal MSD (nm\\S2\\N)"\n')
                f.write('@TYPE xy\n')
                for t_ps, msd in zip(lag_times_ps, msd_values_nm2):
                    f.write(f"{t_ps:12.3f} {msd:12.6f}\n")
            print(f"[✔] Exported XVG file: {out_xvg}")

        print("========================================================\n")

        while True:
            ans = input("Do you want to plot and save the Internal MSD curve(s)? (yes/no): ").lower().strip()
            if ans in ['yes', 'y']:
                plt.figure(figsize=(8.5, 6))
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b']

                for idx, (seq, (msd_values_nm2, _)) in enumerate(results_dict.items()):
                    c = colors[idx % len(colors)]
                    slope, intercept, D_internal, n_res = fit_summary[seq]
                    plt.plot(lag_times_ns, msd_values_nm2, color=c, linewidth=2.5,
                             label=f'{seq} (N={n_res}): $D_{{int}}$ = {D_internal:.5f} nm$^2$/ns')
                    
                    t_fit = lag_times_ns[fit_mask]
                    plt.plot(t_fit, slope * t_fit + intercept, '--', color=c, alpha=0.8, linewidth=1.8)

                plt.xlabel('Lag Time, $\\tau$ (ns)', fontsize=13, fontweight='bold')
                plt.ylabel('Internal MSD (nm$^2$)', fontsize=13, fontweight='bold')
                plt.title('Internal Molecular Mobility (Cluster COM-Subtracted)', fontsize=15, fontweight='bold')
                plt.grid(True, linestyle='--', alpha=0.6)
                plt.legend(fontsize=11)
                plt.tight_layout()

                img_file = f"{base_name}.png"
                plt.savefig(img_file, dpi=300)
                print(f"[✔] Saved Internal MSD plot to: {img_file}")
                plt.show()
                break
            elif ans in ['no', 'n']:
                break
            else:
                print("Please type 'yes' or 'no'.")

            

def write_xvg(filename, title, y_label, time_data, value_data, legends=None, is_liquidity=False):
    if filename is None: return
    with open(filename, 'w') as f:
        f.write('# File generated by Loc\'s Analysis Tool\n')
        f.write(f'@    title "{title}"\n')
        f.write(f'@    xaxis  label "Time (ps)"\n')
        f.write(f'@    yaxis  label "{y_label}"\n')
        f.write('@TYPE xy\n')
        
        if is_liquidity:
            f.write('@ view 0.15, 0.15, 0.75, 0.85\n')
            f.write('@ legend on\n')
            f.write('@ legend box on\n')
            f.write('@ legend loctype view\n')
            f.write('@ legend 0.78, 0.8\n')
            f.write('@ legend length 2\n')
            
        if legends:
            for i, leg in enumerate(legends):
                f.write(f'@ s{i} legend "{leg}"\n')
                
        for i in range(len(time_data)):
            val = value_data[i]
            line = f"{time_data[i]:10.3f} "
            if isinstance(val, (list, tuple, np.ndarray)):
                line += " ".join([f"{v:.7f}" for v in val])
            else:
                line += f"{val:12.5f}"
            f.write(line + "\n")
    print(f"[*] Successfully written: {filename}")

def sync_masses_from_tpr(u, tpr_file, gmx_path):
    print(f"\n[+] Synchronizing masses from {tpr_file} to ensure 0% error...")
    try:
        u_tpr = mda.Universe(tpr_file)
        if len(u_tpr.atoms) == len(u.atoms):
            u.atoms.masses = u_tpr.atoms.masses
            print("[✔] Method 1: Loaded exact masses from TPR via MDAnalysis!")
            return
    except Exception: pass

    print(f"[i] MDAnalysis failed. Parsing raw GROMACS topology via `gmx dump`...")
    try:
        cmd = f"{gmx_path} dump -s {tpr_file}"
        result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            moltypes = {}
            molblocks = []
            current_moltype = None
            current_mb_moltype = None
            current_mb_nmol = None

            re_moltype_def = re.compile(r'moltype\s*[\(\[]\s*(\d+)\s*[\)\]]', re.IGNORECASE)
            re_mass = re.compile(r'm=\s*([0-9.eE+-]+)')
            re_molblock_def = re.compile(r'molblock\s*[\(\[]\s*(\d+)\s*[\)\]]', re.IGNORECASE)
            re_mb_type = re.compile(r'(?:molb_type|moltype|type)\s*=\s*(\d+)', re.IGNORECASE)
            re_mb_nmol = re.compile(r'(?:nmol|\#molecules)\s*=\s*(\d+)', re.IGNORECASE)

            for line in result.stdout.split('\n'):
                line = line.strip()
                match_mt = re_moltype_def.search(line)
                if match_mt:
                    current_moltype = int(match_mt.group(1))
                    if current_moltype not in moltypes: moltypes[current_moltype] = []
                    continue

                if current_moltype is not None and 'atom[' in line and 'm=' in line:
                    match_mass = re_mass.search(line)
                    if match_mass: moltypes[current_moltype].append(float(match_mass.group(1)))
                    continue

                match_mb = re_molblock_def.search(line)
                if match_mb:
                    current_moltype = None 
                    current_mb_moltype = None
                    current_mb_nmol = None
                    continue

                if current_moltype is None: 
                    match_type = re_mb_type.search(line)
                    if match_type: current_mb_moltype = int(match_type.group(1))
                    match_nmol = re_mb_nmol.search(line)
                    if match_nmol: current_mb_nmol = int(match_nmol.group(1))

                    if current_mb_moltype is not None and current_mb_nmol is not None:
                        molblocks.append((current_mb_moltype, current_mb_nmol))
                        current_mb_moltype = None
                        current_mb_nmol = None

            exact_masses = []
            for mb_type, mb_nmol in molblocks:
                if mb_type in moltypes: exact_masses.extend(moltypes[mb_type] * mb_nmol)

            if len(exact_masses) == len(u.atoms):
                u.atoms.masses = exact_masses
                print("[✔] Method 2: Successfully parsed and unrolled exact masses from `gmx dump`! (100% accurate)")
                return
    except Exception as e: pass

    print("[!] GMX dump parsing failed. Activating Smart Fallback...")
    is_martini_3 = any(atom.name.upper().startswith('T') for atom in u.atoms)
    if is_martini_3:
        for atom in u.atoms:
            name = atom.name.upper()
            if name.startswith('T'): atom.mass = 36.0
            elif name.startswith('S'): atom.mass = 54.0
            else: atom.mass = 72.0
    else:
        for atom in u.atoms:
            name = atom.name.upper()
            if name.startswith('S') or name.startswith('R'): atom.mass = 45.0
            else: atom.mass = 72.0
    print("[✔] Fallback masses assigned successfully!")

class OrientationalOrderAnalyzer:
    def __init__(self, pdb_file):
        self.pdb_file = pdb_file
        self.u = mda.Universe(self.pdb_file)

    def calculate_p2(self, atom_name='BB'):
        res_names_unique = list(dict.fromkeys(self.u.residues.resnames))
        if len(res_names_unique) >= 2:
            RESIDUE_N = res_names_unique[0]
            RESIDUE_C = res_names_unique[1]
        else:
            RESIDUE_N = res_names_unique[0]
            RESIDUE_C = res_names_unique[0]
        
        res_N_group = self.u.select_atoms(f"resname {RESIDUE_N}").residues
        res_C_group = self.u.select_atoms(f"resname {RESIDUE_C}").residues
        N_mol_p2 = len(res_N_group)
        
        if N_mol_p2 == 0 or N_mol_p2 != len(res_C_group):
            raise ValueError("The number of N-term and C-term residues does not match.")

        all_mu_vectors = []
        for ts_p2 in self.u.trajectory:
            for i in range(N_mol_p2):
                atom_N = res_N_group[i].atoms.select_atoms(f"name {atom_name}")
                atom_C = res_C_group[i].atoms.select_atoms(f"name {atom_name}")
                if len(atom_N) >= 1 and len(atom_C) >= 1:
                    vec_mu = atom_C.positions[0] - atom_N.positions[0]
                    norm = np.linalg.norm(vec_mu)
                    if norm > 1e-6:
                        all_mu_vectors.append(vec_mu / norm)
                        
        mu_vectors_array = np.array(all_mu_vectors)
        N_total = len(mu_vectors_array)
        
        if N_total == 0: return None, None, 0.0, 0, RESIDUE_N, RESIDUE_C
            
        Q_sum = np.zeros((3, 3))
        I = np.identity(3)
        for mu in mu_vectors_array:
            mu_muT = np.outer(mu, mu)
            Q_sum += 0.5 * (3 * mu_muT - I)
            
        Q_matrix = Q_sum / N_total
        eigenvalues = np.linalg.eigvalsh(Q_matrix)
        P2_val = np.max(eigenvalues)

        return Q_matrix, eigenvalues, P2_val, N_total, RESIDUE_N, RESIDUE_C

class ShapeAnisotropyAnalyzer:
    def __init__(self, pdb_file):
        self.pdb_file = pdb_file
        self.u = mda.Universe(self.pdb_file)

    def calculate_k2(self):
        atoms = self.u.atoms
        if len(atoms) == 0: return None, None, 0.0
        com = atoms.center_of_geometry()
        positions = atoms.positions - com
        N = len(atoms)
        S = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                S[i, j] = np.sum(positions[:, i] * positions[:, j]) / N
        eigenvalues = np.linalg.eigvalsh(S)
        l1, l2, l3 = eigenvalues[0], eigenvalues[1], eigenvalues[2]
        denominator = (l1 + l2 + l3)**2
        if denominator < 1e-8: k2 = 0.0
        else: k2 = 1.0 - 3.0 * ((l1*l2 + l2*l3 + l3*l1) / denominator)
        return S, eigenvalues, k2

class PDFAnalyzer:
    def __init__(self, universe, cutoff_space, n_pep):
        self.u = universe
        self.cutoff_space = cutoff_space
        self.n_pep = n_pep
        self.num_frames_analyzed = 0
        self.num_mols_a_for_pdf = 0
        self.is_same_group = False

    def interactive_group_selection(self):
        options = {
            "1": ("Whole Protein (All)", "protein"),
            "2": ("Main Chain (All BB)", "name BB and protein"),
            "3": ("Side Chain (All SC)", "not name BB and protein"), 
            "4": ("Water", "name W SW TW SOL HOH")  
        }
        
        protein_atoms = self.u.select_atoms("protein")
        protein_res = protein_atoms.residues
        num_mols = len(protein_res) // self.n_pep
        
        unique_peptides = {}
        for i in range(num_mols):
            start_idx = i * self.n_pep
            mol_res = protein_res[start_idx : start_idx + self.n_pep]
            seq = tuple(mol_res.resnames)
            if seq not in unique_peptides:
                unique_peptides[seq] = []
            unique_peptides[seq].append(start_idx)
            
        idx = 5
        for seq, start_indices in unique_peptides.items():
            seq_str = "-".join(seq)
            
            for pos_idx, resname in enumerate(seq):
                pos = pos_idx + 1
                sample_start_idx = start_indices[0]
                sample_res = protein_res[sample_start_idx + pos_idx]
                atom_names = list(dict.fromkeys(sample_res.atoms.names))
                
                for atom_name in atom_names:
                    pos_resindices = [start + pos_idx for start in start_indices]
                    pos_residx_str = " ".join(map(str, pos_resindices))
                    
                    options[str(idx)] = (
                        f"Atom {atom_name} of Residue {resname} (Position {pos} of {seq_str})", 
                        f"resindex {pos_residx_str} and name {atom_name}"
                    )
                    idx += 1

        print("\n--- SELECT INTERACTION GROUPS FOR ANALYSIS ---")
        for key, (desc, sel) in options.items(): 
            print(f"[{key}] {desc}")
            
        def process_input(user_input):
            parts = user_input.strip().split()
            if not parts: return None, None
            if all(p in options for p in parts):
                if len(parts) == 1: return options[parts[0]][0], options[parts[0]][1]
                else: return "Combined", " or ".join([f"({options[p][1]})" for p in parts])
            else: return "Custom", user_input.strip()

        while True:
            choice_a = input("Select group A (Enter numbers, CAN TYPE MULTIPLE NUMBERS e.g., '7 8 9') or custom command: ")
            desc_a, sel_a = process_input(choice_a)
            if desc_a:
                sel_a_desc, sel_a_str = desc_a, sel_a
                break
            print("Invalid selection. Please try again.")

        while True:
            choice_b = input("Select group B (Enter numbers, CAN TYPE MULTIPLE NUMBERS e.g., '7 8 9') or custom command: ")
            desc_b, sel_b = process_input(choice_b)
            if desc_b:
                sel_b_desc, sel_b_str = desc_b, sel_b
                break
            print("Invalid selection. Please try again.")
            
        return sel_a_str, sel_b_str, sel_a_desc, sel_b_desc
        
    def calculate_metric(self, sel_a_str, sel_b_str, mode='contact', b=0.0, e=-1.0, dt=0.0):
        group_a = self.u.select_atoms(sel_a_str)
        group_b = self.u.select_atoms(sel_b_str)
        
        if len(group_a) == 0 or len(group_b) == 0:
            print("[-] Error: Atom selection does not exist in this structure!")
            return None, None
            
        num_mols = len(self.u.select_atoms("protein").residues) // self.n_pep
        if num_mols == 0: num_mols = 1
        
        protein_resnames = np.unique(self.u.select_atoms("protein").resnames)
        
        is_prot_a = np.isin(group_a.resnames, protein_resnames)
        mol_ids_a = np.where(is_prot_a, group_a.resindices // self.n_pep, group_a.resindices + 1000000)
        
        is_prot_b = np.isin(group_b.resnames, protein_resnames)
        mol_ids_b = np.where(is_prot_b, group_b.resindices // self.n_pep, group_b.resindices + 1000000)
            
        times = []
        metric_values = []

        print(f"\n[+] Scanning trajectory to calculate strictly INTER-MOLECULAR {'Contact Number' if mode == 'contact' else 'Distance to Centroids'}...")
        self.u.trajectory.rewind() 
        
        mols_a_atoms = []
        mol_ids_a_unique = []
        for mol_id in np.unique(mol_ids_a):
            mol_mask = mol_ids_a == mol_id
            mols_a_atoms.append(group_a[mol_mask])
            mol_ids_a_unique.append(mol_id)
            
        mols_b_atoms = []
        mol_ids_b_unique = []
        for mol_id in np.unique(mol_ids_b):
            mol_mask = mol_ids_b == mol_id
            mols_b_atoms.append(group_b[mol_mask])
            mol_ids_b_unique.append(mol_id)
            
        mol_ids_a_arr = np.array(mol_ids_a_unique)
        mol_ids_b_arr = np.array(mol_ids_b_unique)

        self.num_mols_a_for_pdf = len(mol_ids_a_unique)
        self.is_same_group = (sel_a_str == sel_b_str)
        self.num_frames_analyzed = 0

        next_time = b
        for ts in self.u.trajectory:
            if ts is None: continue 
            if ts.time < b - 0.001: continue
            if e >= 0 and ts.time > e + 0.001: break
            if dt > 0 and ts.time < next_time - 0.001: continue

            times.append(ts.time)
            self.num_frames_analyzed += 1
            box_dims = self.u.dimensions[:3]
            
            if mode == 'contact':
                cutoff_A = self.cutoff_space * 10.0
                pairs = capped_distance(group_a.positions, group_b.positions, max_cutoff=cutoff_A, box=self.u.dimensions, return_distances=False)
                if len(pairs) > 0:
                    mol_a_pairs = mol_ids_a[pairs[:, 0]]
                    mol_b_pairs = mol_ids_b[pairs[:, 1]]
                    
                    valid_mask = mol_a_pairs != mol_b_pairs
                    total_contacts = np.sum(valid_mask)
                    
                    if self.is_same_group:
                        total_contacts = total_contacts // 2
                else: 
                    total_contacts = 0
                    
                if len(group_a) > 0:
                    metric_values.append(total_contacts / len(group_a))
                else:
                    metric_values.append(0.0)
                
            elif mode == 'distance':
                pos_a_centroids = np.array([m.center_of_geometry() for m in mols_a_atoms]) % box_dims
                pos_b_centroids = np.array([m.center_of_geometry() for m in mols_b_atoms]) % box_dims

                search_radius_A = 60.0
                pairs, dists = capped_distance(pos_a_centroids, pos_b_centroids, max_cutoff=search_radius_A, box=self.u.dimensions, return_distances=True)

                if len(pairs) > 0:
                    mol_a_pairs = mol_ids_a_arr[pairs[:, 0]]
                    mol_b_pairs = mol_ids_b_arr[pairs[:, 1]]

                    valid_mask = mol_a_pairs != mol_b_pairs

                    if self.is_same_group:
                        unique_mask = pairs[:, 0] < pairs[:, 1]
                        valid_mask = valid_mask & unique_mask

                    dist_nm = dists / 10.0  
                    range_mask = (dist_nm >= 0.4) & (dist_nm <= 6.0)
                    valid_mask = valid_mask & range_mask

                    valid_dists = dist_nm[valid_mask]
                    metric_values.extend(valid_dists)

            if dt > 0: next_time += dt

        return times, np.array(metric_values)

    def generate_pdf(self, metric_data, pdf_times, output_file, title_desc, mode='contact', x_range_val=None, bw=0.05):
        from scipy.stats import gaussian_kde
        import matplotlib.pyplot as plt

        if len(metric_data) == 0: return
        metric_data = metric_data[metric_data > 0]
        if len(metric_data) == 0:
            print("[-] No valid intermolecular data points found.")
            return

        print(f"\n[+] Calculating KDE (Probability per Bin) on {len(metric_data)} pairs with Bandwidth = {bw}...")
        
        if len(metric_data) > 100000:
            kde_data = np.random.choice(metric_data, 100000, replace=False)
        else:
            kde_data = metric_data
            
        if np.std(kde_data) == 0: kde_data = kde_data + np.random.normal(0, 1e-5, len(kde_data))
            
        kde = gaussian_kde(kde_data, bw_method=bw)
        x_label = "Distance (nm)" if mode == 'distance' else "Contact Number"
        
        if x_range_val is not None:
            x_min, x_max = x_range_val[0], x_range_val[1]
        else:
            if mode == 'contact':
                x_min, x_max = np.floor(metric_data.min()) - 0.5, np.ceil(metric_data.max()) + 0.5
            else:
                x_min, x_max = 0.4, 2.0
            
        x_axis = np.linspace(x_min, x_max, 1000)
        smooth_pdf_values = kde(x_axis)

        if mode == 'distance':
            bin_width = 0.05
            smooth_pdf_values = smooth_pdf_values * bin_width

        with open(output_file, 'w') as f:
            f.write(f"# {mode.capitalize()} & PDF Analysis - {title_desc}\n")
            f.write(f"# Column 1: {x_label}\n")
            f.write(f"# Column 2: Probability per Bin (Bin Width = 0.05 nm)\n")
            f.write(f"@    title \"PDF of {mode.capitalize()}\"\n")
            f.write(f"@    xaxis  label \"{x_label}\"\n")
            f.write(f"@    yaxis  label \"PDF\"\n")
            f.write(f"@TYPE xy\n")
            for x, y in zip(x_axis, smooth_pdf_values):
                f.write(f"{x:12.5f} {y:12.6f}\n")
        print(f"[✔] Exported XVG (X, Y) file for plotting to: {output_file}")
        
        while True:
            ans = input(f"\nDo you want to plot the bell curve (PDF) for {mode} and save the image? (yes/no): ").lower()
            if ans in ['yes', 'y']:
                plt.figure(figsize=(8, 6))
                plt.plot(x_axis, smooth_pdf_values, color='red' if mode=='distance' else 'blue', linewidth=2.5, label=f'PDF (BW={bw})')
                plt.title(f'PDF of {title_desc}')
                plt.xlabel(x_label)
                plt.ylabel('PDF')
                
                plt.xlim(x_min, x_max)
                plt.grid(axis='both', linestyle='--', alpha=0.6)
                plt.legend()
                
                img_file = output_file.replace('.xvg', '.png').replace('.txt', '.png')
                if not img_file.endswith('.png'): img_file += '.png'
                plt.savefig(img_file, dpi=300, bbox_inches='tight')
                print(f"[✔] Saved plot image to: {img_file}")
                plt.show()
                break
            elif ans in ['no', 'n']: break
            else: print("Please type 'yes' or 'no'.")

class FESAnalyzer:
    def __init__(self, universe, cutoff_space, n_pep):
        self.u = universe
        self.cutoff_space = cutoff_space
        self.n_pep = n_pep

    def calculate_fes_trajectory(self, sel_a_str, sel_b_str, xtc_file, gro_file, b=0.0, e=-1.0, dt=0.0, n_threads=4):
        group_a = self.u.select_atoms(sel_a_str)
        group_b = self.u.select_atoms(sel_b_str)
        
        if len(group_a) == 0 or len(group_b) == 0:
            print("[-] FES Error: Atom selection does not exist in the structure!")
            return None, None

        print(f"\n[+] Scanning trajectory to identify target frames (Multi-Processing Setup)...")
        self.u.trajectory.rewind()
        
        target_frames = []
        next_time = b
        
        for ts in self.u.trajectory:
            if ts is None: continue
            if ts.time < b - 0.001: continue
            if e >= 0 and ts.time > e + 0.001: break
            if dt > 0 and ts.time < next_time - 0.001: continue

            target_frames.append(ts.frame)
            if dt > 0: next_time += dt

        if not target_frames:
            print("[-] No valid frames found matching your time range and dt.")
            return None, None

        print(f"[i] Found {len(target_frames)} frames to process. Launching {n_threads} parallel processes...")

        chunks = np.array_split(target_frames, n_threads)
        tasks = []
        for chunk in chunks:
            if len(chunk) > 0:
                tasks.append((gro_file, xtc_file, sel_a_str, sel_b_str, list(chunk), self.n_pep))

        dist_list = []
        angle_list = []

        with multiprocessing.Pool(processes=n_threads) as pool:
            results = pool.map(_fes_worker_task, tasks)

        for d_res, a_res in results:
            dist_list.extend(d_res)
            angle_list.extend(a_res)

        return np.array(dist_list), np.array(angle_list)

    def generate_fes(self, d_data, angle_data, output_file, title_desc, T=300):
        import matplotlib.pyplot as plt
        import numpy as np

        if len(d_data) < 10:
            print("[-] Too few data points (<10) to construct Free Energy Surface.")
            return

        is_pipi = True if np.max(angle_data) <= 90.5 else False
        min_d, max_d = 0.3, 1.2
        max_angle = 90.0 if is_pipi else 180.0

        print(f"[+] Computing thermodynamic PMF (Potential of Mean Force) for {len(d_data)} pairs...")

        bins_d = 60
        bins_a = 60
        H, d_edges, a_edges = np.histogram2d(d_data, angle_data, 
                                             bins=[bins_d, bins_a], 
                                             range=[[min_d, max_d], [0, max_angle]])
        
        H = np.where(H == 0, 1e-10, H)

        idx_ref = np.where(d_edges >= 1.0)[0][:-1]
        if len(idx_ref) > 0:
            H_ref = np.mean(H[idx_ref, :])
        else:
            H_ref = 1.0
        H_ref = max(H_ref, 1e-5)

        R = 1.987e-3
        F = -R * T * np.log(H / H_ref)

        d_centers = (d_edges[:-1] + d_edges[1:]) / 2
        a_centers = (a_edges[:-1] + a_edges[1:]) / 2
        D_grid, A_grid = np.meshgrid(d_centers, a_centers, indexing='ij')

        with open(output_file, 'w') as f:
            f.write(f"# Free Energy Surface (PMF) - {title_desc}\n")
            f.write(f"# Reference: Bulk Reference (d>=1.0 nm) = 0 kcal/mol\n")
            f.write(f"# Column 1: Distance (nm)\n")
            f.write(f"# Column 2: Angle (degree)\n")
            f.write(f"# Column 3: Free Energy (kcal/mol)\n")
            f.write(f"@    title \"Free Energy Surface\"\n")
            f.write(f"@    xaxis  label \"Distance (nm)\"\n")
            f.write(f"@    yaxis  label \"Angle (degree)\"\n")
            f.write(f"@TYPE xyz\n")
            for i in range(D_grid.shape[0]):
                for j in range(D_grid.shape[1]):
                    f.write(f"{D_grid[i, j]:12.5f} {A_grid[i, j]:12.5f} {F[i, j]:12.6f}\n")
                f.write("\n")
                
        print(f"[✔] Exported standard FES matrix to file: {output_file}")

        while True:
            ans = input("\nDo you want to plot and save the Contourf (FES) map? (yes/no): ").lower()
            if ans in ['yes', 'y']:
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = ["Arial"]
                fig, ax = plt.subplots(figsize=(8, 6))
                
                vmin_val = -5.0
                vmax_val = 1.5
                F_plot = np.clip(F, vmin_val, vmax_val)

                contour = ax.contourf(D_grid, A_grid, F_plot, levels=60, cmap='jet_r', 
                                      vmin=vmin_val, vmax=vmax_val, extend='both')
                
                cbar = plt.colorbar(contour, ax=ax)
                cbar.set_label('Free Energy (kcal/mol)', fontsize=14, fontweight='bold', labelpad=10)
                cbar.ax.tick_params(labelsize=12)

                ax.set_xlabel('Distance (nm)', fontsize=14, fontweight='bold')
                ax.set_ylabel('Angle (degree)', fontsize=14, fontweight='bold')
                ax.set_title(f'Free Energy Landscape: {title_desc}', fontsize=16, pad=15)
                ax.set_xlim(min_d, max_d) 
                ax.tick_params(axis='both', which='major', labelsize=12, width=1.5, length=5)
                for spine in ax.spines.values(): spine.set_linewidth(1.5)

                if is_pipi:
                    ax.text(0.45, 10, 'Parallel', color='white', weight='bold', fontsize=12, ha='center')
                    ax.text(0.60, 75, 'T-shaped', color='white', weight='bold', fontsize=12, ha='center')

                plt.tight_layout()
                img_file = output_file.replace('.xvg', '.png')
                plt.savefig(img_file, dpi=300)
                print(f"[✔] Saved standard FES image: {img_file}")
                plt.show()
                break
            elif ans in ['no', 'n']:
                break
            else:
                print("Please enter 'yes' or 'no'.")
