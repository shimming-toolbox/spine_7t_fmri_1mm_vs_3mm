#!/usr/bin/env python
# coding: utf-8

# Generate all publication figures from pre-computed results.
# Run after firstlevel_workflow, secondlevel_workflow, and compare_workflow have completed.

import re, json, sys, os, glob, argparse
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy import ndimage

path_code = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(path_code, "config", "config_spine_7t_fmri.json")) as f:
    config = json.load(f)

parser = argparse.ArgumentParser()
parser.add_argument("--ids", nargs='+', default=[""])
parser.add_argument("--redo", default="False")
parser.add_argument("--path-data", required=True)
args = parser.parse_args()

IDs = args.ids
redo = args.redo.lower() == "true"
path_data = os.path.abspath(args.path_data)

config["raw_dir"] = path_data
config["code_dir"] = path_code

participants_tsv = pd.read_csv(
    os.path.join(path_code, "config", "participants.tsv"),
    sep='\t', dtype={'participant_id': str}
)
if IDs == [""]:
    IDs = list(participants_tsv["participant_id"])

sys.path.append(os.path.join(path_code, "code"))
import postprocess
from preprocess import manual_label_filename
import figures as figures_module

figures = figures_module.Figures_main(config, IDs=IDs)

# Directories
first_level_dir  = os.path.join(config["raw_dir"], config["first_level"]["dir"])
second_level_dir = os.path.join(config["raw_dir"], config["second_level"]["dir"])
output_fig_second_level  = os.path.join(config["raw_dir"], config["figures_dir"]["main_dir"], "second_level")
output_fig_first_level   = os.path.join(config["raw_dir"], config["figures_dir"]["main_dir"], "first_level")
output_fig_preprocessing = os.path.join(config["raw_dir"], config["figures_dir"]["main_dir"], "preprocessing")
output_fig = output_fig_second_level  # kept for GLM/ICC figures
os.makedirs(output_fig_second_level, exist_ok=True)
os.makedirs(output_fig_first_level, exist_ok=True)
os.makedirs(output_fig_preprocessing, exist_ok=True)

print("=== figures_workflow Start ===", flush=True)
print(f"Participants: {IDs}", flush=True)
print("===================================", flush=True)

# ------------------------------------------------------------------
# 1. EPI comparison figure
# ------------------------------------------------------------------
print("", flush=True)
print("=== EPI comparison figure ===", flush=True)
try:
    epi_fig = postprocess.EpiComparison(config, IDs, redo)
    epi_fig.create_figure()
except Exception as e:
    print(f"WARNING: EPI comparison figure skipped: {e}", flush=True)

# ------------------------------------------------------------------
# 2 a. First-level maps (shimSlice3mm vs. shimSlice1mm+smooth3mm per participant)
# ------------------------------------------------------------------
print("", flush=True)
print("=== First-level maps (shimSlice3mm vs. shimSlice1mm+smooth3mm) ===", flush=True)
fig_dir_first = os.path.join(config["raw_dir"], config["figures_dir"]["main_dir"], "first_level")
os.makedirs(fig_dir_first, exist_ok=True)
common_mask_fname = os.path.join(path_code, "template",config["PAM50_cord_2ndlevel"])

# Compare native 3mm vs. 1mm(smooth3mm) for a single shim condition (shimSlice), rather
# than shimBase vs shimSlice at 3mm: shimBase MOTOR 1mm data only exists for sub-099, so
# it can't support a consistent group comparison, while shimSlice has 3mm and 1mm
# (smooth3mm) GLM results for every subject -- and 3mm vs 1mm is this project's main axis.
first_level_acqs = ["shimSlice+3mm", "shimSlice+1mm+sms2+smooth3mm"]

i_fnames_by_runs = []
used_ids = []
for ID in IDs:
    i_fnames_runs = []
    for task_name in config["design_exp"]["task_names"]:
        for acq_name in first_level_acqs:
            tag = "task-" + task_name + "_acq-" + acq_name
            # Glob the GLM result directly (rather than checking for a matching raw BOLD
            # file first): derived acquisitions like +smooth3mm have no raw BOLD of their
            # own. Sorted so that, when a subject has multiple runs (e.g. sub-099), only
            # the first (run-01) is used -- every subject then contributes the same 2 columns.
            matches = sorted(glob.glob(os.path.join(
                first_level_dir.format("glm", ID), tag,
                f"*{tag}*trial_RH-rest*z_inTemplate.nii.gz"
            )))
            if matches:
                i_fnames_runs.append(matches[0])
    if i_fnames_runs:
        i_fnames_by_runs.append(i_fnames_runs)
        used_ids.append(ID)

try:
    figures.plot_first_level_maps(
        i_fnames=i_fnames_by_runs,
        output_fname=os.path.join(fig_dir_first, f"first_level_task_by_runs_comp2_n{len(i_fnames_by_runs)}.png"),
        background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
        mask_fname=common_mask_fname,
        titles=["3mm", "1mm z-smooth"],
        stat_min=1.6, stat_max=4,
        task_name=tag,
        participant_ids=used_ids,
        n_cols=4,
        verbose=True,
        redo=redo)
except Exception as e:
    print(f"WARNING: First-level maps skipped: {e}", flush=True)

# ------------------------------------------------------------------
# 2 b. First-level maps (shimSlice3mm vs. shimSlice1mm vs. shimSlice1mm+smooth3mm per participant)
# ------------------------------------------------------------------
# Compare native 3mm vs. native 1mm vs 1mm(smooth3mm)

print("", flush=True)
print("=== First-level maps (shimSlice3mm vs. shimSlice1mm vs. shimSlice1mm+smooth3mm) ===", flush=True)
first_level_acqs = ["shimSlice+3mm", "shimSlice+1mm+sms2", "shimSlice+1mm+sms2+smooth3mm"]

i_fnames_by_runs = []
used_ids = []
for ID in IDs:
    i_fnames_runs = []
    for task_name in config["design_exp"]["task_names"]:
        for acq_name in first_level_acqs:
            tag = "task-" + task_name + "_acq-" + acq_name
            # Glob the GLM result directly (rather than checking for a matching raw BOLD
            # file first): derived acquisitions like +smooth3mm have no raw BOLD of their
            # own. Sorted so that, when a subject has multiple runs (e.g. sub-099), only
            # the first (run-01) is used -- every subject then contributes the same 2 columns.
            matches = sorted(glob.glob(os.path.join(
                first_level_dir.format("glm", ID), tag,
                f"*{tag}*trial_RH-rest*z_inTemplate.nii.gz"
            )))
            if matches:
                i_fnames_runs.append(matches[0])
    if i_fnames_runs:
        i_fnames_by_runs.append(i_fnames_runs)
        used_ids.append(ID)

try:
    figures.plot_first_level_maps(
        i_fnames=i_fnames_by_runs,
        output_fname=os.path.join(fig_dir_first, f"first_level_task_by_runs_comp3_n{len(i_fnames_by_runs)}.png"),
        background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
        mask_fname=common_mask_fname,
        titles=["3mm", "1mm", "1mm z-smooth"],
        stat_min=1.6, stat_max=4,
        task_name=tag,
        participant_ids=used_ids,
        n_cols=4,
        verbose=True,
        redo=redo)
except Exception as e:
    print(f"WARNING: First-level maps skipped: {e}", flush=True)


# ------------------------------------------------------------------
# 3. tSNR / sSNR 4-condition plots  →  see section 7g (generated after metrics)
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# 4. tSNR group maps (native 3mm vs avg3mm)
# ------------------------------------------------------------------
print("", flush=True)
print("=== tSNR group maps ===", flush=True)
avg_acq_names = {k: v for k, v in config.get("derived_acq", {}).items() if "n_slices_avg" in v}
try:
    for shim_label in ["shimBase", "shimSlice"]:
        acq_3mm    = next((a for a in config["design_exp"]["acq_names"] if shim_label in a and "3mm" in a), None)
        acq_avg3mm = next((a for a in avg_acq_names if shim_label in a), None)
        if acq_3mm is None or acq_avg3mm is None:
            print(f"INFO: Could not find 3mm or avg3mm acq for {shim_label}, skipping.", flush=True)
            continue
        f_3mm    = glob.glob(os.path.join(second_level_dir.format("snr"), f"tsnr_n*_{acq_3mm}_avg_in_PAM50.nii.gz"))
        f_avg3mm = glob.glob(os.path.join(second_level_dir.format("snr"), f"tsnr_n*_{acq_avg3mm}_avg_in_PAM50.nii.gz"))
        if not f_3mm or not f_avg3mm:
            print(f"INFO: Missing tSNR avg map for {shim_label}, skipping.", flush=True)
            continue
        figures.plot_fmri_maps(
            i_fnames=[f_3mm[0], f_avg3mm[0]],
            # preprocessing/data-quality comparison (native vs derived-resolution tSNR),
            # not a second-level statistical result -- see #82.
            output_fname=os.path.join(output_fig_preprocessing, f"n{len(IDs)}_tsnr_{shim_label}_3mm_vs_avg3mm_map.png"),
            stat_min=5, stat_max=18, cmap='turbo', cbar_label='tSNR',
            titles=[f"{shim_label} 3mm", f"{shim_label} avg3mm"],
            background_fname=os.path.join(path_code, "template", config["PAM50_t2"]), redo=redo)
except Exception as e:
    print(f"WARNING: tSNR group maps failed: {e}", flush=True)

# Short display labels for group-map titles, derived from whichever acquisitions
# actually had data at a given step (rather than a hardcoded ["shimBase", "shimSlice"]
# default, which mislabels the map whenever e.g. both maps come from shimSlice).
ACQ_DISPLAY_NAMES = {
    "shimBase+3mm": "shimBase\n3mm", "shimSlice+3mm": "shimSlice\n3mm",
    "shimBase+1mm+sms2": "shimBase\n1mm", "shimSlice+1mm+sms2": "shimSlice\n1mm",
}

# ------------------------------------------------------------------
# 5. GLM group maps + bar + dist + combined
# ------------------------------------------------------------------
print("", flush=True)
print("=== GLM group maps ===", flush=True)
try:
    glm_plot = {}; glm_axial_plot = {};glm_axial_mip_plot={}; bar_plot = {}; dist_plot = {}
    for cluster_corr in [0.01,0.05]:
        glm_plot[cluster_corr] = {}; glm_axial_plot[cluster_corr] = {};glm_axial_mip_plot[cluster_corr] = {}
        bar_plot[cluster_corr] = {}; dist_plot[cluster_corr] = {}
        z_slices = [314, 263, 256, 236, 128]
        for vox_thr in [0.05]:
            i_fnames_glm = []
            acq_names_glm = []
            metrics_csvs = []
            values_csvs  = []
            # Glob for whichever perm* directory was actually computed (e.g. perm1000 or
            # perm10000) rather than hardcoding the permutation count: a mismatch here
            # silently emptied i_fnames_glm below (caught by "if not i_fnames_glm: ...
            # skipping"), which is why this map went missing without any visible error.
            glm_dir_cands = glob.glob(os.path.join(
                second_level_dir.format("glm"),
                f"cluster_p{cluster_corr}_vox{vox_thr}_perm*"
            ))
            glm_dir = glm_dir_cands[0] if glm_dir_cands else None
            if glm_dir is not None:
                for acq_name in ["shimSlice+3mm","shimSlice+1mm+sms2","shimSlice+1mm+sms2+smooth3mm"]:
                    tag = "task-motor_acq-" + acq_name
                    nii_cands = glob.glob(os.path.join(glm_dir, tag, f"*_{tag}_t_clustercorrected.nii.gz"))
                    if not nii_cands:
                        continue
                    nii_path = nii_cands[0]
                    i_fnames_glm.append(nii_path)
                    acq_names_glm.append(acq_name)
                    base = nii_path.split(".nii.gz")[0]
                    metrics_csvs.append(base + "_metrics.csv")
                    values_csvs.append(base + "_values.csv")

            if not i_fnames_glm:
                print(f"INFO: No GLM maps for cluster={cluster_corr} vox={vox_thr}, skipping.", flush=True)
                continue

            titles_glm = ["3mm\n", "1mm\n", "1mm\nz-smooth"]  # hardcoded for now, since only shimSlice is used in the GLM

            glm_plot[cluster_corr][vox_thr] = figures.plot_fmri_maps(
                i_fnames=i_fnames_glm,
                output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_{cluster_corr}_vox{vox_thr}_avg_map.png"),
                stat_min=1.6, stat_max=6, cbar_label='t-value',
                titles=titles_glm,
                background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
                underlay_fname=os.path.join(path_code, "template", config["PAM50_gm"]), redo=redo)

            glm_axial_plot[cluster_corr][vox_thr] = figures.plot_fmri_maps_axial(
                i_fnames=[i_fnames_glm[0], i_fnames_glm[2]],
                output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_axial_{cluster_corr}_vox{vox_thr}_avg_map.png"),
                stat_min=1.6, stat_max=6, cbar_label='t-value',
                titles=titles_glm,
                background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
                underlay_fname=os.path.join(path_code, "template", config["PAM50_gm"]),
                z_slices=z_slices, n_slices=len(z_slices), redo=redo)

            glm_axial_mip_plot[cluster_corr][vox_thr] =figures.plot_fmri_maps_axial(
                i_fnames=i_fnames_glm,
                output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_axial_mip_{cluster_corr}_vox{vox_thr}_avg_map.png"),
                stat_min=1.6, stat_max=6, cbar_label='t-value',
                titles=titles_glm,
                background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
                underlay_fname=os.path.join(path_code, "template", config["PAM50_gm"]),
                mip=True, redo=redo)

            if metrics_csvs:
                bar_plot[cluster_corr][vox_thr] = figures.bar_plot(
                    csv_files=metrics_csvs, figsize=(2, 2.7),
                    maps_name = titles_glm,
                    colors=["#ADA8A8","#F098A4","#ED263F"],
                    output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_cluster{cluster_corr}_vox{vox_thr}_nb_vox.png"),
                    redo=redo)

            if len(values_csvs) >= 2:
                dist_plot[cluster_corr][vox_thr] = figures.plot_dist(
                    csv_files=[values_csvs[2],values_csvs[1], values_csvs[0]],
                    maps_name=["1mm \nz-smooth","1mm", "3mm"],
                    colors=["#ED263F","#E5ACB3", "#ADA8A8"], figsize=(2, 2.7),
                    output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_cluster{cluster_corr}_vox{vox_thr}_distr.png"),
                    redo=redo)

            if vox_thr in glm_plot.get(cluster_corr, {}):
                figures.combine_plots(
                    output_fname=os.path.join(output_fig, f"n{len(IDs)}_combined_task_cluster_{cluster_corr}_vox_{vox_thr}_plots.png"),
                    map_files=[glm_plot[cluster_corr][vox_thr]],
                    axial_files=[glm_axial_mip_plot[cluster_corr][vox_thr]],
                    graph_files=[
                        bar_plot[cluster_corr].get(vox_thr),
                        dist_plot.get(cluster_corr, {}).get(vox_thr)
                    ],
                    label_idx=True, figsize=(5, 3.8), redo=redo)
except Exception as e:
    print(f"WARNING: GLM group maps failed: {e}", flush=True)

# ------------------------------------------------------------------
# 5b. GLM uncorrected maps (for exploratory display with small N)
# ------------------------------------------------------------------
print("", flush=True)
print("=== GLM uncorrected group maps ===", flush=True)
try:
    # One-sided uncorrected p=0.01 for the actual second-level one-sample t-test
    # (intercept-only design, df = n_subjects - 1). Computed from len(IDs) rather than
    # hardcoded so it stays correct if the cohort size changes.
    P_UNC = 0.01
    T_THRESH_UNC = stats.t.ppf(1 - P_UNC, df=len(IDs) - 1)
    # Glob for whichever vox*_perm* directory actually exists, rather than assuming a
    # specific vox threshold (0.05): the primary voxelwise threshold actually computed
    # (e.g. 0.005) doesn't necessarily match whatever was hardcoded here, and a mismatch
    # silently produced nothing -- same class of bug as the perm10000/perm1000 mismatch
    # fixed for the corrected group map above.
    raw_perm_dirs = glob.glob(os.path.join(second_level_dir.format("glm"), "vox*_perm*"))
    raw_perm_dir = raw_perm_dirs[0] if raw_perm_dirs else None
    vox_thr_unc_match = re.search(r"vox([\d.]+)_perm", os.path.basename(raw_perm_dir)) if raw_perm_dir else None
    vox_thr_unc = vox_thr_unc_match.group(1) if vox_thr_unc_match else None

    i_fnames_unc = []
    acq_names_unc = []
    if raw_perm_dir is not None:
        for acq_name in config["design_exp"]["acq_names"]:
            if acq_name == "shimSlice+1mm+sms2":
                acq_name = "shimSlice+1mm+sms2+smooth3mm" 

            tag_unc = "task-motor_acq-" + acq_name
            nii_cands_unc = glob.glob(os.path.join(raw_perm_dir, tag_unc, f"*_{tag_unc}_t.nii.gz"))
            
            if nii_cands_unc:
                i_fnames_unc.append(nii_cands_unc[0])
                acq_names_unc.append(acq_name)
   
    if i_fnames_unc:
        titles_unc = [ACQ_DISPLAY_NAMES.get(a, a) for a in acq_names_unc]
        z_slices_unc = [285, 263, 256, 235, 192]
        figures.plot_fmri_maps(
            i_fnames=i_fnames_unc,
            output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_uncorr_vox{vox_thr_unc}_avg_map.png"),
            stat_min=T_THRESH_UNC, stat_max=5, cbar_label='t-value (uncorr.)',
            titles=titles_unc,
            background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
            underlay_fname=os.path.join(path_code, "template", config["PAM50_gm"]), redo=redo)
        figures.plot_fmri_maps_axial(
            i_fnames=i_fnames_unc,
            output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_uncorr_axial_vox{vox_thr_unc}_avg_map.png"),
            stat_min=T_THRESH_UNC, stat_max=5, cbar_label='t-value (uncorr.)',
            titles=titles_unc,
            background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
            underlay_fname=os.path.join(path_code, "template", config["PAM50_gm"]),
            z_slices=z_slices_unc, n_slices=len(z_slices_unc), redo=redo)
        figures.plot_fmri_maps_axial(
            i_fnames=i_fnames_unc,
            output_fname=os.path.join(output_fig, f"n{len(IDs)}_glm_uncorr_axial_mip_vox{vox_thr_unc}_avg_map.png"),
            stat_min=T_THRESH_UNC, stat_max=5, cbar_label='t-value (uncorr.)',
            titles=titles_unc,
            background_fname=os.path.join(path_code, "template", config["PAM50_t2"]),
            underlay_fname=os.path.join(path_code, "template", config["PAM50_gm"]),
            mip=True, redo=redo)
    else:
        print("INFO: No uncorrected GLM maps found — skipping.", flush=True)
except Exception as e:
    print(f"WARNING: GLM uncorrected group maps failed: {e}", flush=True)

# ------------------------------------------------------------------
# 6. metrics extraction + comparison figures
# ------------------------------------------------------------------
print("", flush=True)
print("=== metrics extraction + comparison figures ===", flush=True)

from utils import compute_tsnr_map, compute_SNR

out_dir         = os.path.join(path_data, "derivatives", "processing", "figures", "metrics")
preprocessing_dir_compare = os.path.join(path_data, config["preprocess_dir"]["main_dir"])
os.makedirs(out_dir, exist_ok=True)

REGULAR_ACQS = config["design_exp"]["acq_names"]
SMOOTH_ACQS  = [k for k in config.get("derived_acq", {}) if "smooth3mm" in k]
AVG_ACQS     = [k for k in config.get("derived_acq", {}) if "avg3mm"    in k]
DERIVED_ACQS = SMOOTH_ACQS + AVG_ACQS
ALL_ACQS     = REGULAR_ACQS + DERIVED_ACQS

SHIM_TRIPLETS = [
    ("shimSlice+3mm", "shimSlice+1mm+sms2", "shimSlice+1mm+sms2+avg3mm", "shimSlice"),
]
# Same convention as SNRPLOT_4COND below: 3mm blueish, 1mm reddish (shimSlice shades).
COLORS_3  = ["#ADA8A8", "#F098A4", "#ED263F"]
XLABELS_3 = {
    "shimSlice+1mm+sms2":           "1mm\n(native)",
    "shimSlice+1mm+sms2+avg3mm": "1mm\n(avg3mm)",
    "shimSlice+3mm":                "3mm",
}
# One-sided p=0.01 threshold, same convention as T_THRESH_UNC for the group map (#87).
T_THRESHOLD = stats.t.ppf(1 - 0.01, df=len(IDs) - 1)
MI_BINS = 32
pam50_mask_path = os.path.join(path_code, "template", config["PAM50_cord"])
all_tasks = config["design_exp"]["task_names"]


def _get_tsnr_for_derived(ID, task, acq_name):
    tag = f"task-{task}_acq-{acq_name}"
    moco_candidates = sorted(glob.glob(os.path.join(
        preprocessing_dir_compare.format(ID), "func", tag,
        "sct_fmri_moco", f"sub-{ID}_{tag}*_bold_moco.nii.gz"
    )))
    if not moco_candidates:
        return None
    moco_file = max(moco_candidates, key=lambda f: nib.load(f).shape[3])
    cache_dir = os.path.join(out_dir, "tsnr_maps", f"sub-{ID}", tag)
    return compute_tsnr_map(moco_file, cache_dir, redo)


def _get_seg(ID, task, acq_name):
    tag = f"task-{task}_acq-{acq_name}"
    return os.path.join(
        preprocessing_dir_compare.format(ID), "func", tag,
        f"sub-{ID}_{tag}_bold_moco_mean_seg.nii.gz"
    )


def _get_moco_mean(ID, task, acq_name):
    tag = f"task-{task}_acq-{acq_name}"
    tag_dir = os.path.join(preprocessing_dir_compare.format(ID), "func", tag)
    cands = (glob.glob(os.path.join(tag_dir, "sct_fmri_moco", f"sub-{ID}_{tag}*_bold_moco_mean.nii.gz")) or
             glob.glob(os.path.join(tag_dir, f"sub-{ID}_{tag}*_bold_moco_mean.nii.gz")))
    return sorted(cands)[-1] if cands else None


def _get_moco(ID, task, acq_name):
    tag = f"task-{task}_acq-{acq_name}"
    tag_dir = os.path.join(preprocessing_dir_compare.format(ID), "func", tag)
    cands = (glob.glob(os.path.join(tag_dir, "sct_fmri_moco", f"sub-{ID}_{tag}*_bold_moco.nii.gz")) or
             glob.glob(os.path.join(tag_dir, f"sub-{ID}_{tag}*_bold_moco.nii.gz")))
    return sorted(cands)[-1] if cands else None


def _noise_region_shape(acq_name):
    """Return the requested noise-mask size in voxel coordinates.
    The number of voxels makes sure the same volume size is selected
    """
    return (10, 10, 12) if "1mm" in acq_name and "avg3mm" not in acq_name else (10, 10, 4)


def _find_noise_region(data, region_shape, edge_margin=3):
    """Find the lowest-intensity fully sampled block in a 3D mean image.

    Voxels within ``edge_margin`` voxels of the FOV boundary, or of any
    zero/non-finite voxel, are excluded. Motion correction shifts the volume
    and drags in zeros from outside the FOV, so voxels near those borders are
    averaged with zeros. That makes them look artificially dark, and they
    would otherwise be picked as "noise".

    ``edge_margin`` can be an int (same margin on every axis) or an
    (mx, my, mz) tuple, e.g. (2, 2, 1) for thin slabs.
    """
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D moco_mean image, got shape {data.shape}")

    finite_positive = np.isfinite(data) & (data > 0)
    if not finite_positive.any():
        raise ValueError("moco_mean contains no finite positive voxels for noise-region selection")

    sx, sy, sz = region_shape
    if np.isscalar(edge_margin):
        margins = (int(edge_margin),) * 3
    else:
        margins = tuple(int(m) for m in edge_margin)
    if len(margins) != 3 or any(m < 0 for m in margins):
        raise ValueError(f"edge_margin must be a non-negative int or 3-tuple, got {edge_margin}")
    mx, my, mz = margins

    if any(size + 2 * m > dim for size, m, dim in zip(region_shape, margins, data.shape)):
        raise ValueError(
            f"Noise region {region_shape} with edge margin {margins} does not fit "
            f"moco_mean shape {data.shape}"
        )

    # Erode the valid mask so voxels near the FOV boundary (border_value=0) or
    # near zero voxels introduced by motion correction are treated as invalid.
    if any(margins):
        structure = np.ones(tuple(2 * m + 1 for m in margins), dtype=bool)
        safe = ndimage.binary_erosion(finite_positive, structure=structure, border_value=0)
    else:
        safe = finite_positive
    if not safe.any():
        raise ValueError(
            f"No voxels remain after excluding an edge margin of {margins}; "
            "try a smaller edge_margin"
        )

    # Integral images make the exhaustive block search inexpensive while ensuring
    # that zero-valued / edge-contaminated voxels are never selected as noise.
    # With leading zero padding, I[k] == sum(data[:k]) along each axis.
    values = np.where(safe, data, 0.0)
    valid = safe.astype(np.int64)
    pad = ((1, 0),) * 3
    values_integral = np.pad(values, pad).cumsum(0).cumsum(1).cumsum(2)
    valid_integral = np.pad(valid, pad).cumsum(0).cumsum(1).cumsum(2)
    required = int(np.ceil(0.95 * sx * sy * sz))

    # Only search starts that keep the whole block at least `margin` voxels
    # from the FOV edge (the erosion already enforces this; this skips
    # positions that could never qualify).
    z_starts = np.arange(mz, data.shape[2] - sz - mz + 1)
    z_ends = z_starts + sz

    def _box(integral, x0, x1, y0, y1):
        return (
            integral[x1, y1, z_ends]
            - integral[x0, y1, z_ends]
            - integral[x1, y0, z_ends]
            - integral[x1, y1, z_starts]
            + integral[x0, y0, z_ends]
            + integral[x0, y1, z_starts]
            + integral[x1, y0, z_starts]
            - integral[x0, y0, z_starts]
        )

    best_mean = np.inf
    best_start = None
    for x in range(mx, data.shape[0] - sx - mx + 1):
        x0, x1 = x, x + sx
        for y in range(my, data.shape[1] - sy - my + 1):
            y0, y1 = y, y + sy
            block_sum = _box(values_integral, x0, x1, y0, y1)
            block_valid = _box(valid_integral, x0, x1, y0, y1)
            means = np.divide(
                block_sum, block_valid,
                out=np.full(block_sum.shape, np.inf, dtype=float),
                where=block_valid >= required,
            )
            z_index = int(np.argmin(means))
            if means[z_index] < best_mean:
                best_mean = means[z_index]
                best_start = (x, y, int(z_starts[z_index]))

    if best_start is None:
        raise ValueError("Could not find a sufficiently sampled noise region in moco_mean")
    return best_start


def _plot_noise_distribution(values, output_file, ID, task, acq_name):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(values, bins=50, color="#4472C4", alpha=0.85)
    ax.set_xlabel("moco_mean intensity")
    ax.set_ylabel("Voxel count")
    ax.set_title(f"Noise distribution: sub-{ID}, {task}, {acq_name}")
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    plt.close(fig)


def _get_noise_seg(ID, task, acq_name, redo):
    path_noise_seg = os.path.join(output_fig_preprocessing, "noise_seg")
    if not os.path.exists(path_noise_seg):
        os.makedirs(path_noise_seg)
    tag = f"task-{task}_acq-{acq_name}"
    fname_noise_seg = os.path.join(path_noise_seg, f"sub-{ID}_{tag}_noise_seg.nii.gz")
    fname_noise_hist = os.path.join(path_noise_seg, f"sub-{ID}_{tag}_noise_moco_mean_histogram.png")

    if os.path.exists(fname_noise_seg) and os.path.exists(fname_noise_hist) and not redo:
        return fname_noise_seg

    fname_moco_mean = _get_moco_mean(ID, task, acq_name)
    if not fname_moco_mean:
        return None
    nii_moco_mean = nib.load(fname_moco_mean)
    data = nii_moco_mean.get_fdata(dtype=np.float32)
    region_shape = _noise_region_shape(acq_name)
    start = _find_noise_region(data, region_shape)

    noise_seg = np.zeros(data.shape, dtype=np.uint8)
    x, y, z = start
    sx, sy, sz = region_shape
    noise_seg[x:x + sx, y:y + sy, z:z + sz] = 1
    noise_values = data[x:x + sx, y:y + sy, z:z + sz].ravel()

    nii_noise_seg = nib.Nifti1Image(noise_seg, affine=nii_moco_mean.affine, header=nii_moco_mean.header)
    nib.save(nii_noise_seg, fname_noise_seg)
    _plot_noise_distribution(noise_values, fname_noise_hist, ID, task, acq_name)
    return fname_noise_seg


def wilcoxon_str(a, b):
    stat, pval = stats.wilcoxon(a, b)
    if pval < 0.001:   label = "p < 0.001 ***"
    elif pval < 0.01:  label = f"p = {pval:.3f} **"
    elif pval < 0.05:  label = f"p = {pval:.3f} *"
    else:              label = f"p = {pval:.3f} ns"
    return stat, pval, label


def draw_bracket(ax, x1, x2, y_top, label, fontsize=8):
    tick = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
    ax.plot([x1, x1, x2, x2], [y_top - tick, y_top, y_top, y_top - tick], "k-", linewidth=1)
    ax.text((x1 + x2) / 2, y_top + tick * 0.5, label, ha="center", va="bottom", fontsize=fontsize)


def _triplet_fig(ax, d, acqs, xpos, common_all, common_pair, pstr_pair, ylabel, title,
                  compare_idx=(1, 2), ylim=None):
    i1, i2 = compare_idx
    vals_list = []
    for i, acq in enumerate(acqs):
        subs = common_pair if i in compare_idx else common_all
        vals_list.append(d[acq].reindex(subs).dropna().values if len(subs) > 0 else np.array([]))
    bp_data = [v for v in vals_list if v.size > 0]
    bp_pos  = [xpos[i] for i, v in enumerate(vals_list) if v.size > 0]
    bp_cols = [COLORS_3[i] for i, v in enumerate(vals_list) if v.size > 0]
    bp = ax.boxplot(bp_data, positions=bp_pos, widths=0.5,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", linewidth=2))
    for patch, col in zip(bp["boxes"], bp_cols):
        patch.set_facecolor(col); patch.set_alpha(0.45)
    for i, (wh, ca) in enumerate(zip(bp["whiskers"], bp["caps"])):
        wh.set_color(bp_cols[i // 2]); wh.set_alpha(0.6)
        ca.set_color(bp_cols[i // 2]); ca.set_alpha(0.6)
    for sub in common_all:
        ax.plot(xpos, [d[a].get(sub, np.nan) for a in acqs],
                "o-", color="dimgray", alpha=0.5, linewidth=1, markersize=4, zorder=3)
    for sub in common_pair.difference(common_all):
        ax.plot([xpos[i1], xpos[i2]], [d[acqs[i1]][sub], d[acqs[i2]][sub]], "o--",
                color="dimgray", alpha=0.4, linewidth=1, markersize=4, zorder=3)
    if ylim is not None:
        y_bottom, y_top = ylim
    else:
        y_bottom, y_top = 0, max(max(v) for v in bp_data) * 1.25
    ax.set_ylim(y_bottom, y_top)
    draw_bracket(ax, xpos[i1], xpos[i2], y_bottom + (y_top - y_bottom) * 0.91, pstr_pair, fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels([XLABELS_3[a] for a in acqs], fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-0.6, 2.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# --- 7a. tSNR within SC mask ---
tsnr_csv = os.path.join(out_dir, "tsnr_sc_mask.csv")
if not os.path.exists(tsnr_csv) or redo:
    records = []
    for ID in IDs:
        for task in ["rest"]:
            for acq_name in ALL_ACQS:
                tag = f"task-{task}_acq-{acq_name}"
                # +avg3mm tSNR is already written to tsnr/ by preprocessing (generate_tsnr_maps_derived)
                if acq_name in SMOOTH_ACQS:
                    tsnr_map = _get_tsnr_for_derived(ID, task, acq_name)
                else:
                    cands = glob.glob(os.path.join(preprocessing_dir_compare.format(ID), "func", tag, "tsnr",
                                                   f"sub-{ID}_{tag}*_bold_moco_tsnr.nii.gz"))
                    tsnr_map = sorted(cands)[-1] if cands else None
                if not tsnr_map or not os.path.exists(tsnr_map):
                    continue
                seg_path = _get_seg(ID, task, acq_name)
                if not os.path.exists(seg_path):
                    continue
                vals = nib.load(tsnr_map).get_fdata()[nib.load(seg_path).get_fdata() > 0]
                if vals.size == 0:
                    continue
                ssnr_val = None
                moco_mean = _get_moco_mean(ID, task, acq_name)
                if moco_mean and os.path.exists(moco_mean):
                    try:
                        ssnr_val = float(compute_SNR(moco_mean, seg_path))
                    except Exception:
                        pass
                snr0_moco = None
                snr0_moco_mean = None
                std_moco = None
                std_moco_mean = None
                moco = _get_moco(ID, task, acq_name)
                noise_seg_path = _get_noise_seg(ID, task, acq_name, redo=redo)
                if moco and os.path.exists(moco) and noise_seg_path and os.path.exists(noise_seg_path):
                    try:
                        snr0_moco, std_moco = compute_SNR(moco, seg_path, noise_seg_path, return_std=True)
                        snr0_moco_mean, std_moco_mean = compute_SNR(moco_mean, seg_path, noise_seg_path, return_std=True)
                    except Exception:
                        pass

                records.append({"subject": ID, "task": task, "acq": acq_name,
                                 "tsnr_sc": float(np.mean(vals)), "ssnr_sc": ssnr_val, "snr0_moco": snr0_moco, "snr0_std_moco": std_moco, "snr0_moco_mean": snr0_moco_mean, "snr0_std_moco_mean": std_moco_mean})
    pd.DataFrame(records).to_csv(tsnr_csv, index=False)
    print(f"Saved: {tsnr_csv}", flush=True)

try:
    df_tsnr = pd.read_csv(tsnr_csv)
except pd.errors.EmptyDataError:
    df_tsnr = pd.DataFrame()

# --- 7b. BOLD sensitivity ---
bold_csv = os.path.join(out_dir, "bold_sensitivity.csv")
glm_base_dir = os.path.join(path_data, config["first_level"]["dir"].format("glm", "").split("sub")[0])
BOLD_COLUMNS = {"subject", "task", "acq", "peak_t", "n_active"}


def _compute_bold_df():
    if not os.path.exists(pam50_mask_path):
        print(f"WARNING: PAM50 cord mask not found, skipping BOLD sensitivity.", flush=True)
        return pd.DataFrame()
    pam50_mask = nib.load(pam50_mask_path).get_fdata() > 0
    bold_records = []
    for ID in IDs:
        for task in all_tasks:
            for acq_name in ALL_ACQS:
                tag = f"task-{task}_acq-{acq_name}"
                zmap_cands = glob.glob(os.path.join(glm_base_dir, f"sub-{ID}", tag,
                                                    f"sub-{ID}_{tag}*trial_RH-rest*inTemplate.nii.gz"))
                if not zmap_cands:
                    continue
                zvals = nib.load(sorted(zmap_cands)[-1]).get_fdata()[pam50_mask]
                zvals = zvals[np.isfinite(zvals)]
                if zvals.size == 0:
                    continue
                bold_records.append({"subject": ID, "task": task, "acq": acq_name,
                                     "peak_t": float(np.max(zvals)),
                                     "n_active": int(np.sum(zvals > T_THRESHOLD))})
    return pd.DataFrame(bold_records)


if not os.path.exists(bold_csv) or redo:
    bold_df = _compute_bold_df()
    bold_df.to_csv(bold_csv, index=False)
    print(f"Saved: {bold_csv}", flush=True)
else:
    try:
        bold_df = pd.read_csv(bold_csv)
    except pd.errors.EmptyDataError:
        bold_df = pd.DataFrame()
    # Cached CSV predates a column rename/threshold change (e.g. peak_z -> peak_t, #90):
    # recompute rather than crash or silently plot stale values.
    if not bold_df.empty and not BOLD_COLUMNS.issubset(bold_df.columns):
        print(f"INFO: {bold_csv} has a stale schema (missing {BOLD_COLUMNS - set(bold_df.columns)}), recomputing.", flush=True)
        bold_df = _compute_bold_df()
        bold_df.to_csv(bold_csv, index=False)
        print(f"Saved: {bold_csv}", flush=True)

# --- 7c. MI with T2* GRE ---
mi_csv   = os.path.join(out_dir, "mi_t2star.csv")
mi_cache = os.path.join(out_dir, "t2star_in_epi")
os.makedirs(mi_cache, exist_ok=True)

manual_dir_compare = os.path.join(path_data, config["manual_dir"])

def _compute_mi(x, y, bins=MI_BINS):
    hist2d, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = hist2d / hist2d.sum()
    px  = pxy.sum(axis=1, keepdims=True)
    py  = pxy.sum(axis=0, keepdims=True)
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log(pxy[mask] / (px * py)[mask])))

def _t2star_in_epi(ID, tag):
    """Return path to T2*w registered into EPI space (centermass on SC segs).

    Preferentially uses the precomputed registration from the preprocessing pipeline
    (preprocess.py's coreg_t2star2epi(), see #88) so this expensive step doesn't run
    on demand during figure generation. Falls back to computing it here -- as before
    this migration -- only if preprocessing hasn't been (re)run yet for this subject/tag.
    """
    precomputed = os.path.join(preprocessing_dir_compare.format(ID), "func", tag,
                               "sct_register_multimodal", f"sub-{ID}_{tag}_T2star_in_EPI.nii.gz")
    if os.path.exists(precomputed) and not redo:
        return precomputed

    tag_cache = os.path.join(mi_cache, f"sub-{ID}", tag)
    out_path  = os.path.join(tag_cache, f"sub-{ID}_T2star_in_EPI.nii.gz")
    if os.path.exists(out_path) and not redo:
        return out_path

    print(f"INFO: No precomputed T2*w-in-EPI registration for sub-{ID} {tag} "
          f"(expected at {precomputed}) -- computing it here as a fallback. "
          f"Rerun preprocessing_workflow.py to compute this ahead of time instead (#88).", flush=True)

    t2star = os.path.join(path_data, f"sub-{ID}", "anat", f"sub-{ID}_T2star.nii.gz")
    if not os.path.exists(t2star):
        return None

    # T2*w seg: prefer manual correction (derivatives/manual/ uses the BIDS label-SC
    # convention, see manual_label_filename() / #63-#64; preprocessing/ output naming
    # is unaffected)
    manual_t2star_seg = os.path.join(manual_dir_compare, f"sub-{ID}", "anat",
                                     manual_label_filename(f"sub-{ID}_T2star_seg.nii.gz", "SC"))
    auto_t2star_seg   = os.path.join(preprocessing_dir_compare.format(ID), "anat", "sct_deepseg",
                                     f"sub-{ID}_T2star_seg.nii.gz")
    t2star_seg = manual_t2star_seg if os.path.exists(manual_t2star_seg) else auto_t2star_seg
    if not os.path.exists(t2star_seg):
        return None

    tag_dir = os.path.join(preprocessing_dir_compare.format(ID), "func", tag)
    epi_seg_cands = (glob.glob(os.path.join(tag_dir, f"sub-{ID}_{tag}*_bold_moco_mean_seg.nii.gz")) or
                     glob.glob(os.path.join(tag_dir, "sct_deepseg", f"sub-{ID}_{tag}*_bold_moco_mean_seg.nii.gz")))
    epi_moco_cands = glob.glob(os.path.join(tag_dir, "sct_fmri_moco", f"sub-{ID}_{tag}*_bold_moco_mean.nii.gz"))
    if not epi_seg_cands or not epi_moco_cands:
        return None
    epi_seg  = sorted(epi_seg_cands)[0]
    epi_mean = sorted(epi_moco_cands)[-1]

    os.makedirs(tag_cache, exist_ok=True)
    cmd = (f"sct_register_multimodal -i {t2star} -iseg {t2star_seg}"
           f" -d {epi_mean} -dseg {epi_seg}"
           f" -param step=1,type=seg,algo=centermass"
           f" -ofolder {tag_cache} -x spline -v 0")
    ret = os.system(cmd)
    # sct_register_multimodal names output after the moving image basename
    t2star_base = os.path.basename(t2star).replace(".nii.gz", "")
    reg_out = os.path.join(tag_cache, f"{t2star_base}_reg.nii.gz")
    if ret != 0 or not os.path.exists(reg_out):
        return None
    os.rename(reg_out, out_path)
    return out_path

if not os.path.exists(mi_csv) or redo:
    mi_records = []
    for ID in IDs:
        for task in ["rest"]:
            for acq_name in ALL_ACQS:
                tag = f"task-{task}_acq-{acq_name}"
                tag_dir = os.path.join(preprocessing_dir_compare.format(ID), "func", tag)

                t2star_epi = _t2star_in_epi(ID, tag)
                if t2star_epi is None:
                    continue

                epi_moco_cands = glob.glob(os.path.join(tag_dir, "sct_fmri_moco",
                                                         f"sub-{ID}_{tag}*_bold_moco_mean.nii.gz"))
                epi_seg_cands  = (glob.glob(os.path.join(tag_dir, f"sub-{ID}_{tag}*_bold_moco_mean_seg.nii.gz")) or
                                  glob.glob(os.path.join(tag_dir, "sct_deepseg",
                                                         f"sub-{ID}_{tag}*_bold_moco_mean_seg.nii.gz")))
                if not epi_moco_cands or not epi_seg_cands:
                    continue

                epi_mean = sorted(epi_moco_cands)[-1]
                epi_seg  = sorted(epi_seg_cands)[0]
                epi_mask = nib.load(epi_seg).get_fdata() > 0
                if epi_mask.sum() < 10:
                    continue

                t2_vals  = nib.load(t2star_epi).get_fdata()[epi_mask]
                epi_vals = nib.load(epi_mean).get_fdata()[epi_mask]
                valid = np.isfinite(epi_vals) & np.isfinite(t2_vals) & (epi_vals > 0) & (t2_vals > 0)
                if valid.sum() < 10:
                    continue
                mi_records.append({"subject": ID, "task": task, "acq": acq_name,
                                   "mi": _compute_mi(epi_vals[valid], t2_vals[valid])})
    mi_df = pd.DataFrame(mi_records)
    mi_df.to_csv(mi_csv, index=False)
    print(f"Saved: {mi_csv}", flush=True)
else:
    try:
        mi_df = pd.read_csv(mi_csv)
    except pd.errors.EmptyDataError:
        mi_df = pd.DataFrame()

# --- 7d. tSNR, sSNR, triplet figures ---
labels = {"tsnr_sc": "tSNR", "ssnr_sc": "sSNR", "snr0_moco": "sSNR", "snr0_moco_mean": "sSNR"}
for metric in ["tsnr_sc", "ssnr_sc", "snr0_moco", "snr0_moco_mean"]:
    for task in df_tsnr["task"].unique():
        df_task = df_tsnr[df_tsnr["task"] == task]
        for acq1, acq2, acq3, shim_label in SHIM_TRIPLETS:
            fig_path = os.path.join(output_fig_preprocessing, f"{metric}_{shim_label}_{task}_triplet.png")
            if os.path.exists(fig_path) and not redo:
                print(f"Figure already exists: {fig_path}", flush=True)
                continue
            d = {a: df_task[df_task["acq"] == a].set_index("subject")[metric] for a in [acq1, acq2, acq3]}
            common_all = d[acq1].index.intersection(d[acq2].index).intersection(d[acq3].index)
            common_23  = d[acq2].index.intersection(d[acq3].index)
            if len(common_23) < 2:
                print(f"WARNING: Only {len(common_23)} paired for {metric} {shim_label} task-{task}, skipping.", flush=True)
                continue
            _, _, pstr23 = wilcoxon_str(d[acq2].loc[common_23].values, d[acq3].loc[common_23].values)
            try:
                fig, ax = plt.subplots(figsize=(4, 4.5))
                _triplet_fig(ax, d, [acq1, acq2, acq3], [0, 1, 2], common_all, common_23, pstr23,
                             f"Mean {labels[metric]} within SC mask",
                             f"{labels[metric]}: 1mm vs 3mm  ({shim_label}, task-{task})\nn={len(common_23)} paired")
                fig.tight_layout(); fig.savefig(fig_path, dpi=300, bbox_inches="tight"); plt.close(fig)
                print(f"Saved: {fig_path}", flush=True)
            except Exception as e:
                print(f"WARNING: {metric} triplet ({shim_label} task-{task}): {e}", flush=True)

# --- 7e. BOLD sensitivity triplet figures ---
if not bold_df.empty:
    # Comparison bracket: 3mm (acq1) vs 1mm smoothed (acq3), skipping 1mm native (acq2).
    BOLD_COMPARE_IDX = (0, 2)
    for metric, ylabel, ylim in [("peak_t", "Peak t-value within PAM50 SC mask", (2, 7)),
                                  ("n_active", f"Suprathreshold voxels (t > {T_THRESHOLD:.3f})", (0, 500))]:
        for task in bold_df["task"].unique():
            bdf_task = bold_df[bold_df["task"] == task]
            for acq1, acq2, acq3, shim_label in [("shimSlice+3mm", "shimSlice+1mm+sms2", "shimSlice+1mm+sms2+avg3mm", "shimSlice")]:
                # Group-level summary of GLM z-maps (peak z / suprathreshold voxel count) --
                # a second-level result, not preprocessing QC -- see #82.
                fig_path = os.path.join(output_fig_second_level, f"{metric}_{shim_label}_{task}_triplet.png")
                if os.path.exists(fig_path) and not redo:
                    print(f"Figure already exists: {fig_path}", flush=True)
                    continue
                d = {a: bdf_task[bdf_task["acq"] == a].set_index("subject")[metric] for a in [acq1, acq2, acq3]}
                common_all = d[acq1].index.intersection(d[acq2].index).intersection(d[acq3].index)
                common_13  = d[acq1].index.intersection(d[acq3].index)
                if len(common_13) < 2:
                    print(f"WARNING: Only {len(common_13)} paired for {metric} {shim_label} task-{task}, skipping.", flush=True)
                    continue
                _, _, pstr13 = wilcoxon_str(d[acq1].loc[common_13].values, d[acq3].loc[common_13].values)
                try:
                    fig, ax = plt.subplots(figsize=(4, 4.5))
                    _triplet_fig(ax, d, [acq1, acq2, acq3], [0, 1, 2], common_all, common_13, pstr13, ylabel,
                                 f"{metric}: 1mm vs 3mm  ({shim_label}, task-{task})\nn={len(common_13)} paired",
                                 compare_idx=BOLD_COMPARE_IDX, ylim=ylim)
                    fig.tight_layout(); fig.savefig(fig_path, dpi=300, bbox_inches="tight"); plt.close(fig)
                    print(f"Saved: {fig_path}", flush=True)
                except Exception as e:
                    print(f"WARNING: {metric} triplet ({shim_label} task-{task}): {e}", flush=True)

# --- 7f. MI 4-condition figure ---
MI_4COND = [
    ("shimBase+3mm",               "rest", 0,    "#ADA8A8", "shimBase\n3mm"),
    ("shimSlice+3mm",              "rest", 1,    "#3A3838", "shimSlice\n3mm"),
    ("shimBase+1mm+sms2+avg3mm",   "rest", 2.5,  "#F098A4", "shimBase\n1mm\n(avg3mm)"),
    ("shimSlice+1mm+sms2+avg3mm",  "rest", 3.5,  "#ED263F", "shimSlice\n1mm\n(avg3mm)"),
]
fig_path_4 = os.path.join(output_fig_preprocessing, "mi_t2star_4cond.png")
if not mi_df.empty and (not os.path.exists(fig_path_4) or redo):
    try:
        mi_ser = {c[0]: mi_df[(mi_df["task"] == c[1]) & (mi_df["acq"] == c[0])].set_index("subject")["mi"]
                  for c in MI_4COND}
        base3_acq, slice3_acq = MI_4COND[0][0], MI_4COND[1][0]
        base1_acq, slice1_acq = MI_4COND[2][0], MI_4COND[3][0]
        common_3mm       = mi_ser[base3_acq].index.intersection(mi_ser[slice3_acq].index)
        common_1mm       = mi_ser[base1_acq].index.intersection(mi_ser[slice1_acq].index)
        common_slice_res = mi_ser[slice3_acq].index.intersection(mi_ser[slice1_acq].index)

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        xpos_list = [c[2] for c in MI_4COND]; color_list = [c[3] for c in MI_4COND]
        label_list = [c[4] for c in MI_4COND]
        vals_all   = [mi_ser[c[0]].dropna().values for c in MI_4COND]
        bp = ax.boxplot(vals_all, positions=xpos_list, widths=0.45, patch_artist=True,
                        showfliers=False, medianprops=dict(color="white", linewidth=2))
        for patch, col in zip(bp["boxes"], color_list):
            patch.set_facecolor(col); patch.set_alpha(0.5)
        for i, (wh, ca) in enumerate(zip(bp["whiskers"], bp["caps"])):
            wh.set_color(color_list[i // 2]); wh.set_alpha(0.6)
            ca.set_color(color_list[i // 2]); ca.set_alpha(0.6)
        for sub in common_3mm:
            ax.plot([0, 1], [mi_ser[base3_acq][sub], mi_ser[slice3_acq][sub]],
                    "o-", color="dimgray", alpha=0.5, linewidth=1, markersize=4, zorder=3)
        for sub in common_1mm:
            ax.plot([2.5, 3.5], [mi_ser[base1_acq][sub], mi_ser[slice1_acq][sub]],
                    "o-", color="dimgray", alpha=0.5, linewidth=1, markersize=4, zorder=3)
        ax.set_ylim(bottom=0)
        y_max = max(v.max() for v in vals_all if v.size > 0) * 1.50
        ax.set_ylim(top=y_max)
        bracket_inner_y, bracket_outer_y = y_max * 0.83, y_max * 0.96
        for (a, b, common), (bx1, bx2), by in [
            ((base3_acq,  slice3_acq, common_3mm),       (0,   1),   bracket_inner_y),
            ((base1_acq,  slice1_acq, common_1mm),       (2.5, 3.5), bracket_inner_y),
            ((slice3_acq, slice1_acq, common_slice_res), (1,   3.5), bracket_outer_y),
        ]:
            if len(common) >= 2:
                _, _, ps = wilcoxon_str(mi_ser[a].loc[common].values, mi_ser[b].loc[common].values)
                draw_bracket(ax, bx1, bx2, by, ps, fontsize=8)
        ax.set_xticks(xpos_list); ax.set_xticklabels(label_list, fontsize=8.5)
        ax.set_ylabel("Mutual Information with T2*w GRE\n(native EPI space, within SC mask)", fontsize=9)
        ax.set_title("MI with T2*w: shimBase vs shimSlice\n(3mm and 1mm acquisitions, REST)", fontsize=9)
        ax.set_xlim(-0.6, 4.1)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout(); fig.savefig(fig_path_4, dpi=300, bbox_inches="tight"); plt.close(fig)
        print(f"Saved: {fig_path_4}", flush=True)
    except Exception as e:
        print(f"WARNING: MI 4-condition figure failed: {e}", flush=True)

# --- 7g. tSNR / sSNR 4-condition figures (matching MI style) ---
SNRPLOT_4COND = [
    ("shimBase+3mm",                  "rest", 0,    "#ADA8A8", "shimBase\n3mm"),
    ("shimSlice+3mm",                 "rest", 1,    "#3A3838", "shimSlice\n3mm"),
    ("shimBase+1mm+sms2+avg3mm",      "rest", 2.5,  "#F098A4", "shimBase\n1mm\n(avg3mm)"),
    ("shimSlice+1mm+sms2+avg3mm",     "rest", 3.5,  "#ED263F", "shimSlice\n1mm\n(avg3mm)"),
]    
for snr_metric, col_name, ylabel in [
    ("tSNR", "tsnr_sc", "Mean tSNR within SC mask"),
    ("sSNR", "ssnr_sc", "Mean sSNR within SC mask"),
    ("sSNR", "snr0_moco", "Mean sSNR after motion correction"),
    ("sSNR", "snr0_moco_mean", "Mean sSNR after motion correction (mean)"),
]:
    fig_path = os.path.join(output_fig_preprocessing, f"{len(IDs)}_{col_name.lower()}_4cond.png")
    if df_tsnr.empty or col_name not in df_tsnr.columns:
        print(f"INFO: No {col_name} data, skipping {snr_metric} 4-condition plot.", flush=True)
        continue
    if os.path.exists(fig_path) and not redo:
        print(f"Figure already exists: {fig_path}", flush=True)
        continue
    try:
        snr_ser = {c[0]: df_tsnr[(df_tsnr["task"] == c[1]) & (df_tsnr["acq"] == c[0])
                                 ].set_index("subject")[col_name].dropna()
                   for c in SNRPLOT_4COND}
        base3_acq, slice3_acq = SNRPLOT_4COND[0][0], SNRPLOT_4COND[1][0]
        base1_acq, slice1_acq = SNRPLOT_4COND[2][0], SNRPLOT_4COND[3][0]
        common_3mm       = snr_ser[base3_acq].index.intersection(snr_ser[slice3_acq].index)
        common_1mm       = snr_ser[base1_acq].index.intersection(snr_ser[slice1_acq].index)
        common_slice_res = snr_ser[slice3_acq].index.intersection(snr_ser[slice1_acq].index)

        xpos_list  = [c[2] for c in SNRPLOT_4COND]
        color_list = [c[3] for c in SNRPLOT_4COND]
        label_list = [c[4] for c in SNRPLOT_4COND]
        vals_all   = [snr_ser[c[0]].values for c in SNRPLOT_4COND]

        if all(v.size == 0 for v in vals_all):
            print(f"INFO: No {snr_metric} values found, skipping.", flush=True)
            continue

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        bp = ax.boxplot(vals_all, positions=xpos_list, widths=0.45, patch_artist=True,
                        showfliers=False, medianprops=dict(color="white", linewidth=2))
        for patch, col in zip(bp["boxes"], color_list):
            patch.set_facecolor(col); patch.set_alpha(0.5)
        for i, (wh, ca) in enumerate(zip(bp["whiskers"], bp["caps"])):
            wh.set_color(color_list[i // 2]); wh.set_alpha(0.6)
            ca.set_color(color_list[i // 2]); ca.set_alpha(0.6)
        for sub in common_3mm:
            ax.plot([0, 1], [snr_ser[base3_acq][sub], snr_ser[slice3_acq][sub]],
                    "o-", color="dimgray", alpha=0.5, linewidth=1, markersize=4, zorder=3)
        for sub in common_1mm:
            ax.plot([2.5, 3.5], [snr_ser[base1_acq][sub], snr_ser[slice1_acq][sub]],
                    "o-", color="dimgray", alpha=0.5, linewidth=1, markersize=4, zorder=3)
        ax.set_ylim(bottom=0)
        y_max = max(v.max() for v in vals_all if v.size > 0) * 1.50
        ax.set_ylim(top=y_max)
        bracket_inner_y, bracket_outer_y = y_max * 0.83, y_max * 0.96
        for (a, b, common), (bx1, bx2), by in [
            ((base3_acq,  slice3_acq, common_3mm),       (0,   1),   bracket_inner_y),
            ((base1_acq,  slice1_acq, common_1mm),       (2.5, 3.5), bracket_inner_y),
            ((slice3_acq, slice1_acq, common_slice_res), (1,   3.5), bracket_outer_y),
        ]:
            if len(common) >= 2:
                _, _, ps = wilcoxon_str(snr_ser[a].loc[common].values, snr_ser[b].loc[common].values)
                draw_bracket(ax, bx1, bx2, by, ps, fontsize=8)
        ax.set_xticks(xpos_list); ax.set_xticklabels(label_list, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(f"{snr_metric}: shimBase vs shimSlice\n(3mm and 1mm acquisitions, REST)", fontsize=9)
        ax.set_xlim(-0.6, 4.1)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout(); fig.savefig(fig_path, dpi=300, bbox_inches="tight"); plt.close(fig)
        print(f"Saved: {fig_path}", flush=True)
    except Exception as e:
        print(f"WARNING: {snr_metric} 4-condition figure failed: {e}", flush=True)

print("", flush=True)
print("=== figures_workflow done ===", flush=True)
