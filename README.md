<h1 align="center">cudabonndit</h1>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/license-GPL--3.0-blue.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="GPU: Numba CUDA" src="https://img.shields.io/badge/GPU-Numba%20CUDA-76B900?logo=nvidia&logoColor=white">
  <a href="https://github.com/MedVisBonn/bonndit"><img alt="Fork of bonndit" src="https://img.shields.io/badge/fork%20of-bonndit-lightgrey"></a>
  <a href="https://github.com/jbisten"><img alt="Maintainer: @jbisten" src="https://img.shields.io/badge/maintainer-%40jbisten-181717?logo=github"></a>
</p>

<p align="center">
  <img src="docs/bonndit_vs_cudabonndit.png" alt="The same arcuate fasciculus tracked with bonndit and with cudabonndit" width="100%">
</p>
<p align="center"><sub>
  Left arcuate fasciculus of an HCP subject, TOM-regularized tracking (&mu; = 2) from 10,000 seeds in the TractSeg
  bundle mask, same inputs for both: bonndit (master, f1fadb5) 5,953 streamlines, cudabonndit 5,852
  (2,000 of each shown).
</sub></p>

GPU-based fork of [bonndit](https://github.com/MedVisBonn/bonndit). For bug reports, feature requests, or questions about the code, contact [@jbisten](https://github.com/jbisten).

cudabonndit ports bonndit's streamline tractography to Numba, for the GPU (one CUDA thread per seed) and
the CPU (parallel over seeds), in float32 or float64. The tracking methods are those of bonndit. If you
use them, please cite the original publications listed under [Citation](#citation).

| Command | Method | bonndit equivalent |
|---|---|---|
| `tom-track --mode tom` | TOM tracking: follows a tract orientation map (TOM) | `prob-tracking --interpolation TOM` |
| `tom-track --mode deepreg` | TOM-regularized tracking: rank-3 low-rank fit of the fODF, regularized towards the TOM at every step (Gruen et al. 2025) | `prob-tracking --interpolation TractSeg -prob TractSeg --mu 2` |
| `tom-track --mode ukf` | Low-rank unscented Kalman filter tracking (Gruen et al. 2023) | `prob-tracking --ukf LowRank -prob Gaussian` |
| `fast-track` | Whole-brain GPU tracking with learned (Gruen & Schultz 2025) or UKF low-rank direction getters | `fast-track` |

## Installation

```bash
git clone https://github.com/MedVisBonn/cudabonndit.git
cd cudabonndit
pip install -e .
```

You need Python >= 3.10, an NVIDIA GPU with a CUDA toolkit that Numba supports (`--device cpu` works
without one), and the dependencies in `pyproject.toml` (numpy, numba, torch, nibabel, pynrrd, dipy, scipy).
bonndit itself is only needed for preprocessing and for `validation/`.

## Expected preprocessing

cudabonndit tracks on the outputs of bonndit's fODF pipeline. Each session needs, on the DWI grid:

```
preprocessing/
    odf.nrrd           order-4 fODF (bonndit stdeconv)
    rank-2.nrrd        rank-2 low-rank approximation of odf.nrrd (bonndit low-rank-k-approx), seed directions
    wm.nrrd            white-matter density, e.g. FSL FAST WM partial volume (.nii.gz is accepted, too)
tractseg/              only for --mode tom / deepreg
    TOM/<bundle>.nii.gz                    TractSeg tract orientation maps
    bundle_segmentations/<bundle>.nii.gz   TractSeg bundle masks (seed regions)
```

We produce these with the following pipeline (MRtrix3, FSL, ANTs, bonndit, TractSeg). Adapt the
phase-encoding options and BET thresholds to your acquisition.

**1. DWI preprocessing (MRtrix3, FSL)**

```bash
mrconvert dwi.nii.gz data.mif -fslgrad dwi.bvec dwi.bval   # several acquisitions: mrcat
dwidenoise data.mif data_denoised.mif
dwifslpreproc data_denoised.mif data_corrected.mif -rpe_none -pe_dir ap -eddy_options " --slm=linear "
dwiextract data_corrected.mif -bzero b0.mif
mrmath b0.mif mean mean_B0.nii.gz -axis 3
mrconvert data_corrected.mif data_corrected.nii.gz -export_grad_fsl bvecs bvals
bet2 mean_B0.nii.gz brain_mask -f 0.2                       # brain_mask.nii.gz (non-zero = brain)
```

**2. White-matter density from the T1w image (FSL, ANTs, MRtrix3)**

```bash
robustfov -i T1w.nii.gz -r t1_cropped.nii.gz
bet2 t1_cropped.nii.gz t1_mask -f 0.3
antsRegistration -d 3 -r [mean_B0.nii.gz,t1_mask.nii.gz,1] -m mattes[mean_B0.nii.gz,t1_mask.nii.gz,1,32] \
    -t affine[0.1] -c [1000x500x250x100,1e-8,20] -s 4x2x1x0vox -f 6x2x1x1 \
    -o [ants_T1_to_mean_B0_,t1_reg.nii.gz]                   # T1 -> mean b0, affine
fslmaths t1_reg.nii.gz -mas brain_mask.nii.gz t1_masked.nii.gz
fast -o fast t1_masked.nii.gz                                 # fast_pve_2.nii.gz: WM partial volume
mrgrid fast_pve_2.nii.gz regrid -template data_corrected.nii.gz wm.nii.gz
```

**3. Tensor, fODF and low-rank approximation (FSL, bonndit)**

```bash
dtifit -k data_corrected.nii.gz -o dti -m brain_mask.nii.gz -r bvecs -b bvals -w
stdeconv -o preprocessing -d data_corrected.nii.gz -e dti_V1.nii.gz -a dti_FA.nii.gz \
    -m brain_mask.nii.gz -W fast_pve_2.nii.gz preprocessing -v            # odf.nrrd, order 4
low-rank-k-approx --infile odf.nrrd --outfile rank-2.nrrd -r 2
```

`wm.nii.gz` can be used directly or converted to `wm.nrrd`. TOM-regularized tracking (`--mode deepreg`)
and the low-rank UKF need the order-4 `odf.nrrd`, as in bonndit.

**4. TOMs and bundle masks (bonndit, MRtrix3, TractSeg)**, only for `--mode tom` and `--mode deepreg`

TractSeg predicts from fODF peaks. For TractSeg we recommend a separate order-8 fODF fit (delta kernel,
non-negativity constraint), because the peaks should come from order-8 fODFs. We convert it to MRtrix
spherical harmonics, extract three peaks per voxel and run the pretrained TractSeg model on them:

```bash
stdeconv -o fodf_order8 -d data_corrected.nii.gz -e dti_V1.nii.gz -a dti_FA.nii.gz \
    -m brain_mask.nii.gz -W fast_pve_2.nii.gz -k delta -r 8 -C nonneg preprocessing -v
bonndit2mrtrix -i fodf_order8/odf.nrrd -o fodf_order8/fodf_mrtrix.nii.gz
sh2peaks fodf_order8/fodf_mrtrix.nii.gz fodf_order8/peaks.nii.gz -num 3
for t in tract_segmentation endings_segmentation TOM; do
    TractSeg -i fodf_order8/peaks.nii.gz -o tractseg --output_type $t
done
```

- Write the order-8 fit to its own, empty directory: `stdeconv` reuses a `response.npz` it finds in the
  output directory, and the order-4 `odf.nrrd` must stay untouched. Tracking (DeepReg, UKF) always uses
  the order-4 `odf.nrrd`; the order-8 fODF is only for the TractSeg peaks.
- Put `fodf_mrtrix.nii.gz` and `peaks.nii.gz` back on the DWI grid (copy the affine of
  `data_corrected.nii.gz`): `bonndit2mrtrix` takes the affine from the NRRD header.
- Set NaN peaks (background) to zero before running TractSeg.
- The TOMs must be on the grid of `odf.nrrd`.

## Usage

```bash
# TOM-regularized tracking of all TractSeg bundles, 10k seeds per bundle mask, GPU, float32
tom-track --rank2 preprocessing/rank-2.nrrd --fodf preprocessing/odf.nrrd --wm preprocessing/wm.nrrd \
    --tom tractseg/TOM --seeds tractseg/bundle_segmentations --seed-count 10000 \
    --mode deepreg --mu 2 --min-length 40 -o tracks/

# TOM tracking of one bundle
tom-track ... --tom tractseg/TOM/AF_left.nii.gz --seeds tractseg/bundle_segmentations/AF_left.nii.gz \
    --mode tom -o AF_left.tck

# low-rank UKF, whole brain
fast-track --ukf_model lowrank --fodf_field odf.nrrd --ukf_vector_field rank-2.nrrd \
    --wmregion wm.nrrd --seedfile wm.nrrd --samples 1000000 -o whole_brain.tck
```

`--device cpu` and `--dtype float64` select the CPU and double precision. Step width (`--sw`, 0.5 mm),
saved step (`--sw-save`), white-matter threshold (`--wmmin`, 0.3), curvature limit over 30 mm and
seeding follow `prob-tracking`. `tom-track --help` lists the corresponding `prob-tracking` call.

`tom-track` with directories for `--tom` and `--seeds` tracks every bundle and loads the fODF once.
Tracking only stops at the WM threshold. To keep TOM-regularized streamlines inside the bundle, multiply
the WM density by the support of the TOM (non-zero voxels) before tracking.

## Citation

cudabonndit implements methods by Johannes Grün and colleagues. Please cite the papers of the methods you
use:

- Low-rank UKF tracking (`--mode ukf`, `fast-track --ukf_model lowrank`): Gruen et al. 2023, *NeuroImage*.
- TOM-regularized tracking (`--mode deepreg`): Gruen et al. 2025, *NeuroImage: Clinical*.
- GPU tracking with learned low-rank approximation (`fast-track --model`): Gruen & Schultz 2025, CDMRI.

Further tracking methods by Grün et al., implemented in bonndit:

- Fanning-aware low-rank tracking: Gruen et al. 2023, CDMRI.
- Model uncertainty in crossing-fiber tracking: Gruen et al. 2021, VCBM, and 2023, *Computer Graphics Forum*.

```bibtex
@inproceedings{Gruen2021,
  author    = {Gruen, Johannes and van der Voort, Gemma and Schultz, Thomas},
  title     = {Reducing Model Uncertainty in Crossing Fiber Tractography},
  booktitle = {Eurographics Workshop on Visual Computing for Biology and Medicine (VCBM)},
  publisher = {The Eurographics Association},
  pages     = {55--64},
  year      = {2021},
  doi       = {10.2312/vcbm.20211345}
}

@article{Gruen2023CGF,
  author  = {Gruen, Johannes and van der Voort, Gemma and Schultz, Thomas},
  title   = {Model Averaging and Bootstrap Consensus-based Uncertainty Reduction in Diffusion {MRI} Tractography},
  journal = {Computer Graphics Forum},
  volume  = {42},
  number  = {1},
  pages   = {217--230},
  year    = {2023},
  doi     = {10.1111/cgf.14724}
}

@article{Gruen2023NeuroImage,
  author  = {Gruen, Johannes and Groeschel, Samuel and Schultz, Thomas},
  title   = {Spatially Regularized Low-Rank Tensor Approximation for Accurate and Fast Tractography},
  journal = {NeuroImage},
  volume  = {271},
  pages   = {120004},
  year    = {2023},
  doi     = {10.1016/j.neuroimage.2023.120004}
}

@inproceedings{Gruen2023CDMRI,
  author    = {Gruen, Johannes and Sieg, Jonah and Schultz, Thomas},
  title     = {Anisotropic Fanning Aware Low-Rank Tensor Approximation Based Tractography},
  booktitle = {Computational Diffusion MRI (CDMRI 2023)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer Nature Switzerland},
  pages     = {140--151},
  year      = {2023},
  doi       = {10.1007/978-3-031-47292-3_13}
}

@inproceedings{Gruen2025CDMRI,
  author    = {Gruen, Johannes and Schultz, Thomas},
  title     = {Learning Low-Rank Tensor Approximation for {GPU}-Based Tractography},
  booktitle = {Computational Diffusion MRI (CDMRI 2024)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer Nature Switzerland},
  pages     = {175--184},
  year      = {2025},
  doi       = {10.1007/978-3-031-86920-4_16}
}

@article{Gruen2025NIC,
  author  = {Gruen, Johannes and Bauer, Tobias and R{\"u}ber, Theodor and Schultz, Thomas},
  title   = {Deep learning based tractography with {TractSeg} in patients with hemispherotomy: Evaluation and refinement},
  journal = {NeuroImage: Clinical},
  volume  = {45},
  pages   = {103738},
  year    = {2025},
  doi     = {10.1016/j.nicl.2025.103738}
}
```

For the preprocessing, please also cite the methods behind bonndit's `stdeconv` and `low-rank-k-approx`
(Ankele et al. 2017; Schultz & Seidel 2008; see the
[bonndit README](https://github.com/MedVisBonn/bonndit#reference)) and TractSeg (Wasserthal et al. 2018,
2019) for the TOMs.

## License

GPL-3.0, as bonndit (see `LICENSE`).

The example data were provided by the Human Connectome Project, WU-Minn Consortium (Principal Investigators:
David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the
NIH Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington
University.
