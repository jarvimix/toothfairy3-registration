"""Classical registration (Part 1) and evaluation, shared by the ablation and the final test run.

Light preprocessing options (applied on the fly, toggled in the ablation):
  denoise : None | "gauss" | "median"       (filters)
  mask    : bool  bone mask from threshold + morphology, restricts the similarity metric (morphology)
  init    : "moments" | "fourier" | "phase"  centre of mass vs FFT cross-correlation vs phase correlation (Fourier)
Registration: initial translation -> affine (Mattes MI) -> B-spline (Mattes MI), 3-level pyramid.
"""
import time

import numpy as np
import SimpleITK as sitk

STRUCTURES = {1: "mandible", 2: "L_canal", 3: "R_canal"}


def load(pre_dir, cid):
    img = sitk.ReadImage(f"{pre_dir}/{cid}_img.nii.gz", sitk.sitkFloat32)
    lab = sitk.ReadImage(f"{pre_dir}/{cid}_lab.nii.gz", sitk.sitkUInt8)
    return img, lab


# ---------- light preprocessing ----------
def denoise(img, mode):
    if mode == "gauss":
        return sitk.SmoothingRecursiveGaussian(img, 0.9)   # sigma = 1 voxel
    if mode == "median":
        return sitk.Median(img, [1, 1, 1])                 # 3x3x3 neighbourhood
    return img


def bone_mask(img, dilate=3):
    """Threshold bone/teeth (~ >330 HU), close small gaps, dilate to include the surroundings."""
    m = sitk.BinaryThreshold(img, 0.38, 1.0, 1, 0)
    m = sitk.BinaryMorphologicalClosing(m, [2, 2, 2])
    return sitk.BinaryDilate(m, [dilate] * 3)


def fourier_translation(fixed, moving, phase_only=False):
    """Translation (mm) mapping fixed-space points onto the moving image, from the peak of the
    cross-correlation computed in the Fourier domain (correlation theorem: corr = IFFT(M * conj(F))).
    phase_only=True gives classical phase correlation (spectrum whitened to unit magnitude)."""
    f = sitk.GetArrayFromImage(fixed)
    m = sitk.GetArrayFromImage(moving)
    window = np.outer(np.hanning(f.shape[0]), np.hanning(f.shape[1])).reshape(f.shape[0], f.shape[1], 1) \
        * np.hanning(f.shape[2])                       # reduce border effects (periodicity of the DFT)
    F = np.fft.fftn((f - f.mean()) * window)
    M = np.fft.fftn((m - m.mean()) * window)
    R = M * np.conj(F)
    if phase_only:
        R /= np.abs(R) + 1e-12                         # keep only the phase
    corr = np.real(np.fft.ifftn(R))
    peak = np.array(np.unravel_index(np.argmax(corr), corr.shape), dtype=float)
    shape = np.array(corr.shape)
    peak[peak > shape / 2] -= shape[peak > shape / 2]  # wrap-around -> negative shifts
    shift_xyz = peak[::-1] * np.array(fixed.GetSpacing())  # array order is z,y,x
    direction = np.array(fixed.GetDirection()).reshape(3, 3)
    # the two grids have different origins (each volume is centred separately), so add their offset
    origin_offset = np.array(moving.GetOrigin()) - np.array(fixed.GetOrigin())
    return (direction @ shift_xyz + origin_offset).tolist()


def initial_transform(fixed, moving, init):
    if init in ("fourier", "phase"):
        tx = sitk.Euler3DTransform()
        centre = fixed.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in fixed.GetSize()])
        tx.SetCenter(centre)
        tx.SetTranslation(fourier_translation(fixed, moving, phase_only=(init == "phase")))
        return tx
    return sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)


# ---------- registration ----------
def _method(mask, shrink=(4, 2, 1)):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.1, seed=0)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetShrinkFactorsPerLevel(list(shrink))
    R.SetSmoothingSigmasPerLevel([2, 1, 0][:len(shrink)])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    if mask is not None:
        R.SetMetricFixedMask(mask)
    return R


def register(fixed, moving, denoise_mode=None, mask=False, init="moments", grid=(4, 4, 3)):
    F, M = denoise(fixed, denoise_mode), denoise(moving, denoise_mode)
    fmask = bone_mask(F) if mask else None

    init_tx = initial_transform(F, M, init)

    aff = sitk.AffineTransform(3)
    aff.SetCenter(init_tx.GetCenter())
    aff.SetTranslation(init_tx.GetTranslation())
    aff.SetMatrix(init_tx.GetMatrix())
    R = _method(fmask)
    R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 100)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetInitialTransform(aff, inPlace=True)
    R.Execute(F, M)

    M_aff = sitk.Resample(M, F, aff, sitk.sitkLinear, 0.0)
    bs = sitk.BSplineTransformInitializer(F, list(grid), order=3)
    R = _method(fmask, shrink=(2, 1))
    R.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=50,
                           maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=200)
    R.SetInitialTransform(bs, inPlace=True)
    R.Execute(F, M_aff)

    return init_tx, aff, bs, sitk.CompositeTransform([aff, bs])


# ---------- evaluation ----------
def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def hd95(a_img, b_img):
    a = sitk.GetArrayFromImage(a_img).astype(bool)
    b = sitk.GetArrayFromImage(b_img).astype(bool)
    if not a.any() or not b.any():
        return float("nan")
    da = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(a_img, False, False, True)))
    db = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(b_img, False, False, True)))
    sa = sitk.GetArrayFromImage(sitk.LabelContour(a_img)).astype(bool)
    sb = sitk.GetArrayFromImage(sitk.LabelContour(b_img)).astype(bool)
    return float(np.percentile(np.concatenate([db[sa], da[sb]]), 95))


def score(fixed_lab, moving_lab, tx):
    warped = sitk.Resample(moving_lab, fixed_lab, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    F, W = sitk.GetArrayFromImage(fixed_lab), sitk.GetArrayFromImage(warped)
    out = {}
    for k, name in STRUCTURES.items():
        out[f"dice_{name}"] = dice(F == k, W == k)
        out[f"hd95_{name}"] = hd95(sitk.Cast(fixed_lab == k, sitk.sitkUInt8), sitk.Cast(warped == k, sitk.sitkUInt8))
    return out


def folding(bs, ref):
    disp = sitk.TransformToDisplacementField(bs, sitk.sitkVectorFloat64, ref.GetSize(), ref.GetOrigin(),
                                             ref.GetSpacing(), ref.GetDirection())
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(disp))
    return float(100 * (jac <= 0).mean())


def run_pair(pre_dir, fixed_id, moving_id, cfg):
    fi, fl = load(pre_dir, fixed_id)
    mi, ml = load(pre_dir, moving_id)
    t0 = time.time()
    init_tx, aff, bs, comp = register(fi, mi, **cfg)
    runtime = time.time() - t0
    res = {"fixed": fixed_id, "moving": moving_id, "runtime_s": runtime, "folding_pct": folding(bs, fi)}
    res.update({f"init_{k}": v for k, v in score(fl, ml, init_tx).items() if k.startswith("dice")})
    res.update({f"affine_{k}": v for k, v in score(fl, ml, aff).items() if k.startswith("dice")})
    res.update(score(fl, ml, comp))
    return res
