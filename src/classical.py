"""Quick proof-of-concept: classical atlas-to-patient registration on two ToothFairy3 Set A samples.

moving (atlas) = P_114, fixed (target) = P_433
Pipeline: HU clip + normalise -> downsample -> centred init -> affine (MI) -> B-spline (MI)
Evaluation: Dice / HD95 of warped labels (mandible, left/right inferior alveolar canal), % folding.
"""
import sys
import numpy as np
import SimpleITK as sitk

D = sys.argv[1]  # folder with imagesTr/ and labelsTr/
OUT = sys.argv[2]
FIX, MOV = "ToothFairy3P_433", "ToothFairy3P_114"
EVAL = {1: "mandible", 3: "L IAN canal", 4: "R IAN canal"}


def load(cid):
    img = sitk.ReadImage(f"{D}/imagesTr/{cid}_0000.nii.gz", sitk.sitkFloat32)
    lab = sitk.ReadImage(f"{D}/labelsTr/{cid}.nii.gz", sitk.sitkUInt8)
    lab.CopyInformation(img)
    return img, lab


def prep(img, spacing=1.2):
    # contrast: clip HU window and normalise to [0,1]
    img = sitk.Clamp(img, lowerBound=-1000, upperBound=2500)
    img = sitk.RescaleIntensity(img, 0.0, 1.0)
    # filter: light Gaussian smoothing before downsampling (anti-aliasing)
    img = sitk.SmoothingRecursiveGaussian(img, spacing / 2)
    size = [int(round(s * sp / spacing)) for s, sp in zip(img.GetSize(), img.GetSpacing())]
    return sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(),
                         [spacing] * 3, img.GetDirection(), 0.0, sitk.sitkFloat32)


def bone_mask(img_n, r=3):
    # morphology: threshold bone/teeth, close gaps, dilate to include surrounding tissue
    m = sitk.BinaryThreshold(img_n, 0.38, 1.0, 1, 0)   # ~ >300 HU on the [-1000,2500] scale
    m = sitk.BinaryMorphologicalClosing(m, [2, 2, 2])
    return sitk.BinaryDilate(m, [r, r, r])


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan


def hd95(a_img, b_img):
    f = sitk.HausdorffDistanceImageFilter()
    # approximate HD95 via distance maps on surfaces
    a = sitk.GetArrayFromImage(a_img).astype(bool)
    b = sitk.GetArrayFromImage(b_img).astype(bool)
    if not a.any() or not b.any():
        return np.nan
    da = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(a_img, squaredDistance=False, useImageSpacing=True)))
    db = sitk.GetArrayFromImage(sitk.Abs(sitk.SignedMaurerDistanceMap(b_img, squaredDistance=False, useImageSpacing=True)))
    sa = sitk.GetArrayFromImage(sitk.LabelContour(a_img)).astype(bool)
    sb = sitk.GetArrayFromImage(sitk.LabelContour(b_img)).astype(bool)
    return float(np.percentile(np.concatenate([db[sa], da[sb]]), 95))


def evaluate(fix_lab, mov_lab, tx, name):
    warped = sitk.Resample(mov_lab, fix_lab, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    F, W = sitk.GetArrayFromImage(fix_lab), sitk.GetArrayFromImage(warped)
    row = [name]
    for k in EVAL:
        fk = sitk.Cast(fix_lab == k, sitk.sitkUInt8)
        wk = sitk.Cast(warped == k, sitk.sitkUInt8)
        row.append(f"{dice(F == k, W == k):.3f} / {hd95(fk, wk):5.1f}mm")
    print(" | ".join(row), flush=True)
    return warped


def reg_method(fixed, moving, tx, iters, lr, mask=None):
    R = sitk.ImageRegistrationMethod()
    if mask is not None:
        R.SetMetricFixedMask(mask)
    R.SetMetricAsMattesMutualInformation(32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.1, seed=0)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    if isinstance(tx, sitk.BSplineTransform):
        R.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=iters)
        R.SetInitialTransform(tx, inPlace=True)
    else:
        R.SetOptimizerAsRegularStepGradientDescent(lr, 1e-4, iters)
        R.SetOptimizerScalesFromPhysicalShift()
        R.SetInitialTransform(tx, inPlace=False)
    out = R.Execute(fixed, moving)
    print(f"   metric {R.GetMetricValue():.4f}, iters {R.GetOptimizerIteration()}", flush=True)
    return out


fi, fl = load(FIX)
mi, ml = load(MOV)
SP = float(sys.argv[3]) if len(sys.argv) > 3 else 1.2
F, M = prep(fi, SP), prep(mi, SP)
FM = bone_mask(F)
print("downsampled sizes", F.GetSize(), M.GetSize())
print("method | " + " | ".join(f"{v} Dice/HD95" for v in EVAL.values()))

init = sitk.CenteredTransformInitializer(F, M, sitk.Euler3DTransform(),
                                         sitk.CenteredTransformInitializerFilter.MOMENTS)
evaluate(fl, ml, init, "centre init")

aff = sitk.AffineTransform(3)
aff.SetCenter(init.GetCenter()); aff.SetTranslation(init.GetTranslation())
aff = reg_method(F, M, aff, 200, 1.0, FM)
evaluate(fl, ml, aff, "affine")

# B-spline on top of affine: resample moving with affine first
M_aff = sitk.Resample(M, F, aff, sitk.sitkLinear, 0.0)
bs = sitk.BSplineTransformInitializer(F, [4, 4, 3], order=3)
bs = reg_method(F, M_aff, bs, 100, None, FM)
comp = sitk.CompositeTransform([aff, bs])  # applied last-to-first: bs then aff
warped = evaluate(fl, ml, comp, "affine+bspline")

# folding: % voxels with negative Jacobian determinant of the B-spline part
disp = sitk.TransformToDisplacementField(bs, sitk.sitkVectorFloat64, F.GetSize(), F.GetOrigin(),
                                         F.GetSpacing(), F.GetDirection())
jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(disp))
print(f"folding (% det J <= 0): {100 * (jac <= 0).mean():.3f}%")

sitk.WriteImage(warped, f"{OUT}/warped_labels_P114_to_P433.nii.gz")
sitk.WriteImage(sitk.Resample(mi, fi, comp, sitk.sitkLinear, -1000.0), f"{OUT}/warped_image_P114_to_P433.nii.gz")
