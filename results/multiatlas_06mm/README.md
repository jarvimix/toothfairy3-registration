Multi-atlas label propagation with the 0.6 mm VoxelMorph NCC + Dice model (models/best_06_dice.pt, best epoch 60).
Produced by notebooks/multiatlas_06mm.ipynb (inference only, no training) on data/preprocessed_06_affine/.
Atlas bank: ToothFairy3P_203 (the single-atlas reference) plus four training cases chosen with a fixed seed
(ToothFairy3P_096, _252, _329, _514). K = 1 uses P_203, K = 3 the first three atlases, K = 5 all five; the warped
atlas labels are fused by voxel-wise majority (plurality) voting. K is compared on the validation split
(validation_*.csv, validation_dice_by_k.png); the test split (final_test_*.csv) was run once afterwards.
K = 1 reproduces the single-atlas test results in results/. Runtimes in these files were measured on a CPU.
