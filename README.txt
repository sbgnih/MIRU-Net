MIRU-Net 2D image quality evaluation
===================================

The network reports MSE, PSNR and SSIM using the previous ground truth.
To compare your results with the paper, recompute these metrics using
the updated back-projection (BP) references and MATLAB script provided here.

Requirements
------------
MATLAB with Image Processing Toolbox.

Instructions
------------
1. Open the MIRU_metrics folder. If you only have MIRU_metrics.zip,
   extract it first. Locate the folder containing evaluate_2D.m.

2. Copy the result.mat file from each inference run into the results
   subfolder and rename it according to the target below. You can evaluate
   one or more targets. Keep the original 81 x 81 enhanced_img array
   unchanged. The script handles transposition and normalization.

   Target          Result filename      BP reference in reference/
   Wrench          banshou48.mat        banshou_real_new.mat
   Plane           plane.mat            plane_real_new.mat
   Tower           tower2.mat           tower_real_new.mat
   Wire stripper   lockingpliers.mat    boxianqian_real_new.mat

3. Run evaluate_2D.m in MATLAB. The script uses each target's range grid
   to project the maximum BP magnitude over positive ranges. It normalizes
   the reference and reconstructed images separately by their own peaks.

4. View the results in the MATLAB Command Window or open metrics_2D.csv
   next to the script. Each run overwrites this CSV file.

   MSE_x1000 is MSE multiplied by 1,000. PSNR is reported in dB.
   SSIM uses a dynamic range of 1. Image entropy (IE) and image contrast
   (IC) are computed from the reconstructed image alone.

The full source code and dataset will be made openly available upon acceptance of the paper.
