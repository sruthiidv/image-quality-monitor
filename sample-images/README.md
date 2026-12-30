# Sample images

Do not copy DIV2K or MVTec AD images into this folder. Their licenses and the DIV2K image copyrights do not grant a general redistribution right here.

After obtaining the datasets locally, use one screened DIV2K test original and the deterministic generation scripts to demonstrate clean, blur, noise, under/overexposure, severe compression plus block damage, mixed outcomes, and masked synthetic defects. Use local MVTec AD bottle, leather, and tile official test images to show external good/defective examples and the patch heatmap. A text file or report may record filenames and expected conditions without committing image bytes.

For corrupt-upload behavior, create a small local text file with a `.png` extension and upload it; the API should return `image_decode_failed` and save no analysis.
