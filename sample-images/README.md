# Sample images

Do not copy DIV2K or VisA images into this tracked folder. Keep dataset images and private phone photos in ignored local data paths.

After training, use a held-out DIV2K test original to demonstrate clean, blur, noise, under/overexposure, severe compression plus block damage, and mixed quality outcomes. Use held-out VisA test images across object types to show good/defective results and the patch heatmap. Record expected conditions in text without committing image bytes. Defect detection learned from 12 VisA object types and may be unreliable elsewhere.

For corrupt-upload behavior, create a small local text file with a `.png` extension and upload it; the API should return `image_decode_failed` and save no analysis.
