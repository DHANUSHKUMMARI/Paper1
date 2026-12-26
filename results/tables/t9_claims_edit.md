### Claims-Edit (P7)

Our unified model (seed 42) on Claims-Edit: COCO photos with one object (a car, couch, chair, dining table or laptop) edited by diffusion inpainting, and real photos. Detection accuracy at threshold 0.5; edited-pixel F1, IoU and pixel AUC on the edited images; CC: share of cited regions where replacing the region's tokens (those with at least 25% of their pixels in it) by their tile's mean token lowers the predicted class's probability by at least 0.2 and by more than the mean fall for 10 random token sets of the same size; HR-GT of the grounded final reports and of the fixed template on the same images. Descriptive: no test.

| Images | Detection · Accuracy | Edited pixels · F1 | Edited pixels · IoU | Edited pixels · Pixel AUC | Evidence · CC | HR-GT · Grounded | HR-GT · Template |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 296 images | 0.774 |  |  |  | 0.332 | 0.265 | 0.303 |
| Real (150) | 0.867 |  |  |  |  | 0.235 | 0.305 |
| Edited (146) | 0.678 | 0.583 | 0.411 | 0.890 | 0.338 | 0.284 | 0.302 |
