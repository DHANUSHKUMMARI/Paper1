### Model size and compute

Parameters and FLOPs counted with torch FlopCounterMode (2 FLOPs per multiply-add). Ours: per harmonized P1 image, peak memory from the Phase C timings block (L4 bf16, batch 32). NPR / AIDE: one forward pass on the input each adapter feeds the model; peak memory at batch 1, float32 (notebook 28). TruFor runs on the whole image: GFLOPs at its stated 512 × 512 input; memory and speed from notebook 31 (200 P2 images, batch 1, float32). Images / s: ours L4 bf16, batch 32, on P1 images as 256 × 256 tiles; baselines L4 float32, batch 1. The memory and speed settings differ (batch, precision), so those columns are not like-for-like and are never bolded.

| Model | Parameters (M) | Trainable (M) | GFLOPs per image | Peak GPU memory (GB) | Images / s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| EviGround (unified) | 322.7 | 19.5 | 662.0 | 2.01 | 87.0 |
| EviGround (detection) | 322.7 | 19.5 | 662.0 | 2.01 | 87.0 |
| NPR | 1.4 | 1.4 | 3.4 | 0.03 | 181.8 |
| AIDE | 897.8 | 54.4 | 450.9 | 3.80 | 12.6 |
| TruFor (at 512 × 512) | 68.7 | 1.6 | 457.7 | 1.44 | 5.2 |
