### Model size and compute

Parameters and FLOPs counted with torch FlopCounterMode (2 FLOPs per multiply-add). Ours: per harmonized P1 image, peak memory from the Phase C timings block (L4 bf16, batch 32). NPR / AIDE: one forward pass on the input each adapter feeds the model; peak memory at batch 1, float32 (notebook 28). The memory settings differ (batch, precision), so the memory column is not like-for-like and is never bolded.

| Model | Parameters (M) | Trainable (M) | GFLOPs per image | Peak GPU memory (GB) |
| :--- | ---: | ---: | ---: | ---: |
| EviGround (unified) | 322.7 | 19.5 | 662.0 | 2.01 |
| EviGround (detection) | 322.7 | 19.5 | 662.0 | 2.01 |
| NPR | 1.4 | 1.4 | 3.4 | 0.03 |
| AIDE | 897.8 | 54.4 | 450.9 | 3.80 |
