# Demo input

One image ships here, taken from the ImageNet-classification gallery shared across the catalog's classifier entries. It comes from Pexels and carries the [Pexels licence](https://www.pexels.com/license/): free for commercial use, no attribution required. The photographer is credited below anyway.

| File | Scene | Photo | Photographer |
|------|-------|-------|--------------|
| ginger-cat.jpg | ginger tabby cat portrait | [Pexels 34634567](https://www.pexels.com/photo/close-up-portrait-of-a-ginger-tabby-cat-34634567/) | [Anderson Martins](https://www.pexels.com/@anderson-martinsz/) |

`ginger-cat.bin` is its int8 input tensor.

This photograph is not in the ExecuTorch programs' int8 calibration set. Those are calibrated on 200 Open Images V7 photographs (CC BY 2.0), credited in this entry's `NOTICE`. The int8 TensorFlow Lite model is calibrated on ten gallery photographs instead, of which only this one is kept here, so its agreement with fp32 on it is in-sample.