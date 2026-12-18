# Demo input

One labelled 224x224 render ships here.

## Source and licence

`synth_gaze_p+00_y+45.png` is a render from the same procedural face generator the shipped checkpoint was fitted with, at seed 903005. That seed sits outside the training, validation, held-out and test ranges, so the image was not trained on. Its true (pitch, yaw) is in its filename, which is what lets an error in degrees be measured rather than only that the output is non-zero.

It is a drawing, not a photograph. It was generated in this repository and ships under the entry's own licence (MIT).

| File | Source | Item | Licence | Pitch (deg) | Yaw (deg) |
|---|---|---|---|---|---|
| synth_gaze_p+00_y+45.png | this entry's face generator | seed 903005 | MIT | 0 | +45 |

Transform: the render is drawn at 224x224 with its stated angles and saved as an 8-bit RGB PNG; no other processing. `synth_gaze_p+00_y+45.bin` is its int8 input tensor.

## Your own frames

The model takes a tight face crop. A whole camera frame shifts the answer by tens of degrees; crop to the face first.