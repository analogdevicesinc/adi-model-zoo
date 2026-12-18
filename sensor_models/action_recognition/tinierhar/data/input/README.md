# Demo input

One file ships here: a real recording from a test-split subject of the training data's own split (a person whose recordings the weights never trained on). It is 5.12 s at 50 Hz, which is three overlapping 2.56 s windows at a 1.28 s hop. Columns: `ax,ay,az,gx,gy,gz`: body acceleration in g (gravity removed) and angular rate in rad/s, phone axes. `downstairs.bin` is the int8 input tensor for the first window.

| file | activity | corpus, subject | demo answer |
| --- | --- | --- | --- |
| `downstairs.csv` | walking downstairs | KU-HAR, 1004 | `walking_downstairs` on 2 of 3 windows; the middle one reads `standing` |

Every window is a separate classification, so a file can be right on some windows and wrong on others, and the demo reports the activity most windows give.

Windows are standardised per channel before inference, which is how the weights were trained. That makes the model indifferent to whether your own data is logged in g or m/s2, but not to the channel order.

The vocabulary is six activities only: walking, walking upstairs, walking downstairs, sitting, standing, laying.

## Source and licence

KU-HAR v5: N. Sikder and A.-A. Nahid, "KU-HAR: An open dataset for heterogeneous human activity recognition", Pattern Recognition Letters 146 (2021). Mendeley Data, <https://data.mendeley.com/datasets/45f952y38r/5>, licensed CC BY 4.0. `downstairs.csv` is cut from subject 1004's recordings (the release's accelerometer channels carry no gravity), resampled from 100 Hz to 50 Hz and converted to g and rad/s.

Only this window is redistributed here.