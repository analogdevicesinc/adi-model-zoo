# Input Samples

One clip ships here, 16 kHz mono. Its `_in0.bin`, `_in1.bin` and `_in2.bin` files are the three int8 input tensors (magnitude, h1, h2) for the first frame.

| file | what it is |
| --- | --- |
| `noisy_cafe.wav` | 4.0 s of speech over crowd chatter in a town square at +5 dB SNR, non-stationary babble |

## Sources

The talker is the first 4.0 s of LibriSpeech test-clean utterance `1089-134686-0000` (speaker 1089), CC BY 4.0. The background is the first 4.0 s of one FSD50K clip, downmixed to mono and resampled to 16 kHz, released by its uploader under CC0 1.0 (public domain dedication, no attribution required):

| file | Freesound sound id | uploader | title | licence |
| --- | --- | --- | --- | --- |
| `noisy_cafe.wav` | 50915 | RutgerMuller | maastricht vrijthof noisy 2.wav | CC0 1.0 |

The mix scales the background so the talker sits 5 dB above it by RMS over the 4.0 s, sums the two and peak-normalises to -3 dBFS, written as 16-bit PCM.

The talker and the background are not part of the data the model was trained on, they are not part of the ExecuTorch programs' int8 calibration set, and they are not items of the evaluation sets the published scores come from. The int8 TensorFlow Lite model draws its calibration frames from four noisy clips (this one, a traffic mix, a keyboard mix and a synthetic tone), so its agreement with fp32 on this clip is in-sample. Only the cafe clip is kept here.

LibriSpeech: Panayotov et al., "Librispeech: an ASR corpus based on public domain audio books" (2015), <https://www.openslr.org/12>, CC BY 4.0. FSD50K: Fonseca et al., "FSD50K: an Open Dataset of Human-Labeled Sound Events" (2022), <https://zenodo.org/records/4060432>; the sounds come from Freesound, <https://freesound.org>. No part of either corpus beyond the material named here is redistributed in this directory.

The clean recording does not ship, so a run on this clip reports what the mask did to the level, not an SI-SDR.