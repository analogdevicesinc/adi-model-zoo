# Demo input

Four 1.6 s clips at 16 kHz, the exact window the model reads.

`command.wav` is one talker saying the three words of a real command, `up` / `bird` / `left`, with recorded environmental noise underneath at 11 dB SNR. The words are Speech Commands v2 recordings by a talker in that corpus's testing list, so the clip is one the shipped checkpoint never trained on. The checkpoint reads all three slots correctly. The clip was drawn as the first seed from the testing-list composer that the checkpoint answers fully correctly, to show what a correct run looks like; the accuracy figures are the 600-command rows in `performance.yaml`, not this clip.

`command_hard.wav` is a real command, `down` / `dog` / `forward`, by another testing-list talker at 12.6 dB SNR, and the model misreads it: `action: off` at high confidence where the talker said `down`, with the other two slots right. Per-slot confidence does not flag the error, which is why the clip ships.

`non_command_speech.wav` is 1.6 s of a LibriSpeech test-clean utterance (CC BY 4.0, public-domain LibriVox source), real speech containing none of the vocabulary. The speech-presence gate passes it, correctly, because it is speech. The model has no "nothing was said" output, so it returns a triple anyway; what the clip shows is that the gate detects speech and not commands.

`non_command_music.wav` is a synthesised music clip, a Karplus-Strong plucked string playing C-G-Am-F generated in this repository, a second negative with no speech in it at all. Its modulation score falls under the gate's threshold, so it is turned away and the model is not run. One clip is not a rate: the gate passes some music and more everyday ambience, as the gate rows in `performance.yaml` show.

The three non-default clips are here because they fail differently: a command the model misreads, speech it cannot reject, and non-speech the gate turns away. Any one alone would suggest the entry handles the cases it does not.

## Sources

Both command clips are composed from named recordings: three Speech Commands v2 word files by one testing-list talker, laid end to end in a 1.6 s window, over a stretch of one FSD50K clip whose Freesound licence is CC0 1.0, scaled to the stated SNR and peak-normalised.

| file | speech (Speech Commands v2, CC BY 4.0) | noise (FSD50K, CC0 1.0) | SNR |
|---|---|---|---|
| `command.wav` | talker `f9643d42`: `up/f9643d42_nohash_0.wav`, `bird/f9643d42_nohash_0.wav`, `left/f9643d42_nohash_1.wav` | Freesound 340687, "JCB_Moving.wav" by mickyman5000, from sample 122,015 at 16 kHz | 11.03 dB |
| `command_hard.wav` | talker `e49428d9`: `down/e49428d9_nohash_2.wav`, `dog/e49428d9_nohash_0.wav`, `forward/e49428d9_nohash_3.wav` | Freesound 125326, "camera flash charge.wav" by adeluc4, from sample 61,966 at 16 kHz | 12.58 dB |

Speech Commands v2 is by Pete Warden (Google), released under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The FSD50K noise clips are public-domain dedications under CC0 1.0 and carry no attribution requirement; the uploaders are named above as a courtesy.
