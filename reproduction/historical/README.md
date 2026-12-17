# Historical acoustic work

`compare_violence.py` preserves the actual final-focus extraction and original
comparison plotting implementation. Its only portability adaptations are
explicit external metadata via `--source`, packaged measurement input paths,
and a default output under ignored `build/`. It can redraw without audio:

```sh
python reproduction/historical/compare_violence.py --redraw --output-dir build/old-focus-layout
```

The earlier exploratory full-utterance extractor used pYIN at 16 kHz,
2,048-sample frames, 80-sample hops, and 60–500 Hz, with RMS in 512-sample
frames. Those settings are **not** the final figure settings. The original extractor
is retained as `prepare_acoustics_2048.py`, adapted to explicit external inputs
instead of local personal paths. It is not the final-paper reproduction command:

```sh
python reproduction/historical/prepare_acoustics_2048.py \
  --metadata /path/to/campaign-export.zip --specs /path/to/audio-specs.json \
  --out build/historical-acoustics
```

The external specs file is an array of objects containing `pair_id`,
`speaker_id`, `label`, and `audio_path`; corresponding annotations and expected
audio hashes come from the external metadata. The output includes selected
metadata and local audio paths, so it belongs in ignored build storage. The final saved example curves use 1,024-sample frames
and 75–500 Hz; their plotted numeric arrays are included separately.

The final question-contour standalone intermediate extraction command was
not found in the recovered files. `../extract_example_acoustics.py` openly
implements the documented final settings for external audio; it does not
claim to be a recovered historical execution script.
