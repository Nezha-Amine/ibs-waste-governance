# Live-sample layout

`manifest.json` is a JSON array of 40 objects. Each object has:

- `image`: CODD test-image filename (for example `plastic-1225.jpg`)
- `truth`: ground-truth material class
- `box`: axis-aligned ROI `[x1, y1, x2, y2]` used by the live detectors

The JPEG files are part of the third-party CODD corpus and are not
redistributed here. See the top-level README section "Running the
integrated live runs" for how to assemble a local sample folder:

```
<sample_dir>/
  manifest.json   (copy from this directory)
  images/
    <each filename listed in manifest.json>
```

`scripts/live_loop_v3.py` reads `manifest.json` from the sample root and
loads each file from `images/<image>`.
