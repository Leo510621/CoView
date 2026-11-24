# CPU test fixture

`method.json` configures the CPU mapping tests. It uses synthetic paths and episode IDs, a loopback selector named `qwen32b`, and zero selector charges. Tests create any writable artifacts in temporary directories.

The fixture schedules 1,200 synthetic questions followed by a second visit to the first 748. For a real run, start with the [method configuration](../../configs/phase2_v011_full1200_collab2.json) and supply the corresponding dataset.
