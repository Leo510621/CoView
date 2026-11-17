"""Set the builder's data.val_batch_size and pin it in the config test.

usage: apply_val_batch.py <k> <source-root>
"""
import sys
from pathlib import Path

k, source = int(sys.argv[1]), Path(sys.argv[2])
config = source / "src/coview_verl/config.py"
test = source / "tests/test_verl_config.py"

old = '        "data.val_batch_size": 1,\n'
new = ('        # One generate call (vLLM wake + LoRA weight sync, ~10-12 s) per val batch;\n'
       f'        # {k} questions per call scored identically to 1 on the 80-question pass\n'
       '        # (valbs-20261111 measurement against the batch-1 gate validation).\n'
       f'        "data.val_batch_size": {k},\n')
text = config.read_text()
assert text.count(old) == 1, "builder anchor not found exactly once"
config.write_text(text.replace(old, new))

old_t = '        self.assertFalse(cfg["trainer.val_before_train"])\n'
new_t = old_t + f'        self.assertEqual(cfg["data.val_batch_size"], {k})\n'
text = test.read_text()
assert text.count(old_t) == 1, "test anchor not found exactly once"
test.write_text(text.replace(old_t, new_t))
print("applied val_batch_size", k)
