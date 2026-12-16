"""Run Marius Binner's submission-337501 estimator (MIT) with a component switched off, on one of our nets.

Copies the override and source-patch logic of his ablation/ablate.py (variants 'base' and 'all_learned_off') and its setup call; nothing is retrained.
usage: marius_variant_runner.py FOLDER VARIANT NET.npz OUT.npy       FOLDER = .../submission-337501 (the byte-for-byte submitted folder)
"""
import importlib.util, os, sys
import numpy as np
import flopscope as flops
import flopscope.numpy as fnp
from whestbench.domain import MLP
from whestbench.sdk import SetupContext
FOLDER, VARIANT, NET, OUT = sys.argv[1:5]
sys.dont_write_bytecode = True
OVERRIDES = {'base': {}, 'all_learned_off': {'r8_output_scale': [0.0, 0.0, 0.0], 'k21_slot_v2e_lambda': 0.0, 'joint_amplitude': 0.0}}
GEO = ('dscale = _ops5_pub_concatenate([4.0 / rw, _ops5_pub_asarray([4.0 / float(width)], dtype=fnp.float32), milli4, milli4, milli4])[None, :]',
       'dscale = 0.0 * _ops5_pub_concatenate([4.0 / rw, _ops5_pub_asarray([4.0 / float(width)], dtype=fnp.float32), milli4, milli4, milli4])[None, :]')
SRC_PATCH = {'base': [], 'all_learned_off': [GEO]}
src_path = os.path.join(FOLDER, 'estimator.py')
spec = importlib.util.spec_from_file_location('est_' + VARIANT, src_path); m = importlib.util.module_from_spec(spec)
if SRC_PATCH[VARIANT]:
    src = open(src_path).read()
    for old, new in SRC_PATCH[VARIANT]:
        assert src.count(old) >= 1, old
        src = src.replace(old, new)
    m.__file__ = src_path; sys.modules[spec.name] = m
    exec(compile(src, src_path, 'exec'), m.__dict__)
else:
    spec.loader.exec_module(m)
for k, v in OVERRIDES[VARIANT].items():
    entry = m.PARAMETER_REGISTRY[k]; entry['default'] = v
    if 'allowed' in entry and entry['allowed'] is not None and v not in entry['allowed']: entry['allowed'] = list(entry['allowed']) + [v]
z = np.load(NET); D = sum(1 for k in z.files if k.startswith('w') and k[1:].isdigit()); n = z['w0'].shape[0]
E = m.Estimator()
with flops.BudgetContext(flop_budget=2 ** 41, quiet=True):
    E.setup(SetupContext(width=n, depth=D, flop_budget=2 ** 41, seed=0, api_version='v2-phase2', submission_dir=FOLDER))
with flops.BudgetContext(flop_budget=2 ** 41, quiet=True):
    mlp = MLP(width=n, depth=D, seed=12345, weights=[fnp.array(z[f'w{l}'].astype(np.float32)) for l in range(D)])
with flops.BudgetContext(flop_budget=2 ** 41, quiet=True) as b:
    pred = E.predict(mlp, 2 ** 41)
    vals = np.asarray(pred.tolist() if hasattr(pred, 'tolist') else pred, dtype=np.float64)
np.save(OUT, vals); print(NET, VARIANT, 'cb', b.flops_used / 2 ** 41, 'finite', bool(np.isfinite(vals).all()))
