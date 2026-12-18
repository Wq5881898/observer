# Deliberate allowlist: never collect the repository or user data wholesale.
import json
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).parent
stage = Path(os.environ['OBSERVER_BUILD_STAGE'])
icon = root / 'src/observer/observer.ico'
model_files = ['manifest.json', 'face_landmarker.task', 'pose_landmarker_lite.task',
               'efficientdet_lite0_int8.tflite', 'yolo/observer-phone-s304-e2b.onnx']
build_inputs = json.loads((stage / 'build-info.json').read_text(encoding='utf-8'))['inputs']
model_files.extend(name for name in (
    'yolo/phone-proposal-verifier.xml', 'yolo/phone-context-verifier.xml',
    'yolo/phone-context-negatives.npz',
    'yolo/phone-appearance.xml',
) if 'models/' + name in build_inputs)
datas = [(str(root / 'models' / name), str(Path('models') / Path(name).parent))
         for name in model_files]
datas += [(str(root / 'src/observer/default_config.json'), 'observer'),
          (str(icon), 'observer'),
          (str(stage / 'build-info.json'), '.'),
          (str(stage / 'licenses'), 'licenses')]
datas += collect_data_files('mediapipe')
datas += copy_metadata('mediapipe') + copy_metadata('onnxruntime')
a = Analysis([str(root / 'packaging/entry.py')],
    pathex=[str(root / 'src'), str(root / 'packaging')],
    binaries=collect_dynamic_libs('mediapipe') + collect_dynamic_libs('onnxruntime'),
    datas=datas, hiddenimports=['frozen_diagnostics', 'PySide6.QtNetwork', 'tzdata'],
    hookspath=[], runtime_hooks=[],
    excludes=['jax', 'jaxlib', 'torch', 'tensorflow', 'IPython', 'pytest'],
    hooksconfig={'matplotlib': {'backends': ['Agg']}}, noarchive=False)
pyz = PYZ(a.pure)
diagnostic = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Observer-diagnostic',
                 console=True, debug=False, strip=False, upx=False, icon=str(icon))
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Observer',
          console=False, debug=False, strip=False, upx=False, icon=str(icon))
COLLECT(diagnostic, gui, a.binaries, a.datas, name='Observer', strip=False, upx=False)
