"""Run every test_* function:  python -m tests   (pytest also works)."""
import importlib
import pkgutil
import sys
import traceback
from pathlib import Path

failed = passed = 0
for module in pkgutil.iter_modules([str(Path(__file__).parent)]):
    if not module.name.startswith('test_'):
        continue
    mod = importlib.import_module(f'tests.{module.name}')
    for name in dir(mod):
        if name.startswith('test_'):
            try:
                getattr(mod, name)()
                passed += 1
                print(f'  ok    {module.name}.{name}')
            except Exception:
                failed += 1
                print(f'  FAIL  {module.name}.{name}')
                traceback.print_exc()
print(f'{passed} passed, {failed} failed')
sys.exit(1 if failed else 0)
