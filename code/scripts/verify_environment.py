"""Verify dependency versions and current local scientific import origins."""
from pathlib import Path
import importlib
import importlib.metadata
import json
import platform
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT))


def main():
    packages = []
    for line in (ROOT / 'requirements.txt').read_text().splitlines():
        if '==' not in line:
            continue
        name, expected = line.split('==')
        actual = importlib.metadata.version(name)
        assert actual == expected, (name, expected, actual)
        packages.append(dict(name=name, version=actual))
    modules = []
    for name in ['model.linear_thermal.model', 'model.beta_thermal.model', 'model.random_forest.model',
            'model.mlp.model', 'model.transformer.model', 'simulation.calibration', 'simulation.validation',
            'observations.weather', 'publication.document_elements']:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(ROOT)
        modules.append(dict(module=name, path=str(path.relative_to(ROOT))))
    result = dict(complete=True, python=platform.python_version(), packages=packages,
        local_scientific_imports=modules, no_original_workspace_code_imported=True)
    (ROOT / 'outputs/environment_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
