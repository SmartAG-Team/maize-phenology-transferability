"""Canonical data categories and explicit resolution of frozen historical paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
PHEN_OB = DATA / 'phen_ob'
WEATHER = DATA / 'weather'
RAW = DATA / 'raw'
SIMULATION_RESULTS = DATA / 'simulation_results'
OTHER = DATA / 'other'
CATEGORIES = ('phen_ob', 'weather', 'raw', 'simulation_results', 'other')
CURRENT_RELEASE = 'iowa_beta_qc_20261029'


def relocated_relative(path):
    """Translate one repository-relative historical path, without filesystem IO."""
    path = Path(path)
    parts = path.parts
    if len(parts) < 2 or parts[0] != 'data':
        return path
    category, rest = parts[1], parts[2:]
    if category in ['results','simulation_results'] and len(rest)>=2 and rest[0]==CURRENT_RELEASE and rest[1]=='paper':
        return Path('paper',*rest[2:])
    if category in CATEGORIES:
        return path
    if category == 'results':
        if len(rest) >= 2 and rest[1] == 'data':
            destination = 'weather' if len(rest) >= 3 and rest[2] == 'native_inputs.npz' else 'phen_ob'
            return Path('data', destination, rest[0], *rest[2:])
        if len(rest) >= 2 and rest[1] == 'weather':
            return Path('data', 'weather', rest[0], *rest[2:])
        return Path('data', 'simulation_results', *rest)
    if category == 'derived':
        if rest and rest[0] == 'europe_en_zones':
            return Path('data', 'other', 'environmental_zones', *rest[1:])
        return Path('data', 'phen_ob', *rest)
    if category == 'study_dataset':
        destination = 'weather' if rest and rest[0] == 'native_inputs.npz' else 'phen_ob'
        return Path('data', destination, 'study_dataset', *rest)
    if category == 'evidence' and rest and rest[0] in ['weather', 'climate']:
        return Path('data', 'weather', 'evidence', *rest)
    return Path('data', 'other', category, *rest)


def resolve_legacy_path(path):
    """Resolve recorded old locations; paths outside this repository stay local."""
    path = Path(path)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        return path
    return ROOT / relocated_relative(relative)


def _experiment(base):
    base = resolve_legacy_path(base)
    if base.parent in [SIMULATION_RESULTS, PHEN_OB, WEATHER]:
        return base.name
    return None


def observation_directory(base):
    """Prepared observation tables; external prepared releases keep base/data/."""
    experiment = _experiment(base)
    return PHEN_OB / experiment if experiment else Path(base) / 'data'


def release_directory(base):
    experiment = _experiment(base)
    return SIMULATION_RESULTS / experiment if experiment else resolve_legacy_path(base)


def weather_directory(base):
    experiment = _experiment(base)
    return WEATHER / experiment if experiment else Path(base) / 'weather'


def paper_directory(base):
    base=release_directory(base)
    if base in [SIMULATION_RESULTS/CURRENT_RELEASE,ROOT/'paper']:
        return ROOT/'paper'
    return base/'paper'


def dataset_file(base, name):
    name = Path(name)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError('A dataset-relative input name is required')
    if _experiment(base) and name == Path('native_inputs.npz'):
        return weather_directory(base) / name
    if name == Path('native_inputs.npz'):
        local = observation_directory(base) / name
        weather = weather_directory(base) / name
        if not local.exists() and local.parent.resolve()==PHEN_OB/CURRENT_RELEASE:
            return WEATHER/CURRENT_RELEASE/name
        if not local.exists() and weather.exists():
            return weather
    return observation_directory(base) / name


def dataset_files(base):
    """All prepared inputs, including the separately stored native weather NPZ."""
    files = list(observation_directory(base).iterdir())
    weather = dataset_file(base, 'native_inputs.npz')
    if weather.exists() and weather not in files:
        files.append(weather)
    return files
