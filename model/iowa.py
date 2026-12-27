"""Compatibility entrypoint for the current seventeen-stage model API."""
from .api import IowaModel, load, predict, save_family_indexes, stage_at_day
from .cli import main

if __name__ == '__main__':
    main()
