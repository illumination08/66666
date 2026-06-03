from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

__all__ = [
    'get_beijing_time_str',
    'create_experiment_folder',
]


def get_beijing_time_str() -> str:
    """Return a filesystem-safe UTC+8 timestamp string."""

    beijing_tz = timezone(timedelta(hours=8))
    current_time = datetime.now(beijing_tz)
    return current_time.strftime('%Y-%m-%d_%H-%M-%S')


def create_experiment_folder(base_dir: str = 'figures') -> str:
    """Create and return a unique timestamped experiment directory."""

    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        print(f'Created base directory: {base_dir}')

    time_str = get_beijing_time_str()
    experiment_dir = os.path.join(base_dir, time_str)

    if os.path.exists(experiment_dir):
        counter = 1
        while os.path.exists(f'{experiment_dir}_{counter}'):
            counter += 1
        experiment_dir = f'{experiment_dir}_{counter}'

    os.makedirs(experiment_dir)
    print(f'Created experiment directory: {experiment_dir}')
    return experiment_dir
