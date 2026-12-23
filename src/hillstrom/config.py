"""Load the project settings in config.yaml."""

import yaml

from hillstrom.paths import CONFIG_FILE


def load_config():
    """Return config.yaml as a dictionary, e.g. load_config()["alpha"]."""
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)
