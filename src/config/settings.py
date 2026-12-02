import yaml
from pathlib import Path

def load_config():
    config_path = Path(__file__).resolve().parent.parent.parent / "src" / "config" / "config.yaml"
    if not config_path.exists():
        config_path = Path("src/config/config.yaml")
        
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()