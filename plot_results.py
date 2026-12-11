"""Plot a saved run using the current local plotting source."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from network_models.plotting import main


if __name__ == "__main__":
    raise SystemExit(main(command=[sys.executable, *sys.argv]))
