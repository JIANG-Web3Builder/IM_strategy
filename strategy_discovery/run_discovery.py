from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy_discovery.pipeline import run_discovery


def main():
    parser = argparse.ArgumentParser(description="Run IM 1m + ML assisted strategy discovery.")
    parser.add_argument("--config", default="strategy_discovery/configs/discovery.yml")
    args = parser.parse_args()
    summary = run_discovery(args.config)
    print("Discovery complete")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

