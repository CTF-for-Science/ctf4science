import argparse

from ctf4science.windowed_runner import run_test

from rc_3r2c import RC3R2C


def main(config_path: str) -> None:
    """Fit and evaluate. The options after the config (see ctf4science/windowed_runner.py) are read by run_test."""
    run_test(config_path, RC3R2C)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="Path to the configuration file.")
    main(parser.parse_known_args()[0].config)
