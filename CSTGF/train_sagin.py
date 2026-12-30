"""Train the five pairs of temporal and graph readouts used in the transfer study."""
import argparse
import sys

sys.dont_write_bytecode = True
from run_sagin import ROOT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    run("code/transfer_fits.py")
    print("Learned parameters:", output / "transfer_fits.npz")


if __name__ == "__main__":
    main()
