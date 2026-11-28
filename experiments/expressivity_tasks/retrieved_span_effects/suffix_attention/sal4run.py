"""SAL-4 stage entry: rebind the SAL-1 machinery to SAL-4's registered
campaign constants, then run the proven driver unchanged."""

from . import sal4


def main():
    sal4.rebind()
    sal4.sal_run.main()


if __name__ == "__main__":
    main()
