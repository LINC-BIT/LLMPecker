"""Compatibility entry point for scripts/run_experiment.py."""

if __package__:
    from .run_experiment import main
else:
    from run_experiment import main


if __name__ == "__main__":
    main()
