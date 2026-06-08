from pathlib import Path

from cir_project.pipeline import run_competition_pipeline, run_pipeline
from cir_project.visualization import save_diagnostic_plots


def main() -> None:
    train_path = Path(r"c:\Users\hp\Downloads\train_data.csv")
    test_path = Path(r"c:\Users\hp\Downloads\test_data.csv")
    test_3m_path = Path(r"c:\Users\hp\Downloads\test_data_3M.csv")
    if train_path.exists() and test_path.exists() and test_3m_path.exists():
        result = run_competition_pipeline(train_path, test_path, test_3m_path)
        print(result.summary())
        files = save_diagnostic_plots(result)
        print("\nSaved graphs:")
        for file in files:
            print(file)
        return

    dataset_path = Path("data") / "train.csv"
    if dataset_path.exists():
        result = run_pipeline(dataset_path)
        print(result.summary())
        files = save_diagnostic_plots(result)
        print("\nSaved graphs:")
        for file in files:
            print(file)
    else:
        print(
            "No dataset found at data/train.csv yet. "
            "The CIR pipeline is ready; add the training CSV to start calibration."
        )


if __name__ == "__main__":
    main()
