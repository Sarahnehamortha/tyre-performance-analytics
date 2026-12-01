"""Small EDA script that prints a summary and saves a few plots."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
ROOT = Path(__file__).resolve().parents[1]


def run():
    data = ROOT / "data/raw/tyre_data.csv"
    if not data.exists():
        from src.data_generation import generate_data
        data.parent.mkdir(parents=True, exist_ok=True)
        generate_data().to_csv(data, index=False)

    df = pd.read_csv(data)
    out = ROOT / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)

    print("Shape:", df.shape)
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nSummary:")
    print(df.describe(include="all").transpose())

    plt.hist(df.remaining_tread_mm, bins=30)
    plt.title("Remaining tread depth distribution")
    plt.xlabel("Remaining tread depth (mm)")
    plt.tight_layout()
    plt.savefig(out / "tread_distribution.png")
    plt.close()

    sns.boxplot(data=df, x="road_type", y="remaining_tread_mm")
    plt.title("Tread depth by road type")
    plt.tight_layout()
    plt.savefig(out / "road_tread_boxplot.png")
    plt.close()

    sns.scatterplot(
        data=df,
        x="distance_travelled_km",
        y="remaining_tread_mm",
        hue="vehicle_type",
        alpha=0.5,
    )
    plt.title("Distance vs remaining tread")
    plt.tight_layout()
    plt.savefig(out / "distance_tread.png")
    plt.close()

    numeric = df.select_dtypes("number")
    sns.heatmap(numeric.corr(), annot=False, cmap="coolwarm", center=0)
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(out / "correlation.png")
    plt.close()

    print("Plots written to reports/figures/")


if __name__ == "__main__":
    run()
