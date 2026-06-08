from __future__ import annotations

import pandas as pd
import typer

from ielts_essay_scoring.data.cleaning import light_clean_text
from ielts_essay_scoring.data.label_normalization import normalize_band


app = typer.Typer()


@app.command()
def main(input_csv: str, output_csv: str) -> None:
    df = pd.read_csv(input_csv)
    df["prompt"] = df["prompt"].map(light_clean_text)
    df["essay"] = df["essay"].map(light_clean_text)
    df["band"] = df["band"].map(normalize_band)
    df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    app()

