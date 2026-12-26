# Car Dataset Exploratory Data Analysis

## Project overview
This project explores a Kaggle Cars dataset with Python, Pandas, NumPy, Matplotlib, and Seaborn. It studies vehicle attributes and their associations with manufacturer suggested retail price (MSRP). It is an exploratory data analysis project, not a deployed price-prediction model.

## Dataset
The notebook's saved outputs show an original dataset of 11,914 rows and 16 columns. The dataset includes make, model, model year, engine horsepower, cylinders, transmission, drive mode, fuel economy, and MSRP.

The notebook first checks `CARS_DATASET_PATH`, then `Cars_data.csv` in the working directory. Google Colab prompts for a CSV upload when neither is available. In local Python and CI, it downloads the public `CooperUnion/cardataset` dataset with KaggleHub and selects the CSV containing the expected columns. The raw CSV is not committed to this repository.

## Analysis workflow
1. Load and inspect the dataset and its data types.
2. Validate the expected source columns and flag suspicious non-positive values without silently deleting them.
3. Preserve the full 16-column source dataframe as `df_original`.
4. Remove six columns from the current charting scope: Engine Fuel Type, Market Category, Vehicle Style, Popularity, Number of Doors, and Vehicle Size.
5. Rename Engine HP to HP, Engine Cylinders to Cylinders, Driven_Wheels to Drive Mode, and MSRP to Price.
6. Remove exact duplicate rows from the focused 10-column analysis dataframe. This is not the same as removing duplicates from the original 16-column source data.
7. Remove rows with missing values for this exploratory analysis.
8. Review numeric distributions and potential outliers.
9. Compare vehicle counts and prices across selected categories.
10. Explore horsepower versus price and correlations among numeric variables.

## Recorded dataset counts
The following counts are from the notebook's recorded analysis outputs. The duplicate-removal count is calculated after reducing the dataframe to the 10 columns used in the charts. Re-run the notebook with the original CSV to reproduce the counts.

| Stage | Rows |
|---|---:|
| Original source dataset | 11,914 |
| Original full-row exact duplicates (16 columns) | 715 |
| Focused 10-column dataframe before deduplication | 11,914 |
| Focused dataframe after duplicate removal | 10,925 |
| Focused dataframe after missing-value removal | 10,827 |
| Separate HP/Price IQR sensitivity subset | 9,191 (saved historical output) |

Because six columns are removed before the analysis dataframe is deduplicated, two source rows that differ only in one of those excluded columns become duplicates in the focused analysis dataframe. The 989-row reduction in the focused dataframe must not be described as 989 full-source duplicate rows.

The IQR subset is a separate analytical view. The notebook calculates it using HP and Price only and preserves the cleaned `df` dataframe. The 9,191 count is a saved historical output, not a guarantee that every later source download will return the same count.

## Key findings from saved outputs
- Pearson correlation between HP and Price: approximately 0.660.
- Cylinders and Price: approximately 0.555.
- HP and Cylinders: approximately 0.788.
- Highway MPG and City MPG: approximately 0.841.
- Cylinders and City MPG: approximately -0.632.
- Cylinders and Highway MPG: approximately -0.612.

These are correlations in this dataset. They do not establish causation or represent the full car market.

## Outlier handling
The notebook applies the 1.5 × IQR rule to HP and Price only, then stores the filtered rows in a separate dataframe named `df2`. It does not overwrite the cleaned dataframe. Statistical outliers are review flags, not automatically invalid records. High prices and horsepower values can be valid for luxury and performance vehicles.

## Run the notebook
1. Clone or download this repository.
2. Install the packages in `requirements.txt`.
3. Optionally set `CARS_DATASET_PATH` or place `Cars_data.csv` in the working directory. Without a local file, KaggleHub downloads Kaggle dataset version 1 in local Python/CI; Google Colab prompts for upload. The generated manifest fingerprints the exact file used for each run.
4. Run `python -m pytest -q` to check the reusable data-quality helpers.
5. Open the notebook in Jupyter or Google Colab and run all cells.

## Limitations
- The dataset is a sample of vehicle listings/specifications, not a census of all vehicles or transactions.
- Dropping missing rows can introduce bias. A modelling workflow should compare this with imputation fitted on training data only.
- Removing statistical outliers changes the population being described. Use `df` for the primary EDA and `df2` only for sensitivity comparisons.
- Correlation does not imply causation. Vehicle make, model, age, and segment can influence observed relationships.
- The notebook does not train, validate, or deploy a machine-learning model. The project includes tested helpers for schema validation, suspicious-value flags, duplicate removal and IQR sensitivity filtering. GitHub Actions installs dependencies, runs unit tests, validates notebook syntax, executes the full notebook and uploads the executed artifact.

## Project structure
```text
Car---Dataset-----EDA/
├── Exploratory Data Analysis of Car Dataset.ipynb
├── Cars_data.csv  (provide locally; not committed)
├── src/
│   └── car_eda.py
├── tests/
│   └── test_car_eda.py
├── .github/workflows/notebook-validation.yml
├── requirements.txt
└── README.md
```

## GitHub Actions status

For the current workflow status and complete run history, see the [GitHub Actions page](https://github.com/krishankantpandey359-droid/Car---Dataset-----EDA/actions). The CI badge near the top of this README links to the project's configured workflow.

## GitHub Actions validation

Check the [GitHub Actions workflow history](https://github.com/krishankantpandey359-droid/Car---Dataset-----EDA/actions/workflows/notebook-validation.yml) for the latest run and its commit. A successful run confirms only the configured automated checks for that commit, not every manual or deployment feature.

## Internship dataset context

The working dataset used for this internship assignment was provided to me by the company during my internship. This describes how I received the data for the assignment. It does not claim that I created the underlying dataset or that the company was its original publisher. Any upstream public dataset source, attribution, and licence identified elsewhere in this README remain applicable. If the original publisher, licence, or redistribution rights are not documented, they remain unverified.
