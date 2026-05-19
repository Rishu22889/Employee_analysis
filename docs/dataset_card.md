# Dataset Card: IBM HR Analytics Employee Attrition & Performance

## Source
- Dataset: IBM HR Analytics Employee Attrition and Performance
- Provided file: `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- Rows: 1,470
- Columns: 35

## Target Variables
- Attrition (`Yes` / `No`) for classification
- PerformanceRating (`3` / `4` values in this dataset) for regression

## Important Notes
- Class imbalance exists for attrition (~16.12% attrition)
- No null values in raw data
- Constant fields (`EmployeeCount`, `Over18`, `StandardHours`) removed for modeling
- `EmployeeNumber` treated as an ID and excluded from predictive features
- Synthetic monthly timeline is generated for trend visualizations because source is a snapshot dataset
