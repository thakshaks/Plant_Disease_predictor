from evidently import Report
from evidently.presets import DataDriftPreset
import pandas as pd

reference_df = pd.read_csv("E:/P2/Python/Plant_Dataset/reports/validation_results_ref_2.csv")
current_df = pd.read_csv("E:/P2/Python/Plant_Dataset/reports/validation_results.csv")

drift_cols = [
    "predicted_class",
    "confidence",
    "top2_margin",
    "is_correct",
    "below_threshold",
    "needs_review",
]

report = Report([DataDriftPreset()])
evaluation = report.run(
    current_data=current_df[drift_cols],
    reference_data=reference_df[drift_cols],
)

# Save visual HTML report to disk
evaluation.save_html("E:/P2/Python/Plant_Dataset/reports/drift_report.html")