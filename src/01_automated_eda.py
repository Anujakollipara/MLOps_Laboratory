
import sys
sys.path.append("src")

from common import load_dataset
from ydata_profiling import ProfileReport

df, target = load_dataset()

profile = ProfileReport(
    df,
    title="E-commerce Automated EDA Report",
    explorative=True
)

profile.to_file("reports/EDA_Report.html")

print("Automated EDA report generated.")

print("Location: reports/EDA_Report.html")
