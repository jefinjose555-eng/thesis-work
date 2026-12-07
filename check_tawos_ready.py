import csv
import sys
from collections import Counter
from pathlib import Path

limit = sys.maxsize
while True:
    try:
        csv.field_size_limit(limit)
        break
    except OverflowError:
        limit //= 10

out_dir = Path(r"C:\thesis code\tawos_extracted")
tasks_path = out_dir / "tawos_tasks_and_links.csv"
logs_path = out_dir / "tawos_changelog_sample.csv"

total_issues = 0
span_gt_zero = 0
spent_gt_zero = 0
est_present = 0
linked_present = 0

with tasks_path.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        total_issues += 1
        try:
            if float(row.get("span_hours") or 0) > 0:
                span_gt_zero += 1
        except ValueError:
            pass
        try:
            if float(row.get("timespent_hours") or 0) > 0:
                spent_gt_zero += 1
        except ValueError:
            pass
        if (row.get("timeestimate_hours") or "").strip() != "":
            est_present += 1
        if (row.get("linked_keys") or "").strip() != "":
            linked_present += 1

field_counts = Counter()
sample_links = []

with logs_path.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        fname = (row.get("field_name") or "").strip()
        field_counts[fname] += 1
        if fname.lower() == "link" and len(sample_links) < 10:
            sample_links.append((row.get("issue_id"), row.get("from_val"), row.get("to_val")))

print("Total unique issues:", total_issues)
print("Issues with span_hours > 0:", span_gt_zero)
print("Issues with timespent_hours > 0:", spent_gt_zero)
print("Issues with timeestimate_hours present:", est_present)
print("Issues with linked_keys present:", linked_present)

print("\nTop field_name counts in sample:")
for k, v in field_counts.most_common(12):
    print(f"  {k}: {v}")

print("\nSample Link rows (issue_id | from_val | to_val):")
for item in sample_links:
    print(" ", item)