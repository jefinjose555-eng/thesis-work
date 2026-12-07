import csv
import re
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

zip_path = Path(r"C:\thesis code\tawos_raw\TAWOS.sql.zip")
out_dir = Path(r"C:\thesis code\tawos_extracted")
out_dir.mkdir(parents=True, exist_ok=True)

MAX_TUPLES = 250_000  # Adjust higher once verified


def parse_sql_tuple(tuple_str: str):
    """Parse one comma-separated SQL tuple (without outer parentheses) respecting quotes and escapes."""
    fields = []
    cur = []
    in_quotes = False
    escape = False
    i = 0
    n = len(tuple_str)

    while i < n:
        ch = tuple_str[i]
        if escape:
            cur.append(ch)
            escape = False
        elif ch == "\\" and in_quotes:
            escape = True
            cur.append(ch)
        elif ch == "'":
            if in_quotes and i + 1 < n and tuple_str[i + 1] == "'":
                cur.append("'")
                i += 1
            else:
                in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            val = "".join(cur).strip()
            fields.append(None if val.upper() == "NULL" else val)
            cur = []
        else:
            cur.append(ch)
        i += 1

    val = "".join(cur).strip()
    fields.append(None if val.upper() == "NULL" else val)
    return fields


def stream_changelog_tuples(path: Path, max_tuples: int):
    in_changelog_insert = False
    in_quotes = False
    escape = False
    paren_depth = 0
    tuple_chars = []
    count = 0

    with zipfile.ZipFile(path, "r") as zf:
        member = next((i.filename for i in zf.infolist() if not i.is_dir()), zf.infolist()[0].filename)
        with zf.open(member, "r") as raw:
            buf = ""
            while count < max_tuples:
                chunk = raw.read(65536)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")

                idx = 0
                while idx < len(buf) and count < max_tuples:
                    if not in_changelog_insert:
                        m = re.search(r"INSERT\s+(?:IGNORE\s+)?INTO\s+[`\"]?Change_Log[`\"]?\s+VALUES\s*", buf[idx:], re.IGNORECASE)
                        if m:
                            idx += m.end()
                            in_changelog_insert = True
                            in_quotes = False
                            escape = False
                            paren_depth = 0
                            tuple_chars = []
                        else:
                            # Keep tail in case keyword spans chunk boundary
                            keep = min(len(buf), 128)
                            idx = len(buf) - keep
                            break
                    else:
                        ch = buf[idx]
                        if escape:
                            if paren_depth >= 1:
                                tuple_chars.append(ch)
                            escape = False
                        elif ch == "\\" and in_quotes:
                            if paren_depth >= 1:
                                tuple_chars.append(ch)
                            escape = True
                        elif ch == "'":
                            if paren_depth >= 1:
                                tuple_chars.append(ch)
                            if in_quotes and idx + 1 < len(buf) and buf[idx + 1] == "'":
                                tuple_chars.append("'")
                                idx += 1
                            else:
                                in_quotes = not in_quotes
                        elif not in_quotes:
                            if ch == "(":
                                paren_depth += 1
                                if paren_depth > 1:
                                    tuple_chars.append(ch)
                            elif ch == ")":
                                if paren_depth == 1:
                                    raw_tuple = "".join(tuple_chars)
                                    tuple_chars = []
                                    paren_depth = 0
                                    parsed = parse_sql_tuple(raw_tuple)
                                    if len(parsed) == 10:
                                        count += 1
                                        yield parsed
                                elif paren_depth > 1:
                                    tuple_chars.append(ch)
                                    paren_depth -= 1
                            elif ch == ";" and paren_depth == 0:
                                in_changelog_insert = False
                            else:
                                if paren_depth >= 1:
                                    tuple_chars.append(ch)
                        else:
                            if paren_depth >= 1:
                                tuple_chars.append(ch)
                        idx += 1

                buf = buf[idx:]


def parse_dt(ts: str | None):
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(ts.strip(), fmt)
        except ValueError:
            continue
    return None


raw_rows_path = out_dir / "tawos_changelog_sample.csv"
tasks_path = out_dir / "tawos_tasks_and_links.csv"

issue_stats = defaultdict(lambda: {
    "min_dt": None,
    "max_dt": None,
    "event_count": 0,
    "status_changes": 0,
    "timespent_sec": 0.0,
    "timeestimate_last_sec": None,
    "links": set(),
})

extracted = 0
with raw_rows_path.open("w", newline="", encoding="utf-8") as f_raw:
    writer = csv.writer(f_raw)
    writer.writerow(["change_id", "field_name", "from_val", "to_val", "changed_at", "author_id", "issue_id"])

    for row in stream_changelog_tuples(zip_path, MAX_TUPLES):
        change_id, field_name, _from_id, _to_id, from_val, to_val, _field_type, changed_at, author_id, issue_id = row
        if not issue_id:
            continue

        extracted += 1
        writer.writerow([change_id, field_name, from_val, to_val, changed_at, author_id, issue_id])

        st = issue_stats[issue_id]
        st["event_count"] += 1

        dt = parse_dt(changed_at)
        if dt:
            if st["min_dt"] is None or dt < st["min_dt"]:
                st["min_dt"] = dt
            if st["max_dt"] is None or dt > st["max_dt"]:
                st["max_dt"] = dt

        fname = (field_name or "").strip().lower()
        if fname == "status":
            st["status_changes"] += 1
        elif fname == "timespent" and to_val:
            try:
                st["timespent_sec"] += float(to_val)
            except ValueError:
                pass
        elif fname == "timeestimate" and to_val:
            try:
                st["timeestimate_last_sec"] = float(to_val)
            except ValueError:
                pass
        elif fname == "link":
            text = f"{from_val or ''} {to_val or ''}"
            refs = re.findall(r"\b[A-Z][A-Z0-9_]+-\d+\b", text)
            st["links"].update(refs)

with tasks_path.open("w", newline="", encoding="utf-8") as f_tasks:
    tw = csv.writer(f_tasks)
    tw.writerow([
        "issue_id",
        "event_count",
        "status_changes",
        "span_hours",
        "timespent_hours",
        "timeestimate_hours",
        "linked_keys",
    ])
    for issue_id, st in issue_stats.items():
        span_hours = ""
        if st["min_dt"] and st["max_dt"]:
            span_hours = round((st["max_dt"] - st["min_dt"]).total_seconds() / 3600.0, 4)
        timespent_hours = round(st["timespent_sec"] / 3600.0, 4) if st["timespent_sec"] else ""
        est_hours = round(st["timeestimate_last_sec"] / 3600.0, 4) if st["timeestimate_last_sec"] is not None else ""
        tw.writerow([
            issue_id,
            st["event_count"],
            st["status_changes"],
            span_hours,
            timespent_hours,
            est_hours,
            ";".join(sorted(st["links"])),
        ])

print(f"Extracted {extracted} valid Change_Log tuples across {len(issue_stats)} unique issues.")
print(f"Saved:\n  - {raw_rows_path}\n  - {tasks_path}")