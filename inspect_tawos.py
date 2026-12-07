import re
import zipfile
from pathlib import Path

base_dir = Path(r"C:\thesis code")
candidates = [
    p for p in base_dir.rglob("*")
    if p.is_file() and "tawos" in p.name.lower() and p.suffix.lower() != ".py"
]
print("Found TAWOS files:", [str(p) for p in candidates])

if not candidates:
    raise FileNotFoundError(f"No TAWOS data file found under {base_dir}")

sql_path = candidates[0]
print("Inspecting archive:", sql_path)


def iter_zip_chunks(zip_path: Path, chunk_size: int = 65536):
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        print("Archive members:", [(i.filename, round(i.file_size / (1024 * 1024), 1), "MB") for i in infos])
        member = next((i.filename for i in infos if not i.is_dir()), infos[0].filename)
        with zf.open(member, "r") as raw:
            while True:
                b = raw.read(chunk_size)
                if not b:
                    break
                yield b.decode("utf-8", errors="replace")


seen_tables = set()
buf = ""
total_mb = 0.0

for chunk in iter_zip_chunks(sql_path):
    total_mb += len(chunk.encode("utf-8", errors="ignore")) / (1024 * 1024)
    buf += chunk

    for m in re.finditer(
        r"(CREATE TABLE\s+(?:IF NOT EXISTS\s+)?|INSERT INTO\s+)[`\"\[]?(\w+)[`\"\]]?([^\n;]{0,200})",
        buf,
        re.IGNORECASE,
    ):
        stmt_type = m.group(1).strip().split()[0].upper()
        tbl = m.group(2)
        key = (stmt_type, tbl)
        if key not in seen_tables:
            seen_tables.add(key)
            print(f"[{total_mb:.1f} MB] {stmt_type} {tbl} -> {m.group(3).strip()}")

    buf = buf[-4096:]
    if total_mb > 250:
        print(f"Stopped scan at {total_mb:.1f} MB.")
        break