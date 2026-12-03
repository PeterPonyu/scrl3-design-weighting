"""Tabulate the public IV4 harvest libraries against expression annotations.

Pass the GEO GSM4185643 metadata.txt.gz as the only argument. The output records
aggregate counts. Library names identify tubes. Gate fractions require a separate
sort record and cannot be recovered from the table.
"""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main(path):
    libraries = defaultdict(Counter)
    days, mice = set(), set()
    rows = 0
    with gzip.open(path, "rt") as source:
        for r in csv.DictReader(source, delimiter="\t"):
            rows += 1
            if r["Library"].startswith("IV4_"):
                libraries[r["Library"]][r["Cell type annotation"]] += 1
                days.add(r["Time point"])
                mice.add(r["Recipient mouse"])
    assert mice == {"IV4"} and days == {"9"}
    expected = {"IV4_Ebm", "IV4_Esp", "IV4_Mo", "IV4_Neu", "IV4_Rest_1", "IV4_Rest_2"}
    assert set(libraries) == expected
    totals = {lib: sum(counts.values()) for lib, counts in libraries.items()}
    print(json.dumps(dict(accession="GSM4185643", metadata_file=path.name,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          all_rows=rows, harvest="IV4 at day 9", harvest_rows=sum(totals.values()),
                          library_totals=totals, annotations_by_library=libraries), indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
