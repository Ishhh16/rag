import csv
import os
from datetime import datetime

LOG_FILE = "logs.csv"

def log_interaction(
    query,
    answer,
    similarity,
    status,
    correction_used,
    sources
):

    file_exists = os.path.isfile(LOG_FILE)

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "timestamp",
                "query",
                "answer",
                "similarity",
                "status",
                "correction_used",
                "sources"
            ])

        writer.writerow([
            datetime.now(),
            query,
            answer,
            similarity,
            status,
            correction_used,
            sources
        ])