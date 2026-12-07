import sqlite3
from contextlib import closing

from dwfraud import anomaly_detection, config, fraud_detection, risk_scores, segmentation
from dwfraud.run_all import write_back


def test_all_olap_queries_run_and_return_rows(warehouse, feats):
    db, _ = warehouse
    _, proba, _ = fraud_detection.run(feats)
    flags, _ = anomaly_detection.run(feats)
    segs, _ = segmentation.run(feats)
    write_back(db, feats, proba, flags, segs, risk_scores.run(feats, proba, flags))

    statements = [s for s in config.OLAP_SQL.read_text(encoding="utf-8").split(";")
                  if any(line.strip() and not line.strip().startswith("--") for line in s.splitlines())]
    assert len(statements) == 7
    with closing(sqlite3.connect(db)) as conn:
        for sql in statements:
            assert conn.execute(sql).fetchall(), sql[:80]
