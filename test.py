#!/usr/bin/env python3
"""Quick connectivity + smoke test for Milvus (standalone).

Default: MILVUS_HOST=47.112.29.195  MILVUS_PORT=19530

  pip install pymilvus
  python test.py

Override:
  MILVUS_HOST=x.x.x.x MILVUS_PORT=19530 python test.py

Note: Docker "unhealthy" only reflects container healthcheck; gRPC :19530
may still work if exposed and allowed by firewall/security group.
"""

from __future__ import annotations

import os
import sys

COLLECTION = os.getenv("MILVUS_TEST_COLLECTION", "hello_milvus_smoke")


def main() -> int:
    host = os.getenv("MILVUS_HOST", "47.112.29.195")
    port = os.getenv("MILVUS_PORT", "19530")

    try:
        from pymilvus import (
            Collection,
            CollectionSchema,
            DataType,
            FieldSchema,
            connections,
            utility,
        )
    except ImportError:
        print("Install pymilvus: pip install pymilvus", file=sys.stderr)
        return 1

    print(f"Connecting to Milvus {host}:{port} ...")
    try:
        connections.connect(alias="default", host=host, port=port, timeout=30)
    except Exception as e:
        print(f"CONNECT FAILED: {e}", file=sys.stderr)
        print(
            "Check: cloud security group opens TCP 19530, Milvus listening, "
            "docker -p 19530:19530 published.",
            file=sys.stderr,
        )
        return 2

    try:
        print(f"Server version: {utility.get_server_version()}")
        cols = utility.list_collections()
        preview = cols[:10]
        more = "..." if len(cols) > 10 else ""
        print(f"Existing collections ({len(cols)}): {preview}{more}")

        dim = 4
        if utility.has_collection(COLLECTION):
            utility.drop_collection(COLLECTION)

        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ]
        schema = CollectionSchema(fields, description="smoke test")
        coll = Collection(COLLECTION, schema)

        # insert: list of columns; one column "embedding", one row
        coll.insert([[[0.1, 0.2, 0.3, 0.4]]])
        coll.flush()

        coll.create_index(
            field_name="embedding",
            index_params={"metric_type": "L2", "index_type": "FLAT", "params": {}},
        )
        coll.load()

        results = coll.search(
            data=[[0.1, 0.2, 0.3, 0.4]],
            anns_field="embedding",
            param={"metric_type": "L2", "params": {}},
            limit=1,
            output_fields=[],
        )
        print(f"Search ok, hits: {len(results[0])}")
        if results[0]:
            hit = results[0][0]
            print(f"  top id={hit.id}, distance={hit.distance}")

        utility.drop_collection(COLLECTION)
        print("Smoke test PASSED (insert + search + drop).")
        return 0
    except Exception as e:
        print(f"MILVUS ERROR: {e}", file=sys.stderr)
        return 3
    finally:
        try:
            connections.disconnect("default")
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
