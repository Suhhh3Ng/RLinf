.. This file is a reusable include, not a standalone page.
   Shared by agentic recipes that train or evaluate on DAPO-Math-17k.

Download `DAPO-Math-17k <https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k>`__ and convert the Parquet file to ``./DAPO-17K.jsonl``:

.. code-block:: bash

   hf download BytedTsinghua-SIA/DAPO-Math-17k data/dapo-math-17k.parquet \
     --repo-type dataset --local-dir ./DAPO-Math-17k
   python - <<'PY' > DAPO-17K.jsonl
   import json
   import pyarrow.parquet as pq

   for batch in pq.ParquetFile("DAPO-Math-17k/data/dapo-math-17k.parquet").iter_batches():
       for row in batch.to_pylist():
           print(json.dumps(row, ensure_ascii=False))
   PY
