# Databricks notebook source
# MAGIC %md
# MAGIC # airlab example: GPU smoke notebook
# MAGIC
# MAGIC A small notebook in Databricks source format (Workspace: ⋮ > Export > Source file), to try the
# MAGIC airlab workflow end to end. It runs interactively on serverless GPU compute too.
# MAGIC
# MAGIC ```
# MAGIC ./airlab init gpu-smoke --from utils/airlab/examples/gpu_smoke_notebook.py
# MAGIC ./airlab deps gpu-smoke --index-url <mirror>      # vendors `emoji` (not in the base env)
# MAGIC ./airlab check gpu-smoke -p <profile>
# MAGIC ./airlab run gpu-smoke -p <profile> --watch       # GPU_1xA10, about 10 minutes
# MAGIC ```
# MAGIC
# MAGIC Pass criteria: the log shows `AIRLAB_SMOKE_OK`, the vendored package imported from vendor/,
# MAGIC and `AIRLAB_NOTEBOOK_EXIT ok`.

# COMMAND ----------

# MAGIC %pip install emoji==2.15.0

# COMMAND ----------

dbutils.widgets.text("matrix_size", "4096")
dbutils.widgets.dropdown("dtype", "float16", ["float16", "float32"])
size = int(dbutils.widgets.get("matrix_size"))
dtype_name = dbutils.widgets.get("dtype")

# COMMAND ----------

# MAGIC %sh
# MAGIC nvidia-smi --query-gpu=name,memory.total --format=csv || echo "nvidia-smi not available"

# COMMAND ----------

import importlib.util
import time

import emoji

print("vendored emoji", emoji.__version__, "from", emoji.__file__)

result = {"size": size, "dtype": dtype_name, "torch": importlib.util.find_spec("torch") is not None}
if result["torch"]:
    import torch

    result["cuda"] = torch.cuda.is_available()
    if result["cuda"]:
        dtype = getattr(torch, dtype_name)
        a = torch.randn(size, size, device="cuda", dtype=dtype)
        b = torch.randn(size, size, device="cuda", dtype=dtype)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / 10
        result["device"] = torch.cuda.get_device_name(0)
        result["tflops"] = round(2 * size**3 / seconds / 1e12, 1)
display(result)

# COMMAND ----------

print("AIRLAB_SMOKE_OK", emoji.emojize(":rocket:"), result)
dbutils.notebook.exit("ok")
