import os
import sys

# task3_interface / task3_invoke_model use top-level (non-package) imports such as
# `from task3_invoke_model import predict_by_Langchain`, so the task3 directory must
# be importable directly.
TASK3_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TASK3_DIR not in sys.path:
    sys.path.insert(0, TASK3_DIR)
