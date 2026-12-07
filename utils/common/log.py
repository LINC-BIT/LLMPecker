import logging
import os
import sys

from .others import get_cur_time_str, is_in_jupyter_nb
from .file import ensure_dir


logger = logging.getLogger('zedl')
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not is_in_jupyter_nb():
    formatter = logging.Formatter("%(asctime)s - %(filename)s[%(lineno)d] - %(levelname)s: %(message)s")
else:
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
log_root = os.path.join(os.getenv("LLMPECKER_RESULTS_DIR", "results"), "_logs")
timestamp = get_cur_time_str()
entry = os.path.splitext(os.path.basename(sys.argv[0]))[0] or "python"
log_file_path = os.path.join(log_root, timestamp[:8], f"{timestamp[8:]}-{entry}-{os.getpid()}.log")
ensure_dir(log_file_path)
file_handler = logging.FileHandler(log_file_path, mode='a')
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# cmd log
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

logging.getLogger('nni').setLevel(logging.ERROR)

