import torch
import os
from pathlib import Path
from utils.common.log import logger
from utils.common.others import get_cur_time_str
from utils.common.file import ensure_dir


def save_models_dict_for_init(models_dict, exp_entry_file, uid=None):
    target_filename = os.path.basename(exp_entry_file) if uid is None else os.path.basename(exp_entry_file) + '_' + uid
    target_file_path = os.path.join(os.path.dirname(exp_entry_file), f'entry_model/{target_filename}.pt')
    # if os.path.exists(target_file_path):
    #     logger.info(f'NOTE: use cached model to ensure reproducability!!!')
    #     logger.info(f'model already saved in {target_file_path}, return ({(os.path.getsize(target_file_path) / 1024**2):.3f}MB)')
    #     return target_file_path
    
    ensure_dir(target_file_path)
    torch.save(models_dict, target_file_path)
    logger.info(f'model saved in {target_file_path} ({(os.path.getsize(target_file_path) / 1024**2):.3f}MB)')
    
    return target_file_path


def get_res_save_dir(exp_entry_file, tag=None):
    """Return results/<workload>/<method>/<date>/<run> for a baseline run."""
    entry = Path(exp_entry_file)
    root = Path(os.getenv("LLMPECKER_RESULTS_DIR", "results"))
    timestamp = get_cur_time_str()
    run = f"{timestamp[8:]}-{os.getpid()}"
    if tag:
        run += f"-{tag}"
    return str(root / entry.stem / entry.parent.name / timestamp[:8] / run)
