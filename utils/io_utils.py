import os
import time
import shutil


# Create a directory
def mkdir(path):
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
        print
        "---  new folder...  ---"
        print
        "---  OK  ---"

    else:
        print
        "---  There is this folder!  ---"


# Create a timestamped log directory and remove old logs
def create_unique_log_dir(base_dir='ckpts/runs', max_dirs=5):
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    unique_dir = os.path.join(base_dir, timestamp)
    os.makedirs(unique_dir, exist_ok=True)

    dirs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])

    if len(dirs) > max_dirs:
        for d in dirs[:-max_dirs]:
            shutil.rmtree(os.path.join(base_dir, d))

    return unique_dir
