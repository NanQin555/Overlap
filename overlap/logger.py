
import logging
import os
def setup_logging():
    rank = int(os.environ.get("RANK", 0))
    logging.basicConfig(
        level=logging.DEBUG,
        format=f"[Rank {rank}] %(levelname)s - %(message)s", # %(asctime)s - 
        force=True  # 强制重置已有配置（Python 3.8+）
    )