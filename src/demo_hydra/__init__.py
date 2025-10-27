import logging
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from sklearn.utils import estimator_html_repr

logger = logging.getLogger(__name__)
CONFIG_PATH = str(Path("config").resolve())


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    pipeline = hydra.utils.instantiate(cfg.pipeline)
    pipeline.set_output(transform="pandas")

    X = pd.DataFrame(
        {
            "col1": [0, 1, 2, 3],
            "col2": [0, 1, 0, 1],
            "col3": [0, 0, 1, 0],
            "col4": [1, 1, 1, 0],
            "col5": [0, 1, 1, 1],
        }
    )
    y = [0, 1, 2, 3]
    pipeline.fit(X, y)
    logger.info(pipeline.score(X, y))

    html = estimator_html_repr(pipeline)
    Path(CONFIG_PATH, "..", "pipeline.html").write_text(html, encoding="utf8")
