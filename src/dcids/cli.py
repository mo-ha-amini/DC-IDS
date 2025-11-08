import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import os
from hydra.utils import to_absolute_path

from dcids.utils import setup_logging, set_seed
from dcids.runners.preprocess import run_preprocess
from dcids.runners.train_agent import run_train_agent
from dcids.runners.train_generator import run_train_generator
from dcids.runners.fit_evt import run_fit_evt
from dcids.runners.evaluate import run_evaluate

logger = logging.getLogger(__name__)

@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    setup_logging(to_absolute_path(cfg.paths.log_file))
    logger.info(f"--- Starting DC-IDS CLI Task: {cfg.task.name} ---")
    logger.info(f"Hydra run directory: {os.getcwd()}" )
    # logger.info(f"Full configuration:\n{OmegaConf.to_yaml(cfg)}")
    set_seed(cfg.seed)
    task = cfg.task.name
    try:
        if task == "all":
            logger.info("--- [1/5] preprocess ---"); run_preprocess(cfg)
            logger.info("--- [2/5] train_agent ---"); run_train_agent(cfg)
            logger.info("--- [3/5] train_generator ---"); run_train_generator(cfg)
            logger.info("--- [4/5] fit_evt ---"); run_fit_evt(cfg)
            logger.info("--- [5/5] evaluate ---"); run_evaluate(cfg)
        elif task == "preprocess":
            run_preprocess(cfg)
        elif task == "train_agent":
            run_train_agent(cfg)
        elif task == "train_generator":
            run_train_generator(cfg)
        elif task == "fit_evt":
            run_fit_evt(cfg)
        elif task == "evaluate":
            run_evaluate(cfg)
        else:
            logger.error(f"Unknown task: {task}")
            logger.error("Valid tasks: all | preprocess | train_agent | train_generator | fit_evt | evaluate")
        logger.info(f"--- Task '{task}' finished successfully ---")
    except FileNotFoundError as e:
        logger.error("Fatal Error: Required file not found.")
        logger.error(f"Details: {e}")
        logger.error("If this is a train/eval step, run with 'task.name=preprocess' first.")
        raise
    except Exception:
        logger.error(f"Unexpected error during task '{task}':", exc_info=True)
        raise

if __name__ == "__main__":
    main()
