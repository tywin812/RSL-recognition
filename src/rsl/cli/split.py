"""Stage `split`: user-disjoint train/val split of the official Slovo train part + class list."""

import logging

import hydra
from omegaconf import DictConfig

from rsl.data.annotations import class_names_from_annotations, load_annotations
from rsl.data.split import make_group_split, split_report
from rsl.utils.config import CONFIG_DIR
from rsl.utils.io import ensure_dir, save_json, write_lines

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="split")
def main(cfg: DictConfig) -> None:
    ann = load_annotations(cfg.paths.annotations, cfg.exclude_classes)
    train = ann[ann["train"]]
    split = make_group_split(train, cfg.val_fraction, cfg.seed, cfg.require_all_classes)
    report = split_report(split)
    log.info("Split: %s", report)
    if report["user_overlap"]:
        raise RuntimeError("Train and validation share users")
    if cfg.require_all_classes and report["val_classes"] < report["classes"]:
        raise RuntimeError(f"Validation covers {report['val_classes']} of {report['classes']} classes")

    ensure_dir(cfg.paths.splits_dir)
    split.to_csv(cfg.paths.split_file, index=False)
    write_lines(class_names_from_annotations(ann), cfg.paths.classes_file)
    save_json(report, cfg.split_report)


if __name__ == "__main__":
    main()
