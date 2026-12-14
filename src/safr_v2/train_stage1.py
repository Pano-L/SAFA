"""Train SAFR v2 through the existing Stage-1 training pipeline."""

from ..safr_stage1 import train_stage1 as pipeline
from .data import PairwiseCollator, PointwiseCollator
from .model import SAFRV2Model


def main() -> None:
    pipeline.FACTOR_TOKENS = {}
    pipeline.PointwiseCollator = PointwiseCollator
    pipeline.PairwiseCollator = PairwiseCollator
    pipeline.SAFRStage1Model = SAFRV2Model
    pipeline.main()


if __name__ == "__main__":
    main()
