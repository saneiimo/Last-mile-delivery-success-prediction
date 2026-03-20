from collections.abc import Mapping

from src.config.config import ROLLING_FEATURES, GLOBAL_PRIOR_KEY, ALPHA


def validate_config():

    _validate_alpha_by_rolling_features(
        rolling_features=ROLLING_FEATURES,
        alpha_by_feature=ALPHA,
        global_key=GLOBAL_PRIOR_KEY,
    )


def _validate_alpha_by_rolling_features(
    rolling_features: dict[str, list[str]] = ROLLING_FEATURES,
    alpha_by_feature: Mapping[str, float] = ALPHA,
    global_key: str = GLOBAL_PRIOR_KEY,
) -> None:
    """
    Validate that `alpha_by_feature` has one value for each non-global rolling feature.
    """
    expected_keys = {name for name in rolling_features if name != global_key}
    actual_keys = set(alpha_by_feature)

    if actual_keys != expected_keys:
        raise ValueError(
            "`alpha_by_feature` keys must match `rolling_features` keys "
            f"excluding `{global_key}`. Expected {sorted(expected_keys)}, "
            f"got {sorted(actual_keys)}."
        )
