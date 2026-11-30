"""Prospective card-task gameplay contract; no policy feature definitions."""

PLATING_GAMEPLAY_REVISION = "plating-owner-start-v1"
PLATING_REFERENCE_SHA256 = "f8e6f35b5df38ec5d79234ccc25a8e6e51f65ef01db10043be23c5bee64c377a"
DENSE_VEGETATION_GAMEPLAY_REVISION = "dense-vegetation-ai-rng-binding-v1"
GAMEPLAY_REVISION = "pen-nib-source-binding-v1+plating-owner-start-v1+dense-vegetation-ai-rng-binding-v1"
GAMEPLAY_COMPONENTS = ("pen-nib-source-binding-v1", PLATING_GAMEPLAY_REVISION, DENSE_VEGETATION_GAMEPLAY_REVISION)
CARD_SUPPORT_CONTRACT = "pen-nib-plating-settled-card-rewards-v2"


def gameplay_revisions_match() -> bool:
    """Check active registrations without reading hidden gameplay state."""
    import sts2_env.powers  # noqa: F401 -- ensure normal registration order
    from sts2_env.core.creature import get_power_class
    from sts2_env.core.enums import PowerId
    from sts2_env.relics.uncommon import PenNib
    from sts2_env.relics.pen_nib_contract import PEN_NIB_GAMEPLAY_REVISION
    from sts2_env.monsters.shared import create_dense_vegetation_wriggler
    return (PenNib.GAMEPLAY_REVISION == PEN_NIB_GAMEPLAY_REVISION == GAMEPLAY_COMPONENTS[0]
            and getattr(get_power_class(PowerId.PLATING), "GAMEPLAY_REVISION", None) == PLATING_GAMEPLAY_REVISION
            and getattr(create_dense_vegetation_wriggler, "GAMEPLAY_REVISION", None) == DENSE_VEGETATION_GAMEPLAY_REVISION)
