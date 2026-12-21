"""Neural network backbones, wrappers and their components.

A backbone can be trained with different losses, a loss can train different
backbones, and a sampler works with any model whose call signature matches.
The layers the backbones are built from are in `torchebm.models.components`.
"""

__all__ = [
    "DiT",
    "MLP",
    "TimeConditionedMLP",
    "dit_s_2",
    "dit_s_4",
    "dit_s_8",
    "dit_b_2",
    "dit_b_4",
    "dit_b_8",
    "dit_l_2",
    "dit_l_4",
    "dit_l_8",
    "dit_xl_2",
    "dit_xl_4",
    "dit_xl_8",
    "imf_dit_b_2",
    "imf_dit_m_2",
    "imf_dit_l_2",
    "imf_dit_xl_2",
    "ClassifierFreeGuidance",
    "RepulsiveInteraction",
    "InteractionModel",
    "EqMEnergy",
    "energy_gradient",
    "MLPTimestepEmbedder",
    "LabelEmbedder",
    "build_2d_sincos_pos_embed",
    "ConvPatchEmbed2d",
    "patchify2d",
    "unpatchify2d",
    "FeedForward",
    "MultiheadSelfAttention",
    "AdaLNZeroBlock",
    "AdaLNZeroMLPBlock",
    "AdaLNZeroLinearHead",
    "AdaLNZeroPatchHead",
]

_LAZY_IMPORTS = {
    "DiT": ".dit",
    "MLP": ".mlp",
    "TimeConditionedMLP": ".mlp",
    "dit_s_2": ".dit",
    "dit_s_4": ".dit",
    "dit_s_8": ".dit",
    "dit_b_2": ".dit",
    "dit_b_4": ".dit",
    "dit_b_8": ".dit",
    "dit_l_2": ".dit",
    "dit_l_4": ".dit",
    "dit_l_8": ".dit",
    "dit_xl_2": ".dit",
    "dit_xl_4": ".dit",
    "dit_xl_8": ".dit",
    "imf_dit_b_2": ".dit",
    "imf_dit_m_2": ".dit",
    "imf_dit_l_2": ".dit",
    "imf_dit_xl_2": ".dit",
    "ClassifierFreeGuidance": ".wrappers",
    "RepulsiveInteraction": ".wrappers",
    "InteractionModel": ".wrappers",
    "EqMEnergy": ".wrappers",
    "energy_gradient": ".functional",
    "AdaLNZeroBlock": ".components",
    "AdaLNZeroMLPBlock": ".components",
    "AdaLNZeroLinearHead": ".components",
    "AdaLNZeroPatchHead": ".components",
    "ConvPatchEmbed2d": ".components",
    "FeedForward": ".components",
    "LabelEmbedder": ".components",
    "MLPTimestepEmbedder": ".components",
    "MultiheadSelfAttention": ".components",
    "build_2d_sincos_pos_embed": ".components",
    "patchify2d": ".components",
    "unpatchify2d": ".components",
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        import importlib

        module = importlib.import_module(_LAZY_IMPORTS[name], __package__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
