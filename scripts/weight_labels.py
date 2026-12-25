"""Names for the pseudobulk weights and paired differences in Figure 2."""

HE_WEIGHTS = "H&E-derived weights"
RNA_WEIGHTS = "RNA-derived weights"
HE_MINUS_RNA = f"{HE_WEIGHTS} minus {RNA_WEIGHTS}"
HE_MINUS_FIXED = f"{HE_WEIGHTS} minus fixed weights"
HE_MINUS_COMPOSITION = f"{HE_WEIGHTS} minus composition only"

# Exact keys used in earlier supplementary workbooks and computation outputs.
_LEGACY = {
    "Image only": HE_WEIGHTS,
    "RNA assisted": RNA_WEIGHTS,
    "Image only minus RNA assisted": HE_MINUS_RNA,
    "Image only minus fixed weights": HE_MINUS_FIXED,
    "Image only minus composition only": HE_MINUS_COMPOSITION,
}


def normalize_profiles(frame):
    """Read either label set without modifying the source or any numerical column."""
    key = "Profile or contrast"
    if key not in frame:
        return frame
    return frame.assign(**{key: frame[key].replace(_LEGACY)})
