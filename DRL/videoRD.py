"""Approximate stand-in for the missing video rate-distortion utility."""

IS_APPROXIMATION = True


def video_RD_value(bitrate, video_index):
    """Return bitrate unchanged; the original video-quality mapping is unavailable."""
    return float(bitrate)
