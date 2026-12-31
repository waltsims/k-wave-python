"""
Time reversal reconstruction module for k-Wave.

This module provides functionality for time reversal reconstruction in photoacoustic imaging.
The main class is TimeReversal which handles the reconstruction process using time reversal
of the acoustic wave equation.
"""

from kwave.reconstruction.time_reversal import TimeReversal, time_reversal

__all__ = ["TimeReversal", "time_reversal"]
