"""
Behavior Analysis Model - 2-Layer XGBoost Pipeline
===================================================
A stacking ensemble approach for malware behavior detection:
  - Layer 1: Basic file feature analysis (entropy, size, etc.)
  - Layer 2: Advanced PE feature analysis + Layer 1 predictions
"""

from behavior_model.pipeline import BehaviorPipeline

__all__ = ["BehaviorPipeline"]
__version__ = "1.0.0"
