"""Third-order conditional Laplace mean correction used in the paper."""
from .core import compute_taylor_shift, contract_third_shift

__all__ = ['compute_taylor_shift', 'contract_third_shift']
