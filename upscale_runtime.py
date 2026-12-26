"""Load the local upscaling stack only when an image needs it."""
# --- Python 3.12+ and OS Compatibility Hotfixes ---
try:
    import setuptools  # Provides distutils compatibility for Python 3.12+
except ImportError:
    pass

import collections
import collections.abc
for type_name in ['Container', 'Iterable', 'Mapping', 'MutableMapping', 'Callable', 'Set']:
    if not hasattr(collections, type_name):
        setattr(collections, type_name, getattr(collections.abc, type_name))

import sys
try:
    from torchvision.transforms import functional
    sys.modules["torchvision.transforms.functional_tensor"] = functional
except ImportError:
    pass

import torch
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.archs.srvgg_arch import SRVGGNetCompact
from gfpgan import GFPGANer
